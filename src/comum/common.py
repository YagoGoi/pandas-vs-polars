"""Funções usadas pelos scripts de benchmark para medir tempo e memória.

Métricas de memória de cada operação:

- rss_*: memória residente (RSS). Pode ficar subestimada quando o
  sistema tira páginas do processo da RAM.
- priv_*: memória privada do processo. No Windows são os bytes
  privados (commit), que não caem quando o sistema tira páginas da
  RAM. No Linux e no macOS é igual ao RSS.
- *_antes_mb: memória do processo logo antes da operação, incluindo a
  que ficou retida de operações anteriores.
- sys_disp_min_mb: menor memória disponível do sistema durante a
  operação. Perto de 0 indica pressão de memória.
- swap_max_mb: maior uso de swap (pagefile) durante a operação.
"""
import gc
import json
import os
import threading
import time

import psutil

MB = 1024 ** 2

# Prefixo da linha de saída que o rodar_tudo.py procura.
MARCA = "@@RESULTADO@@"

# A memória do sistema é amostrada a cada N amostras do processo.
_PASSO_SISTEMA = 10


def _priv(mi):
    """Devolve a memória privada, ou o RSS onde ela não existe."""
    return getattr(mi, "private", mi.rss)


class _MonitorMemoria:
    """Amostra a memória em uma thread separada.

    A do processo é lida a cada ~2 ms e a do sistema a cada ~20 ms.
    """

    def __init__(self, proc, intervalo=0.002):
        self.proc, self.intervalo = proc, intervalo
        self.pico_rss = self.pico_priv = 0
        self.disp_min = self.swap_max = 0
        self._ativo, self._thread = False, None

    def _amostrar_processo(self):
        """Atualiza os picos de RSS e de memória privada."""
        mi = self.proc.memory_info()
        self.pico_rss = max(self.pico_rss, mi.rss)
        self.pico_priv = max(self.pico_priv, _priv(mi))

    def _amostrar_sistema(self):
        """Atualiza a menor memória disponível e o maior uso de swap."""
        self.disp_min = min(self.disp_min, psutil.virtual_memory().available)
        self.swap_max = max(self.swap_max, psutil.swap_memory().used)

    def _loop(self):
        """Amostra até stop() ser chamado."""
        n = 0
        while self._ativo:
            self._amostrar_processo()
            if n % _PASSO_SISTEMA == 0:
                self._amostrar_sistema()
            n += 1
            time.sleep(self.intervalo)

    def start(self):
        """Faz a primeira amostra e inicia a thread."""
        # Começa com os valores atuais, para o min() e o max() terem base.
        self.disp_min = psutil.virtual_memory().available
        self.swap_max = psutil.swap_memory().used
        self._amostrar_processo()
        self._ativo = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Para a thread e faz uma última amostra."""
        self._ativo = False
        self._thread.join()
        self._amostrar_processo()
        self._amostrar_sistema()


def medir(nome, func, extrair=len):
    """Executa func() e mede o tempo e a memória gastos.

    extrair conta as linhas do resultado fora do trecho cronometrado.
    Devolve (resultado, métricas).
    """
    gc.collect()  # para lixo de operações anteriores não entrar na medição
    proc = psutil.Process(os.getpid())
    mi0 = proc.memory_info()
    rss0, priv0 = mi0.rss, _priv(mi0)
    mon = _MonitorMemoria(proc)
    mon.start()
    t0 = time.perf_counter()
    resultado = func()
    t1 = time.perf_counter()
    mon.stop()
    rss_pico, priv_pico = max(mon.pico_rss, rss0), max(mon.pico_priv, priv0)
    metricas = {
        "operacao": nome,
        "tempo_s": t1 - t0,
        "rss_pico_mb": rss_pico / MB,
        "delta_mem_mb": (rss_pico - rss0) / MB,
        "priv_pico_mb": priv_pico / MB,
        "priv_delta_mb": (priv_pico - priv0) / MB,
        "rss_antes_mb": rss0 / MB,
        "priv_antes_mb": priv0 / MB,
        "sys_disp_min_mb": mon.disp_min / MB,
        "swap_max_mb": mon.swap_max / MB,
        "linhas_resultado": int(extrair(resultado)),
    }
    return resultado, metricas


def pico_rss_processo_mb():
    """Devolve o pico de RSS do processo inteiro, ou None no Windows."""
    try:
        import resource  # não existe no Windows
        import sys
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # O macOS informa em bytes e o Linux em KB.
        return v / MB if sys.platform == "darwin" else v / 1024
    except ImportError:
        return None


def emitir(biblioteca, versao, metricas):
    """Imprime os resultados em uma linha JSON precedida de MARCA."""
    print(MARCA + json.dumps({
        "biblioteca": biblioteca,
        "versao": versao,
        "operacoes": metricas,
        "pico_rss_processo_mb": pico_rss_processo_mb(),
    }))
