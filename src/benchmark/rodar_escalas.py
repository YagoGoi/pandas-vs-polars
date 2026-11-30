"""Roda o benchmark completo em cada tamanho de dataset, do menor ao maior.

Para cada tamanho (pequeno, medio, grande):

1. preparar_dados.py gera o Parquet tipado e a tabela do join em
   dados/preparados/<tamanho>/;
2. rodar_tudo.py grava os CSVs de resultado em
   resultados/benchmark/<tamanho>/.

No final, junta tudo em resultados/benchmark/escalabilidade_*.csv.
Os arquivos de entrada ficam em dados/originais/, com os nomes
veiculos_<tamanho>.csv e veiculos_<tamanho>.parquet.

Uso::

    python rodar_escalas.py
    python rodar_escalas.py --execucoes 10 --warmup 1
    python rodar_escalas.py --retomar  # pula tamanhos já concluídos
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent


def executar(cmd, rotulo):
    """Roda um comando e devolve (código de saída, duração em segundos)."""
    print(f"\n>>> {rotulo}\n    {' '.join(str(c) for c in cmd)}\n", flush=True)
    t0 = time.perf_counter()
    rc = subprocess.run([str(c) for c in cmd]).returncode
    return rc, time.perf_counter() - t0


def ler_ambiente(saida_t):
    """Lê o ambiente.csv de um tamanho como dicionário."""
    amb = pd.read_csv(saida_t / "ambiente.csv")
    return dict(zip(amb["parametro"], amb["valor"]))


def gravar_log(saida, log):
    """Acrescenta as entradas de log ao log_execucao.csv."""
    if not log:
        return
    novo = pd.DataFrame(log)
    arq = saida / "log_execucao.csv"
    if arq.exists():
        novo = pd.concat([pd.read_csv(arq), novo], ignore_index=True)
    novo.to_csv(arq, index=False)


def consolidar(saida, tamanhos):
    """Junta os resultados de todos os tamanhos nos CSVs de escalabilidade."""
    resumos, comps = [], []
    for t in tamanhos:
        d = saida / t
        if not (d / "resumo_estatistico.csv").exists():
            continue
        amb = ler_ambiente(d)
        meta = {"tamanho": t,
                "linhas_dataset": int(amb.get("linhas_dataset", 0)),
                "tamanho_csv_mb": float(amb.get("tamanho_csv_mb", "nan"))}
        r = pd.read_csv(d / "resumo_estatistico.csv")
        c = pd.read_csv(d / "comparativo.csv")
        # Põe as colunas de meta no início, na mesma ordem do dicionário.
        for k, v in reversed(list(meta.items())):
            r.insert(0, k, v)
            c.insert(0, k, v)
        resumos.append(r)
        comps.append(c)
    if not resumos:
        print("Nada para consolidar.")
        return

    resumo = pd.concat(resumos, ignore_index=True)
    resumo.to_csv(saida / "escalabilidade_resumo.csv", index=False)
    pd.concat(comps, ignore_index=True).to_csv(saida / "escalabilidade_comparativo.csv", index=False)

    # Uma coluna de mediana por tamanho, mais o fator de crescimento.
    ordem = [t for t in tamanhos if t in set(resumo["tamanho"])]
    for coluna, nome in [("tempo_s_mediana", "escalabilidade_tempo_mediana.csv"),
                         ("rss_pico_mb_mediana", "escalabilidade_memoria_pico_mediana.csv")]:
        if coluna not in resumo.columns:
            continue
        pv = resumo.pivot_table(index=["operacao", "biblioteca"], columns="tamanho",
                                values=coluna, aggfunc="first")[ordem]
        if len(ordem) > 1:
            pv["fator_crescimento_ultimo_sobre_primeiro"] = pv[ordem[-1]] / pv[ordem[0]]
        pv.reset_index().to_csv(saida / nome, index=False)
    print(f"\nConsolidados salvos em: {saida.resolve()}")


def main():
    """Prepara os dados e roda o benchmark de cada tamanho."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tamanhos", nargs="+", default=["pequeno", "medio", "grande"],
                    help="rótulos dos tamanhos, na ordem de execução")
    ap.add_argument("--pasta-dados", default="dados/originais", help="onde estão os CSV/Parquet originais")
    ap.add_argument("--prefixo", default="veiculos", help="arquivos: <prefixo>_<tamanho>.csv/.parquet")
    ap.add_argument("--dados", default="dados/preparados", help="pasta base dos arquivos preparados")
    ap.add_argument("--saida", default="resultados/benchmark", help="pasta base dos resultados")
    ap.add_argument("--execucoes", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retomar", action="store_true",
                    help="pula tamanhos que já têm resultados completos")
    ap.add_argument("--refazer-dados", action="store_true",
                    help="refaz o Parquet tipado mesmo que já exista")
    a = ap.parse_args()

    # Confere as entradas antes de começar.
    pasta, dados_base, saida = Path(a.pasta_dados), Path(a.dados), Path(a.saida)
    entradas = {t: (pasta / f"{a.prefixo}_{t}.csv", pasta / f"{a.prefixo}_{t}.parquet")
                for t in a.tamanhos}
    faltando = [str(p) for csv, pq in entradas.values() for p in (csv, pq) if not p.exists()]
    if faltando:
        sys.exit("Arquivos não encontrados:\n  " + "\n  ".join(faltando))

    saida.mkdir(parents=True, exist_ok=True)
    log, falhas = [], []
    inicio_total = time.perf_counter()

    for i, t in enumerate(a.tamanhos, 1):
        csv, parquet = entradas[t]
        dados_t, saida_t = dados_base / t, saida / t
        print("\n" + "=" * 70 + f"\nTamanho {i}/{len(a.tamanhos)}: {t}\n" + "=" * 70)

        if a.retomar and (saida_t / "comparativo.csv").exists():
            print(f"Resultados de {t} já existem; pulando (--retomar).")
            continue

        # Preparação dos dados (só se faltar algo ou com --refazer-dados).
        tipado, lookup = dados_t / "veiculos_tipado.parquet", dados_t / "lookup_modelo.parquet"
        if a.refazer_dados or not (tipado.exists() and lookup.exists()):
            ini = datetime.now().isoformat(timespec="seconds")
            rc, dur = executar([sys.executable, AQUI.parent / "preparacao" / "preparar_dados.py",
                                "--parquet", parquet, "--saida", dados_t], f"[{t}] preparando dados")
            log.append({"tamanho": t, "etapa": "preparar_dados", "inicio": ini,
                        "duracao_s": round(dur, 1), "status": "ok" if rc == 0 else f"erro({rc})"})
            if rc != 0:
                falhas.append(f"{t} (preparar_dados)")
                gravar_log(saida, log)
                log = []
                continue
        else:
            print(f"Dados preparados de {t} já existem; reaproveitando.")

        # Benchmark.
        ini = datetime.now().isoformat(timespec="seconds")
        rc, dur = executar([sys.executable, AQUI / "rodar_tudo.py", "--csv", csv,
                            "--dados", dados_t, "--saida", saida_t,
                            "--execucoes", a.execucoes, "--warmup", a.warmup, "--seed", a.seed],
                           f"[{t}] executando benchmark")
        log.append({"tamanho": t, "etapa": "benchmark", "inicio": ini,
                    "duracao_s": round(dur, 1), "status": "ok" if rc == 0 else f"erro({rc})"})
        if rc != 0:
            falhas.append(f"{t} (benchmark)")

        # Grava o log a cada tamanho, para não perder nada se o script parar.
        gravar_log(saida, log)
        log = []

    consolidar(saida, a.tamanhos)
    print(f"\nTempo total: {(time.perf_counter() - inicio_total) / 60:.1f} min")
    if falhas:
        print("ATENÇÃO - etapas com erro: " + ", ".join(falhas))
        sys.exit(1)


if __name__ == "__main__":
    main()
