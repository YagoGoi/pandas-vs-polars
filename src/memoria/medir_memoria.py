"""Mede a memória de cada operação, com um processo novo por medição.

No benchmark principal as operações rodam em sequência no mesmo
processo. Assim, o pico de uma operação herda a memória que o Polars
reteve nas anteriores, e no conjunto grande o RSS pode ficar
subestimado pela pressão de memória. Aqui cada medição começa num
processo limpo: carrega os dados (fora da medição), registra a memória
de partida e mede só a operação.

Uso, um tamanho por vez::

    python medir_memoria.py --csv dados/originais/veiculos_medio.csv --dados dados/preparados/medio \\
        --saida resultados/memoria/por_operacao/medio
    python medir_memoria.py --csv ... --dados ... --saida ... --execucoes 3 --operacoes groupby_baixa_cardinalidade join

Arquivos gravados em --saida:

- memoria_por_operacao_brutos.csv: uma linha por biblioteca, operação
  e repetição;
- memoria_por_operacao_resumo.csv: mediana, mínimo e máximo por
  biblioteca e operação.

Colunas principais, em MB: priv_antes_mb (memória de partida),
priv_pico_mb, priv_delta_mb (custo da operação), sys_disp_min_mb
(menor memória disponível do sistema) e swap_max_mb.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

# Pasta com common.py e operacoes.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from common import MARCA, medir
from operacoes import BIBLIOTECAS, OPERACOES, SEM_DF, carregar, executar_worker, operacoes


def worker(a):
    """Mede uma única operação e imprime as métricas em JSON."""
    dados = Path(a.dados)
    saida = dados / f"_saida_mem_{a.lib}_{a.op}.parquet"
    # As leituras e o pipeline partem do arquivo, então não carregam o DataFrame.
    c = carregar(a.lib, a.parquet or dados / "veiculos_tipado.parquet", dados / "lookup_modelo.parquet",
                 com_df=a.op not in SEM_DF)
    func, extrair = operacoes(a.lib, c, a.csv, saida)[a.op]
    _, met = medir(a.op, func, extrair)
    saida.unlink(missing_ok=True)
    print(MARCA + json.dumps(met))


def main():
    """Roda um worker por medição e grava os CSVs bruto e resumo."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dados", default="dados", help="pasta do tamanho (ex.: dados/preparados/medio)")
    ap.add_argument("--parquet", default=None, help="padrão: <dados>/veiculos_tipado.parquet")
    ap.add_argument("--saida", required=True,
                    help="ex.: resultados/memoria/por_operacao/medio")
    ap.add_argument("--execucoes", type=int, default=3)
    ap.add_argument("--operacoes", nargs="+", default=OPERACOES, choices=OPERACOES)
    ap.add_argument("--seed", type=int, default=42)
    # Opções de uso interno: o script chama a si mesmo com --worker.
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--lib")
    ap.add_argument("--op")
    a = ap.parse_args()
    if a.worker:
        return worker(a)

    saida, rng, linhas = Path(a.saida), random.Random(a.seed), []
    saida.mkdir(parents=True, exist_ok=True)
    plano = [(r, lib, op) for r in range(1, a.execucoes + 1) for lib in BIBLIOTECAS for op in a.operacoes]
    rng.shuffle(plano)  # para o cache de disco não favorecer sempre as mesmas medições
    for i, (r, lib, op) in enumerate(plano, 1):
        cmd = [Path(__file__).resolve(), "--worker", "--lib", lib, "--op", op, "--csv", a.csv, "--dados", a.dados,
               "--saida", a.saida]
        if a.parquet:
            cmd += ["--parquet", a.parquet]
        res = executar_worker(cmd)
        print(f"[{i}/{len(plano)}] {lib:<11} {op:<28} " +
              (f"erro: {res['erro']}" if "erro" in res else
               f"partida={res['priv_antes_mb'] / 1024:5.2f} GB  pico={res['priv_pico_mb'] / 1024:5.2f} GB  "
               f"delta={res['priv_delta_mb'] / 1024:5.2f} GB  tempo={res['tempo_s']:6.2f}s"), flush=True)
        linhas.append({"biblioteca": lib, "operacao": op, "execucao": r, **res})
        # Grava a cada medição, para não perder nada se o script parar.
        pd.DataFrame(linhas).to_csv(saida / "memoria_por_operacao_brutos.csv", index=False)

    bruto = pd.DataFrame(linhas)
    if "priv_pico_mb" not in bruto.columns:
        sys.exit("Nenhuma medição concluída; veja a coluna 'erro' em memoria_por_operacao_brutos.csv")

    # Resumo por biblioteca e operação, na ordem de OPERACOES.
    cols = ["tempo_s", "priv_antes_mb", "priv_pico_mb", "priv_delta_mb", "rss_pico_mb", "sys_disp_min_mb", "swap_max_mb"]
    resumo = bruto.groupby(["biblioteca", "operacao"])[cols].agg(["median", "min", "max"])
    resumo.columns = [f"{c}_{s}" for c, s in resumo.columns]
    resumo = resumo.reset_index()
    resumo["ordem"] = resumo["operacao"].map({o: i for i, o in enumerate(OPERACOES)})
    resumo = resumo.sort_values(["ordem", "biblioteca"]).drop(columns="ordem")
    resumo.to_csv(saida / "memoria_por_operacao_resumo.csv", index=False)

    print("\n=== Custo de memória da operação (GB, mediana de priv_delta_mb) ===")
    pv = (bruto.pivot_table(index="operacao", columns="biblioteca", values="priv_delta_mb", aggfunc="median") / 1024)
    print(pv.reindex([o for o in OPERACOES if o in pv.index])[[b for b in BIBLIOTECAS if b in pv.columns]].round(2).to_string())
    print(f"\nArquivos salvos em: {saida.resolve()}")


if __name__ == "__main__":
    main()
