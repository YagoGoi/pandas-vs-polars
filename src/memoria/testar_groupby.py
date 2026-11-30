"""Testa por que o groupby do Polars eager usa mais memória que o pandas e o lazy.

Hipótese: o eager processa as 18 colunas, inclusive as de texto que o
groupby não usa, enquanto o lazy lê só as colunas necessárias
(projection pushdown). Se o eager com um select prévio das colunas
usadas ficar parecido com o lazy, a hipótese se confirma.

Cada variante roda em um processo novo, e os dados são carregados
fora da medição.

Uso::

    python testar_groupby.py --dados dados/preparados/medio --saida resultados/memoria/groupby/medio --execucoes 5

Grava teste_groupby_brutos.csv e teste_groupby_resumo.csv em --saida e
imprime um resumo.
"""
import argparse
import json
import sys
import random
from pathlib import Path

import pandas as pd

# Pasta com common.py e operacoes.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from common import MARCA, medir
from operacoes import carregar, executar_worker

# Chaves do agrupamento e colunas que ele realmente usa.
K = ["Make Code", "Model Year"]
COLS_USADAS = K + ["VIN", "Odometer Reading", "cylinders", "displacement_l"]

VARIANTES = ["pandas", "polars_eager", "polars_eager_select", "polars_lazy_df", "polars_lazy_scan", "polars_lazy_streaming"]


def definir(variante, c):
    """Devolve a função que executa o groupby da variante."""
    df, p = c.df, c.parquet
    if variante == "pandas":
        return lambda: df.groupby(K, dropna=False).agg(
            qtd=("VIN", "count"), odometro_medio=("Odometer Reading", "mean"),
            cilindros_medio=("cylinders", "mean"), cilindrada_max=("displacement_l", "max"))
    pl = c.lib
    aggs = [pl.col("VIN").count().alias("qtd"), pl.col("Odometer Reading").mean().alias("odometro_medio"),
            pl.col("cylinders").mean().alias("cilindros_medio"), pl.col("displacement_l").max().alias("cilindrada_max")]
    if variante == "polars_eager":
        return lambda: df.group_by(K).agg(aggs)
    if variante == "polars_eager_select":
        return lambda: df.select(COLS_USADAS).group_by(K).agg(aggs)
    if variante == "polars_lazy_df":
        return lambda: df.lazy().group_by(K).agg(aggs).collect()
    if variante == "polars_lazy_scan":
        return lambda: pl.scan_parquet(p).group_by(K).agg(aggs).collect()
    return lambda: df.lazy().group_by(K).agg(aggs).collect(engine="streaming")  # polars_lazy_streaming


def worker(a):
    """Mede uma variante e imprime as métricas em JSON."""
    dados = Path(a.dados)
    lib = "pandas" if a.variante == "pandas" else "polars"
    # A variante com scan lê do arquivo, então não carrega o DataFrame.
    c = carregar(lib, a.parquet or dados / "veiculos_tipado.parquet", dados / "lookup_modelo.parquet",
                 com_df=a.variante != "polars_lazy_scan")
    _, met = medir(a.variante, definir(a.variante, c), len)
    print(MARCA + json.dumps(met))


def main():
    """Roda as variantes, grava os CSVs e diz se a hipótese se confirmou."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default="dados", help="pasta do tamanho (ex.: dados/preparados/medio)")
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--saida", required=True,
                    help="ex.: resultados/memoria/groupby/medio")
    ap.add_argument("--execucoes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    # Opções de uso interno: o script chama a si mesmo com --worker.
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--variante")
    a = ap.parse_args()
    if a.worker:
        return worker(a)

    saida, linhas = Path(a.saida), []
    saida.mkdir(parents=True, exist_ok=True)
    plano = [(r, v) for r in range(1, a.execucoes + 1) for v in VARIANTES]
    random.Random(a.seed).shuffle(plano)
    for i, (r, v) in enumerate(plano, 1):
        cmd = [Path(__file__).resolve(), "--worker", "--variante", v, "--dados", a.dados, "--saida", a.saida]
        if a.parquet:
            cmd += ["--parquet", a.parquet]
        res = executar_worker(cmd)
        print(f"[{i}/{len(plano)}] {v:<22} " + (f"erro: {res['erro']}" if "erro" in res else
              f"delta={res['priv_delta_mb'] / 1024:5.2f} GB  pico={res['priv_pico_mb'] / 1024:5.2f} GB  tempo={res['tempo_s']:6.2f}s"), flush=True)
        linhas.append({"variante": v, "execucao": r, **res})
    bruto = pd.DataFrame(linhas)
    bruto.to_csv(saida / "teste_groupby_brutos.csv", index=False)

    # Mediana por variante, só com as medições que deram certo.
    ok = bruto[bruto.get("erro", pd.Series(dtype=object)).isna()] if "erro" in bruto.columns else bruto
    resumo = ok.groupby("variante")[["tempo_s", "priv_antes_mb", "priv_pico_mb", "priv_delta_mb"]].median().reindex(
        [v for v in VARIANTES if v in set(ok.variante)])
    resumo.to_csv(saida / "teste_groupby_resumo.csv")
    print("\n=== Mediana por variante (MB e s) ===")
    print(resumo.round(2).to_string())

    # Avalia a hipótese comparando o custo do eager, do eager com select e do lazy.
    if {"polars_eager", "polars_eager_select", "polars_lazy_df"} <= set(resumo.index):
        e, s, l = (resumo.loc[k, "priv_delta_mb"] for k in ["polars_eager", "polars_eager_select", "polars_lazy_df"])
        print(f"\nCusto de memória: eager={e:.0f} MB | eager com select={s:.0f} MB | lazy={l:.0f} MB")
        base = resumo.loc["polars_eager", "priv_antes_mb"]
        # Abaixo de 200 MB ou de 5% da memória de partida, a diferença é pequena demais para concluir.
        if e < max(200, 0.05 * base):
            print("INCONCLUSIVO: o groupby eager quase não consumiu memória extra neste tamanho. "
                  "Rode com um tamanho maior (medio ou grande).")
        # Confirma se o select fecha pelo menos 70% da distância entre o eager e o lazy.
        elif abs(s - l) < abs(e - l) * 0.3:
            print("Hipótese CONFIRMADA: o select prévio aproxima o eager do lazy.")
        else:
            print("Hipótese NÃO confirmada: o select prévio não aproxima o eager do lazy.")
    print(f"\nArquivos salvos em: {saida.resolve()}")


if __name__ == "__main__":
    main()
