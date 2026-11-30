"""Benchmark das operações com Polars em modo lazy (LazyFrame).

Cada operação roda como df.lazy() -> transformação -> .collect(), sobre
os mesmos dados em memória dos outros scripts. Assim se mede o efeito
do otimizador de consultas. As leituras usam scan_*().collect() e a
escrita usa sink_parquet. O pipeline completo parte do arquivo, onde o
otimizador pode ler só as colunas e linhas necessárias.
"""
import argparse
import gc
import sys
from pathlib import Path

import polars as pl

# Pasta com common.py e operacoes.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from common import emitir, medir

FORMATO_DATA = "%m/%d/%Y %I:%M:%S %p"

# Tipos da leitura do CSV, iguais aos do Parquet (IDs como texto).
SCHEMA_CSV = {"Model Year": pl.Int32, "Odometer Reading": pl.Int64, "Hybrid": pl.Boolean,
              "displacement_l": pl.Float64, "cylinders": pl.Int32, "horsepower": pl.Float64,
              "Inspection Certificate Number": pl.String, "NYVIP Unit Number": pl.String}


def main():
    """Mede cada operação em sequência e emite as métricas."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--dados", default="dados")
    a = ap.parse_args()
    d = Path(a.dados)
    saida = d / "_saida_polars_lazy.parquet"
    m = []

    def reg(nome, func, extrair=len):
        """Mede func, guarda a métrica e devolve o resultado."""
        res, met = medir(nome, func, extrair)
        m.append(met)
        return res

    # O resultado é descartado para não pesar nas outras medições.
    reg("leitura_csv", lambda: pl.scan_csv(a.csv, schema_overrides=SCHEMA_CSV).collect())
    gc.collect()

    # As demais operações usam o DataFrame lido do Parquet.
    df = reg("leitura_parquet", lambda: pl.scan_parquet(a.parquet).collect())
    lookup = pl.read_parquet(d / "lookup_modelo.parquet")

    reg("conversao_data", lambda: df.lazy().select(
        pl.col("Inspection Date").str.to_datetime(FORMATO_DATA, strict=False)).collect())
    reg("filtro", lambda: df.lazy().filter(
        (pl.col("Model Year") >= 2015)
        & (pl.col("Fuel Type") == "GASOLINE")
        & (pl.col("Odometer Reading") > 50000)
        & (pl.col("Safety Inspection Result") == "PASS")).collect())
    reg("filtro_texto", lambda: df.lazy().filter(
        pl.col("Model Name").str.contains("F1")).collect())
    reg("groupby_baixa_cardinalidade", lambda: df.lazy().group_by(
        ["Make Code", "Model Year"]).agg(
        pl.col("VIN").count().alias("qtd"),
        pl.col("Odometer Reading").mean().alias("odometro_medio"),
        pl.col("cylinders").mean().alias("cilindros_medio"),
        pl.col("displacement_l").max().alias("cilindrada_max")).collect())
    reg("groupby_alta_cardinalidade", lambda: df.lazy().group_by(
        ["Make Code", "Model Name", "Model Year"]).agg(
        pl.col("VIN").count().alias("qtd"),
        pl.col("Odometer Reading").mean().alias("odometro_medio")).collect())
    reg("join", lambda: df.lazy().join(
        lookup.lazy(), on=["Make Code", "Model Name"], how="inner").collect())
    reg("ordenacao", lambda: df.lazy().sort(["Model Year", "Odometer Reading"]).collect())
    reg("nova_coluna", lambda: df.lazy().with_columns(
        (2024 - pl.col("Model Year")).alias("idade"),
        (pl.col("Odometer Reading")
         / (2024 - pl.col("Model Year")).clip(lower_bound=1)).alias("km_por_ano")).collect())
    # sink_parquet devolve None, então o número de linhas vem de df.
    reg("escrita_parquet", lambda: df.lazy().sink_parquet(saida),
        extrair=lambda _: df.height)

    # Libera a memória antes do pipeline, que lê os dados de novo.
    del df
    gc.collect()

    # Parte do arquivo, então o lazy só lê as colunas e linhas necessárias.
    reg("pipeline_completo", lambda: (
        pl.scan_parquet(a.parquet)
        .filter((pl.col("Model Year") >= 2015)
                & (pl.col("Safety Inspection Result") == "PASS"))
        .join(lookup.lazy(), on=["Make Code", "Model Name"], how="inner")
        .group_by(["Make Code", "Model Year"])
        .agg(pl.col("VIN").count().alias("qtd"),
             pl.col("Odometer Reading").mean().alias("odometro_medio"),
             pl.col("odometro_medio_modelo").mean().alias("odometro_medio_modelo"))
        .sort("qtd", descending=True)
        .collect()))

    saida.unlink(missing_ok=True)
    emitir("polars_lazy", pl.__version__, m)


if __name__ == "__main__":
    main()