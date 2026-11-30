"""Benchmark das operações com Polars em modo eager.

Cada processo faz uma execução completa e emite as métricas no final.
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
    saida = d / "_saida_polars.parquet"
    m = []

    def reg(nome, func, extrair=len):
        """Mede func, guarda a métrica e devolve o resultado."""
        res, met = medir(nome, func, extrair)
        m.append(met)
        return res

    # O resultado é descartado para não pesar nas outras medições.
    reg("leitura_csv", lambda: pl.read_csv(a.csv, schema_overrides=SCHEMA_CSV))
    gc.collect()

    # As demais operações usam o DataFrame lido do Parquet.
    df = reg("leitura_parquet", lambda: pl.read_parquet(a.parquet))
    lookup = pl.read_parquet(d / "lookup_modelo.parquet")

    reg("conversao_data", lambda: df.get_column("Inspection Date").str.to_datetime(
        FORMATO_DATA, strict=False))
    reg("filtro", lambda: df.filter(
        (pl.col("Model Year") >= 2015)
        & (pl.col("Fuel Type") == "GASOLINE")
        & (pl.col("Odometer Reading") > 50000)
        & (pl.col("Safety Inspection Result") == "PASS")))
    reg("filtro_texto", lambda: df.filter(pl.col("Model Name").str.contains("F1")))
    reg("groupby_baixa_cardinalidade", lambda: df.group_by(
        ["Make Code", "Model Year"]).agg(
        pl.col("VIN").count().alias("qtd"),
        pl.col("Odometer Reading").mean().alias("odometro_medio"),
        pl.col("cylinders").mean().alias("cilindros_medio"),
        pl.col("displacement_l").max().alias("cilindrada_max")))
    reg("groupby_alta_cardinalidade", lambda: df.group_by(
        ["Make Code", "Model Name", "Model Year"]).agg(
        pl.col("VIN").count().alias("qtd"),
        pl.col("Odometer Reading").mean().alias("odometro_medio")))
    reg("join", lambda: df.join(lookup, on=["Make Code", "Model Name"], how="inner"))
    reg("ordenacao", lambda: df.sort(["Model Year", "Odometer Reading"]))
    reg("nova_coluna", lambda: df.with_columns(
        (2024 - pl.col("Model Year")).alias("idade"),
        (pl.col("Odometer Reading")
         / (2024 - pl.col("Model Year")).clip(lower_bound=1)).alias("km_por_ano")))
    # write_parquet devolve None, então o número de linhas vem de df.
    reg("escrita_parquet", lambda: df.write_parquet(saida),
        extrair=lambda _: df.height)

    # Libera a memória antes do pipeline, que lê os dados de novo.
    del df
    gc.collect()

    def pipeline():
        """Lê, filtra, junta, agrupa e ordena, tudo em uma medição."""
        x = pl.read_parquet(a.parquet)
        x = x.filter((pl.col("Model Year") >= 2015)
                     & (pl.col("Safety Inspection Result") == "PASS"))
        x = x.join(lookup, on=["Make Code", "Model Name"], how="inner")
        r = x.group_by(["Make Code", "Model Year"]).agg(
            pl.col("VIN").count().alias("qtd"),
            pl.col("Odometer Reading").mean().alias("odometro_medio"),
            pl.col("odometro_medio_modelo").mean().alias("odometro_medio_modelo"))
        return r.sort("qtd", descending=True)

    reg("pipeline_completo", pipeline)

    saida.unlink(missing_ok=True)
    emitir("polars", pl.__version__, m)


if __name__ == "__main__":
    main()