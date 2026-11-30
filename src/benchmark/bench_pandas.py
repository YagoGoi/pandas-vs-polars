"""Benchmark das operações com pandas.

Cada processo faz uma execução completa e emite as métricas no final.
"""
import argparse
import gc
import sys
from pathlib import Path

import pandas as pd

# Pasta com common.py e operacoes.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from common import emitir, medir

FORMATO_DATA = "%m/%d/%Y %I:%M:%S %p"

# Tipos da leitura do CSV (IDs como texto). Colunas inteiras com nulos
# ficam como float64, porque o int do pandas não aceita NaN.
DTYPES_CSV = {"Model Year": "int32", "Odometer Reading": "float64", "Hybrid": "bool",
              "displacement_l": "float64", "cylinders": "float64", "horsepower": "float64",
              "Inspection Certificate Number": "str", "NYVIP Unit Number": "str"}


def main():
    """Mede cada operação em sequência e emite as métricas."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--dados", default="dados")
    a = ap.parse_args()
    d = Path(a.dados)
    saida = d / "_saida_pandas.parquet"
    m = []

    def reg(nome, func, extrair=len):
        """Mede func, guarda a métrica e devolve o resultado."""
        res, met = medir(nome, func, extrair)
        m.append(met)
        return res

    # O resultado é descartado para não pesar nas outras medições.
    reg("leitura_csv", lambda: pd.read_csv(a.csv, dtype=DTYPES_CSV))
    gc.collect()

    # As demais operações usam o DataFrame lido do Parquet.
    df = reg("leitura_parquet", lambda: pd.read_parquet(a.parquet))
    lookup = pd.read_parquet(d / "lookup_modelo.parquet")

    reg("conversao_data", lambda: pd.to_datetime(
        df["Inspection Date"], format=FORMATO_DATA, errors="coerce"))
    reg("filtro", lambda: df[(df["Model Year"] >= 2015)
                             & (df["Fuel Type"] == "GASOLINE")
                             & (df["Odometer Reading"] > 50000)
                             & (df["Safety Inspection Result"] == "PASS")])
    reg("filtro_texto", lambda: df[df["Model Name"].str.contains("F1", na=False)])
    reg("groupby_baixa_cardinalidade", lambda: df.groupby(
        ["Make Code", "Model Year"], dropna=False).agg(
        qtd=("VIN", "count"), odometro_medio=("Odometer Reading", "mean"),
        cilindros_medio=("cylinders", "mean"), cilindrada_max=("displacement_l", "max")))
    reg("groupby_alta_cardinalidade", lambda: df.groupby(
        ["Make Code", "Model Name", "Model Year"], dropna=False).agg(
        qtd=("VIN", "count"), odometro_medio=("Odometer Reading", "mean")))
    reg("join", lambda: df.merge(lookup, on=["Make Code", "Model Name"], how="inner"))
    reg("ordenacao", lambda: df.sort_values(["Model Year", "Odometer Reading"]))
    reg("nova_coluna", lambda: df.assign(
        idade=2024 - df["Model Year"],
        km_por_ano=df["Odometer Reading"] / (2024 - df["Model Year"]).clip(lower=1)))
    # to_parquet devolve None, então o número de linhas vem de df.
    reg("escrita_parquet", lambda: df.to_parquet(saida, index=False),
        extrair=lambda _: len(df))

    # Libera a memória antes do pipeline, que lê os dados de novo.
    del df
    gc.collect()

    def pipeline():
        """Lê, filtra, junta, agrupa e ordena, tudo em uma medição."""
        x = pd.read_parquet(a.parquet)
        x = x[(x["Model Year"] >= 2015) & (x["Safety Inspection Result"] == "PASS")]
        x = x.merge(lookup, on=["Make Code", "Model Name"], how="inner")
        r = x.groupby(["Make Code", "Model Year"], dropna=False).agg(
            qtd=("VIN", "count"), odometro_medio=("Odometer Reading", "mean"),
            odometro_medio_modelo=("odometro_medio_modelo", "mean"))
        return r.sort_values("qtd", ascending=False)

    reg("pipeline_completo", pipeline)

    saida.unlink(missing_ok=True)
    emitir("pandas", pd.__version__, m)


if __name__ == "__main__":
    main()
