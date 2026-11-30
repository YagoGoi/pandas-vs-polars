"""Definição das operações medidas (as mesmas dos bench_*.py), usada por medir_memoria.py
e testar_groupby.py. Mantenha em sincronia com bench_pandas.py, bench_polars.py e
bench_polars_lazy.py se alterar alguma operação."""
import json
import subprocess
import sys

from common import MARCA

FORMATO_DATA = "%m/%d/%Y %I:%M:%S %p"
DTYPES_CSV = {"Model Year": "int32", "Odometer Reading": "float64", "Hybrid": "bool",
              "displacement_l": "float64", "cylinders": "float64", "horsepower": "float64",
              "Inspection Certificate Number": "str", "NYVIP Unit Number": "str"}
BIBLIOTECAS = ["pandas", "polars", "polars_lazy"]
OPERACOES = ["leitura_csv", "leitura_parquet", "conversao_data", "filtro", "filtro_texto",
             "groupby_baixa_cardinalidade", "groupby_alta_cardinalidade", "join", "ordenacao",
             "nova_coluna", "escrita_parquet", "pipeline_completo"]
SEM_DF = {"leitura_csv", "leitura_parquet", "pipeline_completo"}  # partem de um processo "limpo"


class Ctx:
    pass


def carregar(lib, parquet, lookup, com_df):
    """Importa a biblioteca e carrega os dados (FORA da medição)."""
    c = Ctx()
    c.parquet = str(parquet)
    if lib == "pandas":
        import pandas as pd
        c.lib, c.lookup = pd, pd.read_parquet(lookup)
        c.df = pd.read_parquet(parquet) if com_df else None
    else:
        import polars as pl
        c.lib, c.lookup = pl, pl.read_parquet(lookup)
        c.df = pl.read_parquet(parquet) if com_df else None
    return c


def operacoes(lib, c, csv, saida):
    """Retorna {operacao: (funcao_sem_argumentos, extrator_de_linhas)}."""
    df, lk, p, csv, saida = c.df, c.lookup, c.parquet, str(csv), str(saida)
    n_df = lambda _: len(df)
    if lib == "pandas":
        pd = c.lib

        def pipeline():
            x = pd.read_parquet(p)
            x = x[(x["Model Year"] >= 2015) & (x["Safety Inspection Result"] == "PASS")]
            x = x.merge(lk, on=["Make Code", "Model Name"], how="inner")
            r = x.groupby(["Make Code", "Model Year"], dropna=False).agg(
                qtd=("VIN", "count"), odometro_medio=("Odometer Reading", "mean"),
                odometro_medio_modelo=("odometro_medio_modelo", "mean"))
            return r.sort_values("qtd", ascending=False)
        return {
            "leitura_csv": (lambda: pd.read_csv(csv, dtype=DTYPES_CSV), len),
            "leitura_parquet": (lambda: pd.read_parquet(p), len),
            "conversao_data": (lambda: pd.to_datetime(df["Inspection Date"], format=FORMATO_DATA, errors="coerce"), len),
            "filtro": (lambda: df[(df["Model Year"] >= 2015) & (df["Fuel Type"] == "GASOLINE")
                                  & (df["Odometer Reading"] > 50000) & (df["Safety Inspection Result"] == "PASS")], len),
            "filtro_texto": (lambda: df[df["Model Name"].str.contains("F1", na=False)], len),
            "groupby_baixa_cardinalidade": (lambda: df.groupby(["Make Code", "Model Year"], dropna=False).agg(
                qtd=("VIN", "count"), odometro_medio=("Odometer Reading", "mean"),
                cilindros_medio=("cylinders", "mean"), cilindrada_max=("displacement_l", "max")), len),
            "groupby_alta_cardinalidade": (lambda: df.groupby(["Make Code", "Model Name", "Model Year"], dropna=False).agg(
                qtd=("VIN", "count"), odometro_medio=("Odometer Reading", "mean")), len),
            "join": (lambda: df.merge(lk, on=["Make Code", "Model Name"], how="inner"), len),
            "ordenacao": (lambda: df.sort_values(["Model Year", "Odometer Reading"]), len),
            "nova_coluna": (lambda: df.assign(idade=2024 - df["Model Year"],
                            km_por_ano=df["Odometer Reading"] / (2024 - df["Model Year"]).clip(lower=1)), len),
            "escrita_parquet": (lambda: df.to_parquet(saida, index=False), n_df),
            "pipeline_completo": (pipeline, len),
        }

    pl = c.lib
    schema_csv = {"Model Year": pl.Int32, "Odometer Reading": pl.Int64, "Hybrid": pl.Boolean,
                  "displacement_l": pl.Float64, "cylinders": pl.Int32, "horsepower": pl.Float64,
                  "Inspection Certificate Number": pl.String, "NYVIP Unit Number": pl.String}
    filtro = ((pl.col("Model Year") >= 2015) & (pl.col("Fuel Type") == "GASOLINE")
              & (pl.col("Odometer Reading") > 50000) & (pl.col("Safety Inspection Result") == "PASS"))
    agg_baixa = [pl.col("VIN").count().alias("qtd"), pl.col("Odometer Reading").mean().alias("odometro_medio"),
                 pl.col("cylinders").mean().alias("cilindros_medio"), pl.col("displacement_l").max().alias("cilindrada_max")]
    agg_alta = [pl.col("VIN").count().alias("qtd"), pl.col("Odometer Reading").mean().alias("odometro_medio")]
    cols_novas = [(2024 - pl.col("Model Year")).alias("idade"),
                  (pl.col("Odometer Reading") / (2024 - pl.col("Model Year")).clip(lower_bound=1)).alias("km_por_ano")]
    data = pl.col("Inspection Date").str.to_datetime(FORMATO_DATA, strict=False)
    k_baixa, k_alta, k_join = ["Make Code", "Model Year"], ["Make Code", "Model Name", "Model Year"], ["Make Code", "Model Name"]
    if lib == "polars":
        def pipeline():
            x = pl.read_parquet(p).filter((pl.col("Model Year") >= 2015) & (pl.col("Safety Inspection Result") == "PASS"))
            x = x.join(lk, on=k_join, how="inner")
            r = x.group_by(k_baixa).agg(pl.col("VIN").count().alias("qtd"), pl.col("Odometer Reading").mean().alias("odometro_medio"),
                                        pl.col("odometro_medio_modelo").mean().alias("odometro_medio_modelo"))
            return r.sort("qtd", descending=True)
        return {
            "leitura_csv": (lambda: pl.read_csv(csv, schema_overrides=schema_csv), len),
            "leitura_parquet": (lambda: pl.read_parquet(p), len),
            "conversao_data": (lambda: df.get_column("Inspection Date").str.to_datetime(FORMATO_DATA, strict=False), len),
            "filtro": (lambda: df.filter(filtro), len),
            "filtro_texto": (lambda: df.filter(pl.col("Model Name").str.contains("F1")), len),
            "groupby_baixa_cardinalidade": (lambda: df.group_by(k_baixa).agg(agg_baixa), len),
            "groupby_alta_cardinalidade": (lambda: df.group_by(k_alta).agg(agg_alta), len),
            "join": (lambda: df.join(lk, on=k_join, how="inner"), len),
            "ordenacao": (lambda: df.sort(["Model Year", "Odometer Reading"]), len),
            "nova_coluna": (lambda: df.with_columns(cols_novas), len),
            "escrita_parquet": (lambda: df.write_parquet(saida), n_df),
            "pipeline_completo": (pipeline, len),
        }
    # polars_lazy
    return {
        "leitura_csv": (lambda: pl.scan_csv(csv, schema_overrides=schema_csv).collect(), len),
        "leitura_parquet": (lambda: pl.scan_parquet(p).collect(), len),
        "conversao_data": (lambda: df.lazy().select(data).collect(), len),
        "filtro": (lambda: df.lazy().filter(filtro).collect(), len),
        "filtro_texto": (lambda: df.lazy().filter(pl.col("Model Name").str.contains("F1")).collect(), len),
        "groupby_baixa_cardinalidade": (lambda: df.lazy().group_by(k_baixa).agg(agg_baixa).collect(), len),
        "groupby_alta_cardinalidade": (lambda: df.lazy().group_by(k_alta).agg(agg_alta).collect(), len),
        "join": (lambda: df.lazy().join(lk.lazy(), on=k_join, how="inner").collect(), len),
        "ordenacao": (lambda: df.lazy().sort(["Model Year", "Odometer Reading"]).collect(), len),
        "nova_coluna": (lambda: df.lazy().with_columns(cols_novas).collect(), len),
        "escrita_parquet": (lambda: df.lazy().sink_parquet(saida), n_df),
        "pipeline_completo": (lambda: (
            pl.scan_parquet(p).filter((pl.col("Model Year") >= 2015) & (pl.col("Safety Inspection Result") == "PASS"))
            .join(lk.lazy(), on=k_join, how="inner").group_by(k_baixa)
            .agg(pl.col("VIN").count().alias("qtd"), pl.col("Odometer Reading").mean().alias("odometro_medio"),
                 pl.col("odometro_medio_modelo").mean().alias("odometro_medio_modelo"))
            .sort("qtd", descending=True).collect()), len),
    }


def executar_worker(cmd):
    """Roda um worker em processo novo e devolve o dict que ele imprimiu (ou {'erro': ...})."""
    p = subprocess.run([sys.executable] + [str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode != 0:
        return {"erro": (p.stderr.strip().splitlines() or ["falhou"])[-1][:300]}
    for linha in p.stdout.splitlines():
        if linha.startswith(MARCA):
            return json.loads(linha[len(MARCA):])
    return {"erro": "worker sem resultado"}
