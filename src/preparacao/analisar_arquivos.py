"""Diagnóstico do CSV e do Parquet: tipos, nulos, exemplos e alertas por coluna.

Uso básico::

    python analisar_arquivos.py --csv dados/originais/veiculos.csv --parquet dados/originais/veiculos.parquet

Com --testar-leitura, também lê os arquivos inteiros com pandas e
Polars (usa bastante RAM)::

    python analisar_arquivos.py --csv ... --parquet ... --testar-leitura

Arquivos gravados em --saida (padrão: resultados/preparacao):

- diagnostico_colunas.csv: uma linha por coluna (tipos, nulos,
  exemplos, alertas);
- diagnostico_arquivos.csv: dados gerais dos arquivos e do ambiente;
- amostra_parquet.csv: 5 primeiras linhas do Parquet;
- amostra_csv.csv: 5 primeiras linhas do CSV, tudo como texto;
- diagnostico_leitura.csv (com --testar-leitura): resultado, linhas e
  tempo por biblioteca;
- diagnostico_tipos_leitura.csv (com --testar-leitura): tipo de cada
  coluna após a leitura completa.
"""
import argparse
import gc
import platform
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow.parquet as pq

# Formatos de data reconhecidos: 07/31/2024 08:37:14 AM e 2024-07-31.
REGEX_DATA_MDY = r"^\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}:\d{2} [AP]M$"
REGEX_DATA_ISO = r"^\d{4}-\d{2}-\d{2}"

# Percentual mínimo de valores de texto que parecem outro tipo para gerar alerta.
LIMIAR = 99.0


# Utilidades

def curto(valor, n=60):
    """Converte para texto e corta em n caracteres."""
    s = str(valor)
    return s if len(s) <= n else s[: n - 3] + "..."


def mb(caminho):
    """Devolve o tamanho do arquivo em MB."""
    return round(Path(caminho).stat().st_size / 1024 ** 2, 2)


def csv_texto(caminho, n_rows=None, lazy=False):
    """Lê o CSV com todas as colunas como texto.

    Tenta os dois nomes de parâmetro, porque ele mudou entre versões do
    Polars.
    """
    for kw in ({"infer_schema": False}, {"infer_schema_length": 0}):
        try:
            if lazy:
                return pl.scan_csv(caminho, **kw)
            return pl.read_csv(caminho, n_rows=n_rows, **kw)
        except TypeError:
            continue
    raise RuntimeError("Versão do polars sem suporte a leitura do CSV como texto.")


def exprs_perfil_texto(c):
    """Monta as expressões que contam que tipo cada valor de c parece ter."""
    s = pl.col(c)
    return [
        s.is_not_null().sum().alias("p_nao_nulos"),
        (s.str.len_chars() == 0).sum().alias("p_vazios"),
        s.str.contains(r"^\s*[-+]?\d+\s*$").sum().alias("p_inteiro"),
        s.str.contains(r"^\s*[-+]?\d*\.\d+\s*$").sum().alias("p_decimal"),
        s.str.to_lowercase().is_in(["true", "false"]).sum().alias("p_booleano"),
        s.str.contains(REGEX_DATA_MDY).sum().alias("p_data_mdy"),
        s.str.contains(REGEX_DATA_ISO).sum().alias("p_data_iso"),
        s.str.len_chars().max().alias("p_tamanho_max"),
    ]


def perfil_texto(lf, c, prefixo):
    """Calcula o percentual de valores de c que parecem inteiro, decimal, booleano ou data."""
    try:
        r = lf.select(exprs_perfil_texto(c)).collect().row(0, named=True)
    except Exception as e:  # noqa: BLE001
        return {f"{prefixo}erro_perfil": curto(e, 120)}
    nn = r["p_nao_nulos"] or 0

    def pct(x):
        """Percentual sobre os valores não nulos."""
        return round((x or 0) / nn * 100, 2) if nn else None

    return {
        f"{prefixo}vazios": r["p_vazios"] or 0,
        f"{prefixo}pct_parece_inteiro": pct(r["p_inteiro"]),
        f"{prefixo}pct_parece_decimal": pct(r["p_decimal"]),
        f"{prefixo}pct_parece_booleano": pct(r["p_booleano"]),
        f"{prefixo}pct_parece_data": pct(max(r["p_data_mdy"] or 0, r["p_data_iso"] or 0)),
        f"{prefixo}tamanho_max_texto": r["p_tamanho_max"],
    }


def exemplos(lf, c, k=3):
    """Devolve até k valores distintos de c, tirados das primeiras 500 linhas não nulas."""
    try:
        s = lf.select(pl.col(c)).drop_nulls().head(500).collect()[c]
        vals = s.unique(maintain_order=True).head(k).to_list()
        return " | ".join(curto(v, 40) for v in vals)
    except Exception as e:  # noqa: BLE001
        return f"(erro: {curto(e, 60)})"


def estatisticas_parquet(lf, c, dtype):
    """Calcula nulos, únicos, mínimo, máximo e perfil de texto da coluna c.

    Lê só essa coluna do Parquet.
    """
    info = {}
    try:
        exprs = [pl.len().alias("linhas"),
                 pl.col(c).null_count().alias("nulos"),
                 pl.col(c).n_unique().alias("unicos_contando_nulo")]
        # Mínimo e máximo não existem para listas e structs.
        nested = False
        try:
            nested = dtype.is_nested()
        except Exception:  # noqa: BLE001
            pass
        if not nested:
            exprs += [pl.col(c).min().alias("minimo"), pl.col(c).max().alias("maximo")]
        r = lf.select(exprs).collect().row(0, named=True)
        info["nulos_parquet"] = r["nulos"]
        info["pct_nulos_parquet"] = round(r["nulos"] / r["linhas"] * 100, 2) if r["linhas"] else None
        info["unicos_parquet"] = r["unicos_contando_nulo"]
        info["minimo_parquet"] = curto(r.get("minimo"))
        info["maximo_parquet"] = curto(r.get("maximo"))
        # Com poucos valores distintos, mostra os 5 mais frequentes.
        if r["unicos_contando_nulo"] <= 30:
            top = (lf.select(pl.col(c)).group_by(c).len()
                   .sort("len", descending=True).head(5).collect())
            info["valores_mais_frequentes_parquet"] = " | ".join(
                f"{curto(v, 25)} ({n})" for v, n in zip(top[c].to_list(), top["len"].to_list()))
    except Exception as e:  # noqa: BLE001
        info["erro_analise_parquet"] = curto(e, 120)
    if dtype == pl.String:
        info.update(perfil_texto(lf, c, "parquet_"))
    info["exemplos_parquet"] = exemplos(lf, c)
    return info


# Principal

def main():
    """Analisa os dois arquivos e grava os CSVs de diagnóstico."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--saida", default="resultados/preparacao")
    ap.add_argument("--linhas-amostra", type=int, default=500_000,
                    help="linhas do CSV usadas na análise de texto e na inferência do pandas")
    ap.add_argument("--testar-leitura", action="store_true",
                    help="tenta ler os arquivos inteiros com pandas e polars (usa muita RAM)")
    a = ap.parse_args()

    out = Path(a.saida)
    out.mkdir(parents=True, exist_ok=True)
    n = a.linhas_amostra

    # Esquemas e amostras.
    pa_schema = pq.read_schema(a.parquet)
    lf_pq = pl.scan_parquet(a.parquet)
    pl_schema_pq = lf_pq.collect_schema()
    pl_schema_csv = pl.scan_csv(a.csv).collect_schema()  # tipos que o Polars infere sozinho

    print("Lendo amostra do Parquet para o pandas...")
    pf = pq.ParquetFile(a.parquet)
    pd_pq = next(pf.iter_batches(batch_size=n)).to_pandas()
    print("Lendo amostra do CSV com pandas e polars (texto)...")
    pd_csv = pd.read_csv(a.csv, nrows=n)
    df_txt = csv_texto(a.csv, n_rows=n)
    lf_txt = df_txt.lazy()

    cols_pq = list(pl_schema_pq.names())
    cols_csv = list(pl_schema_csv.names())
    todas = cols_pq + [c for c in cols_csv if c not in cols_pq]

    # Uma linha por coluna.
    linhas = []
    for i, c in enumerate(todas, 1):
        print(f"[{i}/{len(todas)}] {c}")
        no_pq, no_csv = c in cols_pq, c in cols_csv
        row = {"coluna": c, "no_parquet": no_pq, "no_csv": no_csv}
        alertas = []

        if no_pq:
            row["tipo_parquet_pyarrow"] = str(pa_schema.field(c).type)
            row["tipo_parquet_polars"] = str(pl_schema_pq[c])
            row["tipo_parquet_pandas_amostra"] = str(pd_pq[c].dtype)
            row.update(estatisticas_parquet(lf_pq, c, pl_schema_pq[c]))
        else:
            alertas.append("so_no_csv")

        if no_csv:
            row["tipo_csv_polars_inferido"] = str(pl_schema_csv[c])
            row["tipo_csv_pandas_amostra"] = str(pd_csv[c].dtype)
            row["nulos_csv_amostra"] = int(df_txt[c].null_count())
            row.update(perfil_texto(lf_txt, c, "csv_"))
            row["exemplos_csv"] = exemplos(lf_txt, c)
        else:
            alertas.append("so_no_parquet")

        # Alertas: tipos diferentes entre os arquivos, ou texto que parece outro tipo.
        if no_pq and no_csv and str(pl_schema_pq[c]) != str(pl_schema_csv[c]):
            alertas.append("tipo_difere_csv_vs_parquet")
        if no_pq and pl_schema_pq[c] == pl.String:
            for rotulo, chave in [("inteiro", "pct_parece_inteiro"), ("decimal", "pct_parece_decimal"),
                                  ("booleano", "pct_parece_booleano"), ("data", "pct_parece_data")]:
                v = row.get(f"parquet_{chave}")
                if v is not None and v >= LIMIAR:
                    alertas.append(f"parquet_texto_parece_{rotulo}")
        if no_csv and pl_schema_csv[c] == pl.String:
            for rotulo, chave in [("inteiro", "pct_parece_inteiro"), ("decimal", "pct_parece_decimal"),
                                  ("booleano", "pct_parece_booleano")]:
                v = row.get(f"csv_{chave}")
                if v is not None and v >= LIMIAR:
                    alertas.append(f"csv_polars_inferiu_texto_mas_parece_{rotulo}")
        row["alertas"] = "; ".join(alertas)
        linhas.append(row)

    ordem = ["coluna", "no_parquet", "no_csv", "alertas",
             "tipo_parquet_pyarrow", "tipo_parquet_polars", "tipo_parquet_pandas_amostra",
             "tipo_csv_polars_inferido", "tipo_csv_pandas_amostra",
             "nulos_parquet", "pct_nulos_parquet", "unicos_parquet", "minimo_parquet", "maximo_parquet",
             "valores_mais_frequentes_parquet", "exemplos_parquet",
             "parquet_vazios", "parquet_pct_parece_inteiro", "parquet_pct_parece_decimal",
             "parquet_pct_parece_booleano", "parquet_pct_parece_data", "parquet_tamanho_max_texto",
             "nulos_csv_amostra", "csv_vazios", "csv_pct_parece_inteiro", "csv_pct_parece_decimal",
             "csv_pct_parece_booleano", "csv_pct_parece_data", "csv_tamanho_max_texto", "exemplos_csv"]
    colunas = pd.DataFrame(linhas)
    extras = [c for c in colunas.columns if c not in ordem]  # por exemplo, colunas de erro
    colunas = colunas.reindex(columns=[c for c in ordem if c in colunas.columns] + extras)
    colunas.to_csv(out / "diagnostico_colunas.csv", index=False)

    # Informações gerais dos arquivos e do ambiente.
    meta = pq.ParquetFile(a.parquet).metadata
    try:
        linhas_csv = csv_texto(a.csv, lazy=True).select(pl.len()).collect().item()
    except Exception as e:  # noqa: BLE001
        linhas_csv = f"erro: {curto(e, 80)}"
    with open(a.csv, "r", encoding="utf-8", errors="replace") as f:
        cabecalho = f.readline().strip()
    try:
        compressao = meta.row_group(0).column(0).compression
    except Exception:  # noqa: BLE001
        compressao = None
    geral = {
        "python": platform.python_version(), "sistema": platform.platform(),
        "pandas": version("pandas"), "polars": version("polars"), "pyarrow": version("pyarrow"),
        "csv_arquivo": Path(a.csv).name, "csv_tamanho_mb": mb(a.csv),
        "csv_linhas_dados": linhas_csv, "csv_colunas": len(cols_csv),
        "csv_cabecalho": cabecalho,
        "parquet_arquivo": Path(a.parquet).name, "parquet_tamanho_mb": mb(a.parquet),
        "parquet_linhas": meta.num_rows, "parquet_colunas": meta.num_columns,
        "parquet_row_groups": meta.num_row_groups, "parquet_compressao": compressao,
        "parquet_criado_por": meta.created_by,
        "linhas_csv_igual_parquet": (linhas_csv == meta.num_rows) if isinstance(linhas_csv, int) else None,
        "colunas_so_no_csv": ", ".join(c for c in cols_csv if c not in cols_pq),
        "colunas_so_no_parquet": ", ".join(c for c in cols_pq if c not in cols_csv),
        "linhas_amostra_csv": n,
    }
    pd.DataFrame(list(geral.items()), columns=["parametro", "valor"]).to_csv(
        out / "diagnostico_arquivos.csv", index=False)

    lf_pq.head(5).collect().write_csv(out / "amostra_parquet.csv")
    df_txt.head(5).write_csv(out / "amostra_csv.csv")

    # Leitura completa (só com --testar-leitura).
    if a.testar_leitura:
        casos = [("pandas", "csv", lambda: pd.read_csv(a.csv)),
                 ("polars", "csv", lambda: pl.read_csv(a.csv)),
                 ("pandas", "parquet", lambda: pd.read_parquet(a.parquet)),
                 ("polars", "parquet", lambda: pl.read_parquet(a.parquet))]
        res, tipos = [], []
        for lib, fmt, f in casos:
            print(f"Lendo por completo: {lib} / {fmt} ...")
            r = {"biblioteca": lib, "formato": fmt, "ok": False, "erro": "", "linhas": None, "tempo_s": None}
            try:
                t0 = time.perf_counter()
                df = f()
                r["tempo_s"] = round(time.perf_counter() - t0, 3)
                r["linhas"] = len(df) if lib == "pandas" else df.height
                r["ok"] = True
                dts = df.dtypes if lib == "pandas" else df.schema
                nomes = list(df.columns)
                valores = [str(x) for x in (dts.tolist() if lib == "pandas" else dts.values())]
                tipos += [{"biblioteca": lib, "formato": fmt, "coluna": c, "tipo": t}
                          for c, t in zip(nomes, valores)]
                del df
            except Exception as e:  # noqa: BLE001
                r["erro"] = curto(e, 300)
            gc.collect()  # libera a memória antes da próxima leitura
            res.append(r)
        pd.DataFrame(res).to_csv(out / "diagnostico_leitura.csv", index=False)
        pd.DataFrame(tipos).to_csv(out / "diagnostico_tipos_leitura.csv", index=False)

    # Resumo no terminal.
    print("\n=== Alertas por coluna ===")
    com_alerta = colunas[colunas["alertas"].fillna("") != ""]
    if com_alerta.empty:
        print("Nenhum alerta.")
    for _, r in com_alerta.iterrows():
        print(f"- {r['coluna']}: {r['alertas']}")
    print(f"\nArquivos gerados em: {out.resolve()}")
    print("Confira diagnostico_colunas.csv e diagnostico_arquivos.csv "
          "(e diagnostico_leitura.csv, se usou --testar-leitura).")


if __name__ == "__main__":
    main()
