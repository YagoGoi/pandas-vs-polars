"""Roda cada benchmark N vezes e junta os resultados em CSVs.

Cada execução usa um processo novo, e a ordem das bibliotecas é
sorteada a cada rodada. Arquivos gravados na pasta --saida:

- resultados_brutos.csv: uma linha por biblioteca, execução e operação;
- resumo_estatistico.csv: média, mediana, desvio, mínimo, máximo, CV e
  IC95 por biblioteca e operação;
- comparativo.csv: comparação par a par (speedup, memória, p-valor);
- ambiente.csv: hardware, sistema e versões, para a metodologia.
"""
import argparse
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

# Pasta com common.py e operacoes.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comum"))
from common import MARCA

AQUI = Path(__file__).resolve().parent
BIBLIOTECAS = {"pandas": "bench_pandas.py", "polars": "bench_polars.py",
               "polars_lazy": "bench_polars_lazy.py"}

# Pares comparados: (referência, alternativa).
PARES = [("pandas", "polars"), ("pandas", "polars_lazy"), ("polars", "polars_lazy")]


def executar(script, csv, parquet, dados):
    """Roda um script de benchmark e devolve (métricas, duração do processo)."""
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, str(AQUI / script),
                        "--csv", str(csv), "--parquet", str(parquet),
                        "--dados", str(dados)],
                       capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{script} falhou:\n{p.stderr}")
    # As métricas vêm em JSON na linha que começa com MARCA.
    for linha in p.stdout.splitlines():
        if linha.startswith(MARCA):
            return json.loads(linha[len(MARCA):]), wall
    raise RuntimeError(f"{script} não retornou resultado:\n{p.stdout}")


def salvar_ambiente(path, args, csv, parquet, dados):
    """Grava em CSV a máquina, as versões e os parâmetros da rodada."""
    info = {
        "data_execucao": datetime.now().isoformat(timespec="seconds"),
        "sistema_operacional": platform.platform(),
        "processador": platform.processor() or platform.machine(),
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / 1024 ** 3, 2),
        "python": platform.python_version(),
        "pandas": version("pandas"),
        "polars": version("polars"),
        "numpy": version("numpy"),
        "pyarrow": version("pyarrow"),
        "execucoes_validas": args.execucoes,
        "execucoes_warmup_descartadas": args.warmup,
        "seed_ordem": args.seed,
        "arquivo_csv": csv.name,
        "tamanho_csv_mb": round(csv.stat().st_size / 1024 ** 2, 1),
        "tamanho_parquet_mb": round((parquet).stat().st_size / 1024 ** 2, 1),
        "linhas_dataset": pq.ParquetFile(parquet).metadata.num_rows,
    }
    pd.DataFrame([info]).T.reset_index().rename(
        columns={"index": "parametro", 0: "valor"}).to_csv(path, index=False)


def estatisticas(serie):
    """Calcula as estatísticas descritivas e o IC95 da média de uma série.

    Usa a distribuição t quando o scipy está instalado e 1,96 quando não.
    """
    n = len(serie)
    media, dp = serie.mean(), serie.std(ddof=1) if n > 1 else 0.0
    try:
        from scipy import stats
        t = stats.t.ppf(0.975, n - 1) if n > 1 else 0.0
    except ImportError:
        t = 1.96
    return {
        "n": n, "media": media, "mediana": serie.median(), "desvio_padrao": dp,
        "minimo": serie.min(), "maximo": serie.max(),
        "cv_pct": (dp / media * 100) if media else np.nan,
        "ic95_inferior": media - t * dp / np.sqrt(n),
        "ic95_superior": media + t * dp / np.sqrt(n),
    }


def main():
    """Roda as execuções, calcula as estatísticas e grava os CSVs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--execucoes", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--csv", required=True, help="CSV original de inspeções")
    ap.add_argument("--parquet", default=None,
                    help="Parquet tipado (padrão: <dados>/veiculos_tipado.parquet, criado por preparar_dados.py)")
    ap.add_argument("--dados", default="dados", help="pasta criada por preparar_dados.py")
    ap.add_argument("--saida", required=True,
                    help="pasta do tamanho (ex.: resultados/benchmark/medio)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csv = Path(args.csv)
    dados, saida = Path(args.dados), Path(args.saida)
    parquet = Path(args.parquet) if args.parquet else dados / "veiculos_tipado.parquet"
    for f in (csv, parquet, dados / "lookup_modelo.parquet"):
        if not f.exists():
            sys.exit(f"Arquivo não encontrado: {f}\n"
                     "Rode antes 'python preparar_dados.py' (prepara pequeno, medio e grande em "
                     "dados/preparados/<tamanho>/) e aponte --dados para a pasta do tamanho, "
                     "por exemplo: --dados dados/preparados/pequeno\n"
                     "Para rodar todos os tamanhos de uma vez, use: python rodar_escalas.py")
    saida.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    linhas = []

    # Execuções. As de warmup rodam, mas não entram nos resultados.
    total = args.warmup + args.execucoes
    for r in range(total):
        ordem = list(BIBLIOTECAS)
        rng.shuffle(ordem)  # para nenhuma biblioteca se beneficiar sempre do cache de disco
        for pos, lib in enumerate(ordem, 1):
            res, wall = executar(BIBLIOTECAS[lib], csv, parquet, dados)
            tag = "warmup" if r < args.warmup else f"{r - args.warmup + 1}/{args.execucoes}"
            print(f"[{tag}] {lib:<11} processo={wall:6.2f}s")
            if r < args.warmup:
                continue
            exec_n = r - args.warmup + 1
            for op in res["operacoes"]:
                linhas.append({"biblioteca": lib, "versao": res["versao"],
                               "execucao": exec_n, "ordem_na_rodada": pos, **op})
            # Linha extra com o tempo e o pico de memória do processo inteiro.
            linhas.append({"biblioteca": lib, "versao": res["versao"],
                           "execucao": exec_n, "ordem_na_rodada": pos,
                           "operacao": "processo_total", "tempo_s": wall,
                           "rss_pico_mb": res["pico_rss_processo_mb"],
                           "delta_mem_mb": np.nan, "linhas_resultado": np.nan})

    bruto = pd.DataFrame(linhas)
    bruto.to_csv(saida / "resultados_brutos.csv", index=False)

    # Resumo estatístico por biblioteca e operação.
    ordem_ops = list(dict.fromkeys(bruto["operacao"]))
    resumo = []
    for lib in BIBLIOTECAS:
        for op in ordem_ops:
            sub = bruto[(bruto.biblioteca == lib) & (bruto.operacao == op)]
            linha = {"biblioteca": lib, "operacao": op}
            for metrica, col in [("tempo_s", "tempo_s"), ("rss_pico_mb", "rss_pico_mb"),
                                 ("delta_mem_mb", "delta_mem_mb")]:
                s = sub[col].dropna()
                if s.empty:
                    continue
                for k, v in estatisticas(s).items():
                    linha[f"{metrica}_{k}"] = v
            resumo.append(linha)
    pd.DataFrame(resumo).to_csv(saida / "resumo_estatistico.csv", index=False)

    # Comparação par a par. Sem scipy, o teste de Mann-Whitney fica de fora.
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        mannwhitneyu = None
    comp = []
    for ref, alt in PARES:
        for op in ordem_ops:
            a = bruto[(bruto.biblioteca == ref) & (bruto.operacao == op)]
            b = bruto[(bruto.biblioteca == alt) & (bruto.operacao == op)]
            ta, tb = a["tempo_s"], b["tempo_s"]
            da, db = a["delta_mem_mb"].median(), b["delta_mem_mb"].median()
            la, lb = a["linhas_resultado"].iloc[0], b["linhas_resultado"].iloc[0]
            linha = {
                "referencia": ref, "alternativa": alt, "operacao": op,
                "mediana_tempo_referencia_s": ta.median(),
                "mediana_tempo_alternativa_s": tb.median(),
                "speedup_alt_vs_ref": ta.median() / tb.median(),
                "reducao_tempo_pct": (1 - tb.median() / ta.median()) * 100,
                "mais_rapido": alt if tb.median() < ta.median() else ref,
                "mediana_rss_pico_referencia_mb": a["rss_pico_mb"].median(),
                "mediana_rss_pico_alternativa_mb": b["rss_pico_mb"].median(),
                "mediana_delta_mem_referencia_mb": da,
                "mediana_delta_mem_alternativa_mb": db,
                "razao_delta_mem_ref_sobre_alt": (da / db) if db and db > 0 else np.nan,
                "linhas_referencia": la, "linhas_alternativa": lb,
                # As duas bibliotecas devem devolver o mesmo número de linhas.
                "resultados_consistentes": (la == lb) if op != "processo_total" else np.nan,
            }
            if mannwhitneyu is not None:
                linha["p_valor_mann_whitney"] = mannwhitneyu(
                    ta, tb, alternative="two-sided").pvalue
                linha["significativo_5pct"] = linha["p_valor_mann_whitney"] < 0.05
            comp.append(linha)
    comp = pd.DataFrame(comp)
    comp.to_csv(saida / "comparativo.csv", index=False)

    salvar_ambiente(saida / "ambiente.csv", args, csv, parquet, dados)

    print("\n=== Mediana do tempo (s) ===")
    tab = bruto.groupby(["operacao", "biblioteca"])["tempo_s"].median().unstack()
    print(tab.reindex(ordem_ops)[list(BIBLIOTECAS)].round(4).to_string())
    print(f"\nArquivos salvos em: {saida.resolve()}")


if __name__ == "__main__":
    main()
