"""Gera o CSV de cada Parquet, com o mesmo conteúdo.

O original do conjunto de dados só existe em Parquet, mas o benchmark
também mede a leitura de CSV. Este script grava um CSV para cada
Parquet usando o Polars em modo streaming, sem carregar o arquivo
inteiro na memória. No fim, confere se o CSV tem o mesmo número de
linhas do Parquet.

Modo 1, todos os tamanhos de uma vez (pequeno, medio e grande)::

    python converter_csv.py
    python converter_csv.py --tamanhos pequeno medio grande --pasta-dados dados/originais

Lê dados/originais/veiculos_<tamanho>.parquet e grava
veiculos_<tamanho>.csv na mesma pasta. CSVs já existentes são pulados;
use --refazer para refazê-los.

Modo 2, um único arquivo::

    python converter_csv.py --parquet dados/originais/veiculos.parquet
    python converter_csv.py --parquet dados/originais/veiculos.parquet --csv outro/lugar.csv
"""
import argparse
import sys
import time
from pathlib import Path

import polars as pl


def converter(parquet, csv):
    """Grava o CSV a partir do Parquet e confere o número de linhas."""
    parquet, csv = Path(parquet), Path(csv)
    csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv.with_name(csv.name + ".tmp")  # só vira o arquivo final se tudo der certo
    t0 = time.perf_counter()
    pl.scan_parquet(parquet).sink_csv(tmp)

    # Lê o CSV como texto só para contar as linhas, sem inferir tipos.
    linhas_pq = pl.scan_parquet(parquet).select(pl.len()).collect().item()
    linhas_csv = pl.scan_csv(tmp, infer_schema=False).select(pl.len()).collect().item()
    if linhas_csv != linhas_pq:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"O CSV ficou com {linhas_csv:,} linhas, mas o Parquet tem {linhas_pq:,}.")
    tmp.replace(csv)
    print(f"OK {csv}  ({linhas_csv:,} linhas, {csv.stat().st_size / 1024 ** 2:.1f} MB, "
          f"{time.perf_counter() - t0:.1f}s)")


def main():
    """Converte um arquivo (modo 2) ou todos os tamanhos (modo 1)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None, help="MODO 2: um único Parquet")
    ap.add_argument("--csv", default=None, help="MODO 2: CSV de saída (padrão: mesmo nome, com .csv)")
    ap.add_argument("--tamanhos", nargs="+", default=["pequeno", "medio", "grande"],
                    help="MODO 1: rótulos dos tamanhos (padrão: pequeno medio grande)")
    ap.add_argument("--pasta-dados", default="dados/originais", help="MODO 1: pasta dos Parquets")
    ap.add_argument("--prefixo", default="veiculos", help="MODO 1: arquivos <prefixo>_<tamanho>.parquet")
    ap.add_argument("--refazer", action="store_true", help="MODO 1: refaz CSVs que já existem")
    a = ap.parse_args()

    # Modo 2: um único arquivo.
    if a.parquet:
        arq = Path(a.parquet)
        if not arq.exists():
            sys.exit(f"Arquivo não encontrado: {arq}")
        converter(arq, a.csv or arq.with_suffix(".csv"))
        return

    # Modo 1: vários tamanhos.
    pasta = Path(a.pasta_dados)
    origens = {t: pasta / f"{a.prefixo}_{t}.parquet" for t in a.tamanhos}
    faltando = [str(p) for p in origens.values() if not p.exists()]
    if faltando:
        sys.exit("Arquivos não encontrados:\n  " + "\n  ".join(faltando))

    falhas = []
    for t, origem in origens.items():
        destino = origem.with_suffix(".csv")
        if destino.exists() and not a.refazer:
            print(f"{destino} já existe; pulando (use --refazer para refazer).")
            continue
        try:
            converter(origem, destino)
        except Exception as e:  # noqa: BLE001
            print(f"ERRO em {t}: {e}")
            falhas.append(t)
    if falhas:
        sys.exit(f"Tamanhos com erro: {', '.join(falhas)}")


if __name__ == "__main__":
    main()
