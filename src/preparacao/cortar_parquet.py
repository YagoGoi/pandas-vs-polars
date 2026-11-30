"""Corta um Parquet em duas partes e, se pedido, o CSV correspondente.

Por padrão, a parte 1 fica com a primeira metade das linhas e a parte 2
com o restante. O arquivo é lido em lotes, sem carregar tudo na
memória, e o esquema, as colunas e a compressão do Parquet original são
mantidos. Nenhum tipo é convertido.

Exemplos::

    # só a primeira metade
    python cortar_parquet.py --parquet dados/originais/veiculos_grande.parquet

    # as duas metades, e o CSV cortado nas mesmas linhas
    python cortar_parquet.py --parquet dados/originais/veiculos_grande.parquet --csv dados/originais/veiculos_grande.csv --parte ambas

    # metade sorteada, em vez de cortar por posição
    python cortar_parquet.py --parquet dados/originais/veiculos_grande.parquet --aleatorio

Arquivos gravados em --saida (padrão: a pasta do arquivo de entrada):

- <nome>_parte1.parquet (e .csv): a fração pedida, 50% por padrão;
- <nome>_parte2.parquet (e .csv): o restante, só com --parte segunda
  ou ambas.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def construir_mascara(total, n1, aleatorio, seed):
    """Marca com True as linhas da parte 1 e com False as da parte 2."""
    m = np.zeros(total, dtype=bool)
    if aleatorio:
        m[np.random.default_rng(seed).choice(total, size=n1, replace=False)] = True
    else:
        m[:n1] = True
    return m


def compressao_do_arquivo(pf):
    """Devolve a compressão usada no Parquet, ou snappy se não der para ler."""
    try:
        c = pf.metadata.row_group(0).column(0).compression.lower()
        return "none" if c == "uncompressed" else c
    except Exception:  # noqa: BLE001
        return "snappy"


def cortar_parquet(origem, destinos, mascara, linhas_por_lote):
    """Grava as partes do Parquet e devolve quantas linhas cada uma recebeu.

    destinos mapeia True para o caminho da parte 1 e False para o da
    parte 2, só com as partes pedidas.
    """
    pf = pq.ParquetFile(origem)
    compressao = compressao_do_arquivo(pf)
    # Grava em .tmp e só renomeia no fim, para não deixar arquivo incompleto.
    tmps = {v: d.with_name(d.name + ".tmp") for v, d in destinos.items()}
    escritores = {v: pq.ParquetWriter(t, pf.schema_arrow, compression=compressao)
                  for v, t in tmps.items()}
    gravadas = {v: 0 for v in destinos}
    pos = 0
    try:
        for lote in pf.iter_batches(batch_size=linhas_por_lote):
            m = mascara[pos:pos + lote.num_rows]
            pos += lote.num_rows
            for v, w in escritores.items():
                sel = m if v else ~m
                if sel.any():
                    w.write_table(pa.Table.from_batches([lote.filter(pa.array(sel))]))
                    gravadas[v] += int(sel.sum())
            print(f"  Parquet: {pos:,}/{len(mascara):,} linhas lidas", flush=True)
    finally:
        for w in escritores.values():
            w.close()
    for v, t in tmps.items():
        t.replace(destinos[v])
    return gravadas


def cortar_csv(origem, destinos, mascara):
    """Divide o CSV linha a linha com a mesma máscara do Parquet.

    Cada parte recebe o cabeçalho. Devolve quantas linhas cada parte
    recebeu.
    """
    total = len(mascara)
    marcas = mascara.tobytes()  # indexar bytes é bem mais rápido que indexar o array numpy
    tmps = {v: d.with_name(d.name + ".tmp") for v, d in destinos.items()}
    saidas = {v: open(t, "wb", buffering=1 << 20) for v, t in tmps.items()}
    gravadas = {v: 0 for v in destinos}
    try:
        with open(origem, "rb", buffering=1 << 20) as f:
            cabecalho = f.readline()
            for s in saidas.values():
                s.write(cabecalho)
            i = -1
            for i, linha in enumerate(f):
                if i >= total:
                    raise ValueError("O CSV tem mais linhas do que o Parquet.")
                v = bool(marcas[i])
                if v in saidas:
                    saidas[v].write(linha)
                    gravadas[v] += 1
                if i and i % 2_000_000 == 0:
                    print(f"  CSV: {i:,}/{total:,} linhas lidas", flush=True)
            if i + 1 != total:
                raise ValueError(f"O CSV tem {i + 1:,} linhas de dados, mas o Parquet tem {total:,}.")
    except Exception:
        # Em caso de erro, apaga os temporários e repassa a exceção.
        for s in saidas.values():
            s.close()
        for t in tmps.values():
            t.unlink(missing_ok=True)
        raise
    for s in saidas.values():
        s.close()
    for v, t in tmps.items():
        t.replace(destinos[v])
    return gravadas


def main():
    """Lê os argumentos, monta a máscara e corta os arquivos."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="Parquet de entrada")
    ap.add_argument("--csv", default=None, help="CSV correspondente, para cortar nas mesmas linhas")
    ap.add_argument("--fracao", type=float, default=0.5, help="fração da parte 1 (padrão: 0.5)")
    ap.add_argument("--parte", choices=["primeira", "segunda", "ambas"], default="primeira",
                    help="quais partes gravar (padrão: primeira)")
    ap.add_argument("--aleatorio", action="store_true",
                    help="sorteia as linhas da parte 1 (mantendo a ordem original) em vez de cortar por posição")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", default=None, help="pasta de saída (padrão: pasta do arquivo de entrada)")
    ap.add_argument("--nome", default=None, help="nome-base dos arquivos (padrão: nome do Parquet)")
    ap.add_argument("--linhas-por-lote", type=int, default=1_048_576)
    a = ap.parse_args()

    if not 0 < a.fracao < 1:
        raise SystemExit("--fracao deve estar entre 0 e 1 (exclusivo).")
    origem = Path(a.parquet)
    pasta = Path(a.saida) if a.saida else origem.parent
    pasta.mkdir(parents=True, exist_ok=True)
    nome = a.nome or origem.stem

    total = pq.ParquetFile(origem).metadata.num_rows
    n1 = int(round(total * a.fracao))
    print(f"Parquet: {total:,} linhas -> parte 1: {n1:,} | parte 2: {total - n1:,}"
          f"{' (sorteio aleatório)' if a.aleatorio else ' (corte por posição)'}")
    mascara = construir_mascara(total, n1, a.aleatorio, a.seed)

    # True é a parte 1 e False a parte 2, como na máscara.
    quais = {"primeira": [True], "segunda": [False], "ambas": [True, False]}[a.parte]
    rotulo = {True: "parte1", False: "parte2"}
    dest_pq = {v: pasta / f"{nome}_{rotulo[v]}.parquet" for v in quais}
    t0 = time.perf_counter()
    g_pq = cortar_parquet(origem, dest_pq, mascara, a.linhas_por_lote)
    for v, d in dest_pq.items():
        print(f"OK {d}  ({g_pq[v]:,} linhas, {d.stat().st_size / 1024 ** 2:.1f} MB)")

    if a.csv:
        dest_csv = {v: pasta / f"{nome}_{rotulo[v]}.csv" for v in quais}
        g_csv = cortar_csv(Path(a.csv), dest_csv, mascara)
        for v, d in dest_csv.items():
            print(f"OK {d}  ({g_csv[v]:,} linhas, {d.stat().st_size / 1024 ** 2:.1f} MB)")
            assert g_csv[v] == g_pq[v], "CSV e Parquet ficaram com nº de linhas diferente."

    print(f"\nConcluído em {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
