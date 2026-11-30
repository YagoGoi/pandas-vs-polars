"""Gera o Parquet tipado e a tabela auxiliar do join a partir dos Parquets originais.

No diagnóstico, todas as colunas do Parquet original estavam como
texto (Model Year, Odometer Reading, Hybrid etc.), o que impede
filtros numéricos, médias e outras contas. Este script converte cada
coluna para o tipo certo usando o pyarrow, que não favorece nenhuma das
bibliotecas comparadas, e lê o arquivo em lotes, sem carregar tudo na
memória.

Regras da conversão:

- strings vazias ("") viram nulo em todas as colunas de texto;
- Model Year, Odometer Reading e cylinders viram inteiro;
- displacement_l e horsepower viram decimal;
- Hybrid ("TRUE"/"FALSE") vira booleano;
- as demais colunas continuam texto, inclusive os IDs com zeros à
  esquerda e Inspection Date.

Modo 1, todos os tamanhos de uma vez (pequeno, medio e grande)::

    python preparar_dados.py
    python preparar_dados.py --tamanhos pequeno medio grande --pasta-dados dados/originais --saida dados/preparados

Lê dados/originais/veiculos_<tamanho>.parquet e grava em
dados/preparados/<tamanho>/. Tamanhos já preparados são pulados; use
--refazer para refazê-los.

Modo 2, um único arquivo::

    python preparar_dados.py --parquet dados/originais/veiculos.parquet --saida dados/preparados/<tamanho>

Cada pasta de saída recebe veiculos_tipado.parquet e lookup_modelo.parquet.
"""
import argparse
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ARQUIVO_TIPADO = "veiculos_tipado.parquet"
ARQUIVO_LOOKUP = "lookup_modelo.parquet"

COLUNAS_ESPERADAS = [
    "vin_pattern", "VIN", "Model Year", "Make Code", "Model Name", "Inspection Date",
    "Odometer Reading", "Fuel Type", "Hybrid", "Vehicle Weight Class", "NYVIP Unit Number",
    "Inspection Certificate Number", "Emission Control Device Check",
    "Safety Inspection Result", "displacement_l", "cylinders", "horsepower", "fuel_type",
]

# Tipo de destino de cada coluna convertida.
INTEIROS = {"Model Year": pa.int32(), "Odometer Reading": pa.int64(), "cylinders": pa.int32()}
DECIMAIS = ["displacement_l", "horsepower"]
BOOLEANOS = ["Hybrid"]


def eh_texto(tipo):
    """Diz se o tipo do pyarrow é texto."""
    return pa.types.is_string(tipo) or pa.types.is_large_string(tipo)


def converter_lote(lote):
    """Aplica as regras de conversão a um lote e devolve o lote convertido."""
    colunas = []
    for nome in lote.schema.names:
        col = lote.column(nome)
        if eh_texto(col.type):
            col = pc.if_else(pc.equal(col, ""), pa.scalar(None, col.type), col)
        if nome in INTEIROS:
            col = pc.cast(col, INTEIROS[nome])
        elif nome in DECIMAIS:
            col = pc.cast(col, pa.float64())
        elif nome in BOOLEANOS and eh_texto(col.type):
            maiusc = pc.utf8_upper(col)
            # Para com erro em vez de transformar valores inesperados em False.
            invalidos = pc.sum(pc.invert(pc.is_in(maiusc, pa.array(["TRUE", "FALSE"])))
                               .fill_null(False)).as_py() or 0
            if invalidos:
                raise ValueError(f"Coluna '{nome}' tem valores diferentes de TRUE/FALSE.")
            col = pc.equal(maiusc, "TRUE")
        colunas.append(col)
    return pa.RecordBatch.from_arrays(colunas, names=lote.schema.names)


def preparar(parquet, saida, linhas_por_grupo=1_048_576, compressao="snappy"):
    """Gera veiculos_tipado.parquet e lookup_modelo.parquet em saida."""
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)
    destino = out / ARQUIVO_TIPADO
    tmp = out / (ARQUIVO_TIPADO + ".tmp")  # só vira o arquivo final se tudo der certo
    tmp.unlink(missing_ok=True)

    pf = pq.ParquetFile(parquet)
    faltando = [c for c in COLUNAS_ESPERADAS if c not in pf.schema_arrow.names]
    if faltando:
        raise SystemExit(f"Colunas não encontradas em {parquet}: {faltando}\n"
                         f"Colunas existentes: {pf.schema_arrow.names}")

    print("Tipos originais:", {f.name: str(f.type) for f in pf.schema_arrow})
    total, t0, escritor, feitas = pf.metadata.num_rows, time.perf_counter(), None, 0
    try:
        for lote in pf.iter_batches(batch_size=linhas_por_grupo):
            conv = converter_lote(lote)
            # O escritor é criado no primeiro lote, quando o esquema novo já é conhecido.
            if escritor is None:
                escritor = pq.ParquetWriter(tmp, conv.schema, compression=compressao)
            escritor.write_table(pa.Table.from_batches([conv]))
            feitas += lote.num_rows
            print(f"  convertidas {feitas:,}/{total:,} linhas", flush=True)
    finally:
        if escritor is not None:
            escritor.close()
    tmp.replace(destino)

    meta = pq.ParquetFile(destino).metadata
    print(f"\nParquet tipado: {destino} | {meta.num_rows:,} linhas | "
          f"{meta.num_row_groups} row groups | {compressao} | "
          f"{destino.stat().st_size / 1024 ** 2:.1f} MB | {time.perf_counter() - t0:.1f}s")
    print("Tipos novos:", {f.name: str(f.type) for f in pq.read_schema(destino)
                           if f.name in list(INTEIROS) + DECIMAIS + BOOLEANOS})

    # Tabela auxiliar do join: média do odômetro e contagem por marca e modelo.
    tab = pq.read_table(destino, columns=["Make Code", "Model Name", "Odometer Reading", "VIN"])
    validas = tab.filter(pc.and_(pc.is_valid(tab["Make Code"]), pc.is_valid(tab["Model Name"])))
    lookup = validas.group_by(["Make Code", "Model Name"]).aggregate(
        [("Odometer Reading", "mean"), ("VIN", "count")])
    nomes = {"Odometer Reading_mean": "odometro_medio_modelo", "VIN_count": "qtd_modelo"}
    lookup = lookup.rename_columns([nomes.get(c, c) for c in lookup.column_names])
    pq.write_table(lookup, out / ARQUIVO_LOOKUP)
    print(f"Tabela auxiliar: {lookup.num_rows:,} combinações marca/modelo -> {out / ARQUIVO_LOOKUP}")


def main():
    """Prepara um arquivo (modo 2) ou todos os tamanhos (modo 1)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None,
                    help="MODO 2: um único Parquet original (colunas em texto)")
    ap.add_argument("--tamanhos", nargs="+", default=["pequeno", "medio", "grande"],
                    help="MODO 1: rótulos dos tamanhos (padrão: pequeno medio grande)")
    ap.add_argument("--pasta-dados", default="dados/originais", help="MODO 1: pasta dos Parquets originais")
    ap.add_argument("--prefixo", default="veiculos", help="MODO 1: arquivos <prefixo>_<tamanho>.parquet")
    ap.add_argument("--saida", default="dados/preparados",
                    help="pasta de saída (no MODO 1, é a pasta base: cria <saida>/<tamanho>/)")
    ap.add_argument("--refazer", action="store_true", help="MODO 1: refaz tamanhos já preparados")
    ap.add_argument("--linhas-por-grupo", type=int, default=1_048_576,
                    help="linhas por row group do Parquet tipado (padrão do pyarrow)")
    ap.add_argument("--compressao", default="snappy")
    a = ap.parse_args()

    # Modo 2: um único arquivo.
    if a.parquet:
        arq = Path(a.parquet)
        if not arq.exists():
            existentes = sorted(p.name for p in arq.parent.glob("*.parquet")) if arq.parent.exists() else []
            sys.exit(f"Arquivo não encontrado: {arq}\n"
                     f"Parquets na pasta '{arq.parent}': {existentes if existentes else 'nenhum'}\n"
                     "Dica: para preparar pequeno, medio e grande de uma vez, rode apenas: python preparar_dados.py")
        preparar(a.parquet, a.saida, a.linhas_por_grupo, a.compressao)
        return

    # Modo 1: vários tamanhos.
    pasta, base = Path(a.pasta_dados), Path(a.saida)
    origens = {t: pasta / f"{a.prefixo}_{t}.parquet" for t in a.tamanhos}
    faltando = [str(p) for p in origens.values() if not p.exists()]
    if faltando:
        sys.exit("Arquivos não encontrados:\n  " + "\n  ".join(faltando))

    falhas, t_total = [], time.perf_counter()
    for i, (t, origem) in enumerate(origens.items(), 1):
        print("\n" + "=" * 70 + f"\nTamanho {i}/{len(origens)}: {t}  ({origem})\n" + "=" * 70)
        destino = base / t
        if (not a.refazer and (destino / ARQUIVO_TIPADO).exists()
                and (destino / ARQUIVO_LOOKUP).exists()):
            print(f"Já preparado em {destino}; pulando (use --refazer para refazer).")
            continue
        try:
            preparar(origem, destino, a.linhas_por_grupo, a.compressao)
        # SystemExit também, para um tamanho com colunas faltando não parar os outros.
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print(f"ERRO em {t}: {e}")
            falhas.append(t)
    print(f"\nTempo total: {(time.perf_counter() - t_total) / 60:.1f} min")
    if falhas:
        sys.exit(f"Tamanhos com erro: {', '.join(falhas)}")


if __name__ == "__main__":
    main()
