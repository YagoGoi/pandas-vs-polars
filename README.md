# pandas-vs-polars

Benchmark de tempo de execução e uso de memória entre pandas e Polars (modos eager e lazy) em 12 operações com dados tabulares, em CSV e Parquet. Desenvolvido como Trabalho de Conclusão de Curso (UNIJUÍ).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/comum/` | monitor de memória, medição e as operações compartilhadas |
| `src/preparacao/` | análise dos arquivos, corte nos três tamanhos e preparação dos dados |
| `src/benchmark/` | benchmark principal (tempo e RSS) |
| `src/memoria/` | memória privada por operação e teste do agrupamento, em processo isolado |
| `src/graficos/` | geração das figuras do artigo |
| `dados/` | dados de entrada (não versionados; ver `dados/README.md`) |
| `resultados/` | CSVs gerados e gráficos |

## Instalação

```
pip install -r requirements.txt
```

## Como reproduzir

Execute sempre a partir da raiz do repositório. Os tamanhos são `pequeno`, `medio` e `grande`.

```
# 1. Preparar os dados dos três tamanhos (dados/originais -> dados/preparados)
python src/preparacao/preparar_dados.py

# 2. Benchmark principal nos três tamanhos (resultados/benchmark/)
python src/benchmark/rodar_escalas.py

# 3. Memória por operação, em processo isolado (um tamanho por vez)
python src/memoria/medir_memoria.py --csv dados/originais/veiculos_grande.csv \
    --dados dados/preparados/grande --saida resultados/memoria/por_operacao/grande

# 4. Teste do agrupamento (um tamanho por vez)
python src/memoria/testar_groupby.py --dados dados/preparados/grande \
    --saida resultados/memoria/groupby/grande

# 5. Gráficos (resultados/graficos/)
python src/graficos/gerar_graficos.py
```

O benchmark do tamanho grande leva horas e usa mais memória que a RAM do computador de teste (19,8 GB). Os CSVs de resultado usados no artigo já estão em `resultados/`, então o passo 5 funciona sem rodar os anteriores.

## Ambiente dos experimentos

Windows 11, Intel i5-10210U (4 núcleos, 8 threads), 19,8 GB de RAM, SSD, Python 3.13.9, pandas 3.1.0, Polars 2.0.0, PyArrow 26.0.0.

## Licença

Código sob licença MIT. Os dados originais pertencem à fonte indicada em `dados/README.md`.
