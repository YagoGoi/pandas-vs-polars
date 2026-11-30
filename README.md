# pandas-vs-polars

Benchmark de tempo de execução e uso de memória entre pandas e Polars (modos eager e lazy) em 12 operações com dados tabulares, em CSV e Parquet. Desenvolvido como Trabalho de Conclusão de Curso (UNIJUÍ).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/comum/` | monitor de memória, medição e operações compartilhadas |
| `src/preparacao/` | corte nos três tamanhos, conversão para CSV, diagnóstico e conversão de tipos |
| `src/benchmark/` | benchmark principal (tempo e RSS) |
| `src/memoria/` | memória privada por operação e teste do agrupamento, em processo isolado |
| `src/graficos/` | geração das figuras do artigo |
| `dados/` | dados de entrada (não versionados; ver `dados/README.md`) |
| `resultados/` | CSVs gerados e gráficos |

### O que cada script faz

| Script | Função |
|---|---|
| `preparacao/cortar_parquet.py` | divide um Parquet em duas partes |
| `preparacao/converter_csv.py` | gera o CSV de cada Parquet, com o mesmo conteúdo |
| `preparacao/analisar_arquivos.py` | diagnóstico de tipos, nulos e exemplos de cada coluna (opcional) |
| `preparacao/preparar_dados.py` | converte as colunas de texto para os tipos certos e gera a tabela do join |
| `benchmark/rodar_escalas.py` | roda o benchmark nos três tamanhos e consolida os resultados |
| `benchmark/rodar_tudo.py` | roda o benchmark de um tamanho só (chamado pelo `rodar_escalas.py`) |
| `benchmark/bench_*.py` | operações de cada biblioteca (chamados pelo `rodar_tudo.py`, não rode direto) |
| `memoria/medir_memoria.py` | memória de cada operação, com um processo novo por medição |
| `memoria/testar_groupby.py` | compara seis formas de fazer o agrupamento para explicar o uso de memória do eager |
| `graficos/gerar_graficos.py` | gera as Figuras 2 a 7 a partir dos CSVs |

## Instalação

Requer Python 3.13 ou mais novo. Na raiz do repositório:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux/macOS
pip install -r requirements.txt
```

## Como reproduzir

Rode todos os comandos a partir da raiz do repositório. Os comandos abaixo são para o PowerShell. Os tamanhos são `pequeno`, `medio` e `grande`.

Os CSVs usados no artigo já estão em `resultados/`. Para gerar só os gráficos, pule direto para o passo 8.

### 1. Baixar os dados

Baixe o Parquet indicado em `dados/README.md` e coloque em `dados/`. O original tem 54.173.448 linhas e não vem acompanhado de CSV; os CSVs são gerados no passo 3.

### 2. Cortar o Parquet nos três tamanhos

Cada tamanho é a metade do anterior: grande (27.086.724 linhas), médio (13.543.362) e pequeno (6.771.681). O script grava a metade com o sufixo `_parte1`, que é retirado logo depois de cada corte.

```
python src/preparacao/cortar_parquet.py --parquet dados/nys_emissions.snappy.parquet --saida dados/originais --nome veiculos_grande
Rename-Item dados/originais/veiculos_grande_parte1.parquet veiculos_grande.parquet

python src/preparacao/cortar_parquet.py --parquet dados/originais/veiculos_grande.parquet --saida dados/originais --nome veiculos_medio
Rename-Item dados/originais/veiculos_medio_parte1.parquet veiculos_medio.parquet

python src/preparacao/cortar_parquet.py --parquet dados/originais/veiculos_medio.parquet --saida dados/originais --nome veiculos_pequeno
Rename-Item dados/originais/veiculos_pequeno_parte1.parquet veiculos_pequeno.parquet
```

### 3. Gerar os CSVs

```
python src/preparacao/converter_csv.py
```

Grava `veiculos_<tamanho>.csv` ao lado de cada Parquet e confere se o número de linhas é o mesmo. No fim, `dados/originais/` deve ter seis arquivos: `veiculos_pequeno`, `veiculos_medio` e `veiculos_grande`, cada um em `.parquet` e `.csv`.

### 4. Diagnóstico dos arquivos (opcional)

Mostra o tipo, os nulos e exemplos de cada coluna. Foi esse diagnóstico que mostrou que todas as colunas do Parquet original estavam como texto.

```
python src/preparacao/analisar_arquivos.py --csv dados/originais/veiculos_medio.csv --parquet dados/originais/veiculos_medio.parquet
```

O resultado vai para `resultados/preparacao/`.

### 5. Preparar os dados

Converte as colunas para os tipos certos e gera a tabela auxiliar do join, nos três tamanhos:

```
python src/preparacao/preparar_dados.py
```

Lê de `dados/originais/` e grava em `dados/preparados/<tamanho>/`. Tamanhos já preparados são pulados; use `--refazer` para refazê-los.

### 6. Benchmark principal

Roda 1 execução de aquecimento e 10 válidas por biblioteca, em cada tamanho, e consolida tudo em `resultados/benchmark/`:

```
python src/benchmark/rodar_escalas.py
```

Opções úteis:

- `--retomar`: pula os tamanhos que já terminaram (útil se a execução parar no meio);
- `--execucoes 10 --warmup 1`: número de execuções válidas e de aquecimento;
- `--tamanhos pequeno`: roda só os tamanhos indicados.

Na máquina de teste, o pequeno levou cerca de 17 minutos, o médio 33 e o grande 85.

### 7. Medições de memória em processo isolado

Memória por operação, 3 repetições por padrão:

```
foreach ($t in "pequeno", "medio", "grande") {
    python src/memoria/medir_memoria.py --csv dados/originais/veiculos_$t.csv --dados dados/preparados/$t --saida resultados/memoria/por_operacao/$t
}
```

Teste das variantes do agrupamento, 5 repetições por padrão:

```
foreach ($t in "pequeno", "medio", "grande") {
    python src/memoria/testar_groupby.py --dados dados/preparados/$t --saida resultados/memoria/groupby/$t
}
```

### 8. Gráficos

```
python src/graficos/gerar_graficos.py
```

Lê os CSVs de `resultados/benchmark/` e `resultados/memoria/` e grava as Figuras 2 a 7 em `resultados/graficos/`. Um gráfico sem os dados necessários é pulado, com um aviso. A Figura 1 (arquitetura) não é gerada por código.

## Observações

- No tamanho grande, algumas operações usam mais memória que a RAM do computador de teste (19,8 GB), e o sistema passa a usar o pagefile. Feche outros programas antes de rodar.
- A ordem das bibliotecas é sorteada a cada rodada, com semente fixa (`--seed 42`), para que o cache de disco não favoreça sempre a mesma.
- No Windows, o pico de RSS do processo inteiro (linha `processo_total`) fica vazio, porque o módulo `resource` não existe nesse sistema. Os picos por operação são medidos normalmente.

## Ambiente dos experimentos

Windows 11, Intel i5-10210U (4 núcleos, 8 threads), 19,8 GB de RAM, SSD, Python 3.13.9, pandas 3.1.0, Polars 2.0.0, PyArrow 26.0.0.

## Licença

Código sob licença MIT. Os dados originais pertencem à fonte indicada em `dados/README.md`.