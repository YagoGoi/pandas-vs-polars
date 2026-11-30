# Dados utilizados

Devido ao tamanho dos arquivos, os dados não estão armazenados neste repositório. A fonte original está no Kaggle:

- **Fonte:** [Department of Motor Vehicles Inspections (NYS)](https://www.kaggle.com/datasets/iriwak/department-of-motor-vehicles-inspections-nys)
- **Licença:** o conjunto não declara licença; a licença deste repositório (MIT) cobre apenas o código.

## Organização esperada

```
dados/
├── originais/      veiculos_pequeno.csv / .parquet
│                   veiculos_medio.csv   / .parquet
│                   veiculos_grande.csv  / .parquet
└── preparados/     pequeno/ medio/ grande/   (criados por src/preparacao/preparar_dados.py)
```

Os três tamanhos têm 6.771.681 (pequeno), 13.543.362 (médio) e 27.086.724 (grande) linhas e foram obtidos a partir do arquivo original com `src/preparacao/cortar_parquet.py`.
