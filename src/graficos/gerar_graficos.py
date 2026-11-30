"""Gera os gráficos do TCC (Figuras 2 a 7) a partir dos CSVs de resultados.

Uso, a partir da raiz do repositório::

    python src/graficos/gerar_graficos.py

Lê os CSVs de resultados/benchmark/ e resultados/memoria/, separados em
pastas por tamanho (pequeno, medio, grande; os nomes antigos 200mb,
500mb e 1gb também valem), e salva os PNGs em resultados/graficos/.
Gráficos sem dados são pulados. Para usar outras pastas::

    python src/graficos/gerar_graficos.py --resultados X --memoria Y --saida Z
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, ScalarFormatter

# Tamanhos dos conjuntos: nome da pasta, rótulo e grafias aceitas.
TAM = ["pequeno", "medio", "grande"]
DISP = {"pequeno": "Pequeno", "medio": "Médio", "grande": "Grande"}
ALIAS = {"pequeno": ("pequeno", "200mb"), "medio": ("medio", "médio", "500mb"), "grande": ("grande", "1gb")}

# Bibliotecas comparadas.
BIB = ["pandas", "polars", "polars_lazy"]
NOME = {"pandas": "pandas", "polars": "Polars (eager)", "polars_lazy": "Polars (lazy)"}
COR = {"pandas": "#1F77B4", "polars": "#FF7F0E", "polars_lazy": "#2CA02C"}
HACH = {"pandas": "", "polars": "", "polars_lazy": ""}

# Operações do benchmark e seus rótulos.
OPS = {"leitura_csv": "Leitura CSV", "leitura_parquet": "Leitura Parquet",
       "conversao_data": "Conversão de data", "filtro": "Filtro",
       "filtro_texto": "Filtro por texto", "groupby_baixa_cardinalidade": "Groupby (baixa card.)",
       "groupby_alta_cardinalidade": "Groupby (alta card.)", "join": "Junção",
       "ordenacao": "Ordenação", "nova_coluna": "Criação de colunas",
       "escrita_parquet": "Escrita Parquet", "pipeline_completo": "Pipeline completo"}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


# Utilidades

def nome_em(candidatos, t):
    """Devolve o nome entre os candidatos que corresponde ao tamanho t."""
    for c in candidatos:
        if str(c).lower() in ALIAS[t]:
            return c
    return None


def pasta_do(raiz, t):
    """Devolve a subpasta de raiz do tamanho t."""
    nomes = [d.name for d in raiz.iterdir() if d.is_dir()] if raiz.exists() else []
    return raiz / (nome_em(nomes, t) or t)


def virgula(v, _=None):
    """Formata um número com vírgula decimal."""
    return f"{v:g}".replace(".", ",")


def num(v, casas=1):
    """Formata um número com casas decimais fixas e vírgula."""
    return f"{v:.{casas}f}".replace(".", ",")


def salvar(fig, saida, nome):
    """Salva a figura em PNG, com vírgula decimal no eixo y."""
    for ax in fig.axes:
        if ax.get_yscale() == "linear" and isinstance(ax.yaxis.get_major_formatter(), ScalarFormatter):
            ax.yaxis.set_major_formatter(FuncFormatter(virgula))
    fig.savefig(saida / f"{nome}.png")
    plt.close(fig)
    print(f"  ok  {nome}")


def barra(ax, x, h, b, w, rotulo=False, fmt="{:.0f}"):
    """Desenha barras com a cor da biblioteca b."""
    ax.bar(x, h, w, color=COR[b], hatch=HACH[b], edgecolor="black" if HACH[b] else "none", linewidth=0.4)
    if rotulo:
        for xi, hi in zip(np.atleast_1d(x), np.atleast_1d(h)):
            ax.text(xi, hi, fmt.format(hi), ha="center", va="bottom", fontsize=7.5)


def tamanho_do_caminho(p, raiz):
    """Descobre o tamanho pelo nome das pastas do caminho."""
    partes = [x.lower() for x in p.relative_to(raiz).parts[:-1]]
    for t in TAM:
        if any(a in x for x in partes for a in ALIAS[t]):
            return t
    return None


def mapear(raiz, nome, metrica):
    """Acha os arquivos com esse nome e devolve {tamanho: caminho}.

    Arquivos sem tamanho no caminho são distribuídos pela ordem da
    métrica (menor métrica, menor conjunto).
    """
    achados = sorted(raiz.rglob(nome)) if raiz.exists() else []
    res, sem = {}, []
    for f in achados:
        t = tamanho_do_caminho(f, raiz)
        if t and t not in res:
            res[t] = f
        elif t:
            print(f"  aviso: mais de um {nome} para {t}, usando {res[t]}")
        else:
            sem.append(f)
    faltam = [t for t in TAM if t not in res]
    if sem and faltam:
        sem.sort(key=lambda f: metrica(pd.read_csv(f)))
        for t, f in zip(faltam, sem):
            print(f"  aviso: {f} sem tamanho no nome, atribuído a {t} pela ordem de memória")
            res[t] = f
    return res


# Gráficos

def grafico_speedup(ctx):
    """Figura 2: speedup sobre o pandas por operação (conjunto grande)."""
    tm, saida = ctx["tempo_mediana"], ctx["saida"]
    t1 = tm.pivot(index="operacao", columns="biblioteca", values=nome_em(tm.columns, "grande")).loc[list(OPS)]
    sp = pd.DataFrame({"polars": t1.pandas / t1.polars, "polars_lazy": t1.pandas / t1.polars_lazy})
    ordem = sp.polars_lazy.sort_values().index
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    y = np.arange(len(ordem)); h = 0.38
    for i, b in enumerate(["polars", "polars_lazy"]):
        ax.barh(y + (i - 0.5) * h, sp.loc[ordem, b], h, color=COR[b], hatch=HACH[b],
                edgecolor="black", linewidth=0.4, label=NOME[b])
    ax.axvline(1, color="black", lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16, 32], ["0,25", "0,5", "1", "2", "4", "8", "16", "32"])
    ax.set_yticks(y, [OPS[o] for o in ordem])
    ax.set_xlabel("Speedup sobre o pandas (vezes, escala log). Valores abaixo de 1: o pandas foi mais rápido",
                  fontsize=8.5)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    salvar(fig, saida, "speedup_por_operacao_grande")


def grafico_variacao(ctx):
    """Figura 3: variação do tempo entre execuções (conjunto grande)."""
    br, saida = ctx["brutos_grande"], ctx["saida"]
    sel = ["leitura_csv", "groupby_baixa_cardinalidade", "ordenacao", "pipeline_completo"]
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.2))
    rng = np.random.default_rng(1)
    for ax, op in zip(axs.ravel(), sel):
        dados = [br[(br.biblioteca == b) & (br.operacao == op)].tempo_s.values for b in BIB]
        bp = ax.boxplot(dados, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.4))
        for patch, b in zip(bp["boxes"], BIB):
            patch.set_facecolor(COR[b]); patch.set_alpha(0.75)
        for i, d in enumerate(dados, 1):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=9, color="black", alpha=0.55, zorder=3)
        ax.set_xticks([1, 2, 3], ["pandas", "Polars", "lazy"])
        ax.set_title(OPS[op], fontsize=10)
        ax.set_ylabel("Tempo (s)")
    fig.tight_layout()
    salvar(fig, saida, "variacao_entre_execucoes_grande")


def grafico_memoria_por_tamanho(ctx):
    """Figura 4: memória por operação nos três tamanhos."""
    mem, saida = ctx["mem"], ctx["saida"]
    sel = ["groupby_baixa_cardinalidade", "ordenacao", "pipeline_completo", "leitura_csv"]
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.2), sharex=True)
    for ax, op in zip(axs.ravel(), sel):
        for i, b in enumerate(BIB):
            v = [mem[t].pivot(index="operacao", columns="biblioteca",
                              values="priv_delta_mb_median").loc[op, b] / 1024 for t in TAM]
            barra(ax, np.arange(3) + (i - 1) * 0.26, v, b, 0.26)
        ax.set_title(OPS[op], fontsize=10)
        ax.set_xticks(range(3), [DISP[t] for t in TAM])
        ax.set_ylabel("GB")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=COR[b], hatch=HACH[b], ec="black" if HACH[b] else "none", lw=0.4)
                for b in BIB], [NOME[b] for b in BIB], ncol=3, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    salvar(fig, saida, "memoria_por_tamanho")


def grafico_groupby_variantes(ctx):
    """Figura 6: memória das variantes do groupby."""
    gb, saida = ctx["gb"], ctx["saida"]
    var = ["pandas", "polars_eager", "polars_eager_select", "polars_lazy_df", "polars_lazy_scan",
           "polars_lazy_streaming"]
    nvar = {"pandas": "pandas", "polars_eager": "Polars\neager", "polars_eager_select": "eager com\nseleção",
            "polars_lazy_df": "lazy sobre\nDataFrame", "polars_lazy_scan": "lazy com\nscan",
            "polars_lazy_streaming": "lazy com\nstreaming"}
    cinzas = {"pequeno": "#BDBDBD", "medio": "#7F7F7F", "grande": "#2B2B2B"}
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    x = np.arange(len(var)); w = 0.26
    for i, t in enumerate(TAM):
        d = gb[t].set_index("variante")
        # mínimo de 1 MB, porque o eixo é log
        ax.bar(x + (i - 1) * w, [max(d.loc[k, "priv_delta_mb"], 1) for k in var], w, color=cinzas[t], label=DISP[t])
    ax.set_yscale("log")
    ax.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1.000", "10.000"])
    ax.tick_params(axis="y", which="minor", left=False)
    ax.set_xticks(x, [nvar[k] for k in var], fontsize=8)
    ax.set_ylabel("Custo de memória (MB, escala log)")
    ax.legend(title="Conjunto", frameon=False, ncol=3, loc="upper right", fontsize=8, title_fontsize=8)
    ax.set_ylim(1, 40000)
    salvar(fig, saida, "groupby_variantes")


def grafico_rss_vs_privada(ctx):
    """Figura 5: RSS contra memória privada na leitura (conjunto grande)."""
    mem, saida = ctx["mem"]["grande"], ctx["saida"]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True)
    for ax, op in zip(axs, ["leitura_csv", "leitura_parquet"]):
        pv = lambda col: mem.pivot(index="operacao", columns="biblioteca", values=col).loc[op, ["pandas", "polars"]] / 1024
        rss, prv = pv("rss_pico_mb_median"), pv("priv_pico_mb_median")
        x = np.arange(2); w = 0.36
        ax.bar(x - w / 2, rss.values, w, color="#9AA5B1", edgecolor="black", lw=0.4, label="RSS (pico)")
        ax.bar(x + w / 2, prv.values, w, color="#1F3A5F", label="Memória privada (pico)")
        for xs, vs in ((x - w / 2, rss.values), (x + w / 2, prv.values)):
            for xi, v in zip(xs, vs):
                ax.text(xi, v, num(v), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, ["pandas", "Polars"])
        ax.set_title(OPS[op])
    axs[0].set_ylabel("GB (conjunto grande)")
    axs[0].legend(frameon=False, loc="upper right", fontsize=8)
    axs[0].set_ylim(0, 21.5)
    fig.tight_layout()
    salvar(fig, saida, "rss_vs_memoria_privada")


def grafico_pressao_ordenacao(ctx):
    """Figura 7: pico de memória na ordenação comparado com a RAM."""
    mem, saida, ram = ctx["mem"]["grande"], ctx["saida"], ctx["ram_gb"]
    pico = mem.pivot(index="operacao", columns="biblioteca", values="priv_pico_mb_median").loc["ordenacao", BIB] / 1024
    tmp = mem.pivot(index="operacao", columns="biblioteca", values="tempo_s_median").loc["ordenacao", BIB]
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    for i, b in enumerate(BIB):
        barra(ax, i, pico[b], b, 0.55)
        ax.text(i, pico[b] / 2, f"{num(pico[b])} GB\n{num(tmp[b])} s", ha="center", va="center",
                fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    ax.axhline(ram, color="#B22222", ls="--", lw=1.3)
    ax.text(-0.38, ram + 0.4, f"RAM do computador ({num(ram)} GB)", ha="left", color="#B22222", fontsize=9)
    ax.set_xticks(range(3), [NOME[b] for b in BIB])
    ax.set_ylabel("Pico de memória privada (GB)")
    ax.set_ylim(0, max(25.5, pico.max() * 1.15))
    salvar(fig, saida, "pressao_ordenacao_grande")


# Principal

def main():
    """Lê os CSVs e gera os gráficos que tiverem dados."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resultados", default="resultados/benchmark")
    ap.add_argument("--memoria", default="resultados/memoria")
    ap.add_argument("--saida", default="resultados/graficos")
    a = ap.parse_args()
    res, memd, saida = Path(a.resultados), Path(a.memoria), Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    ctx = {"saida": saida}

    # Tempos
    f_tempo = res / "escalabilidade_tempo_mediana.csv"
    if f_tempo.exists() and all((pasta_do(res, t) / "ambiente.csv").exists() for t in TAM):
        ctx["tempo_mediana"] = pd.read_csv(f_tempo)
        ctx["ram_gb"] = float(pd.read_csv(pasta_do(res, "grande") / "ambiente.csv").set_index("parametro").valor["ram_total_gb"])
    else:
        print(f"aviso: faltam arquivos em {res}/ (escalabilidade_tempo_mediana.csv e ambiente.csv dos 3 tamanhos)")
    f_br = pasta_do(res, "grande") / "resultados_brutos.csv"
    if f_br.exists():
        ctx["brutos_grande"] = pd.read_csv(f_br)

    # Memória
    achados = mapear(memd, "memoria_por_operacao_resumo.csv", lambda d: d["priv_delta_mb_median"].sum())
    if all(t in achados for t in TAM):
        ctx["mem"] = {t: pd.read_csv(achados[t]) for t in TAM}
    else:
        print(f"aviso: memoria_por_operacao_resumo.csv não encontrado para {[t for t in TAM if t not in achados]} "
              f"em {memd}/")
    gbs = mapear(memd, "teste_groupby_resumo.csv",
                 lambda d: float(d.set_index("variante").loc["polars_eager", "priv_delta_mb"]))
    if all(t in gbs for t in TAM):
        ctx["gb"] = {t: pd.read_csv(gbs[t]) for t in TAM}
    else:
        print(f"aviso: teste_groupby_resumo.csv não encontrado para {[t for t in TAM if t not in gbs]} em {memd}/")
    if "ram_gb" not in ctx:
        ctx["ram_gb"] = 19.83  # RAM da máquina usada no TCC

    # (descrição, função, dados necessários)
    plano = [("Figura 2 (speedup por operação)", grafico_speedup, ["tempo_mediana"]),
             ("Figura 3 (variação entre execuções)", grafico_variacao, ["brutos_grande"]),
             ("Figura 4 (memória por tamanho)", grafico_memoria_por_tamanho, ["mem"]),
             ("Figura 5 (RSS contra memória privada)", grafico_rss_vs_privada, ["mem"]),
             ("Figura 6 (variantes do agrupamento)", grafico_groupby_variantes, ["gb"]),
             ("Figura 7 (pressão na ordenação)", grafico_pressao_ordenacao, ["mem"])]
    print(f"Gerando gráficos em {saida.resolve()}")
    feitos = 0
    for nome, fn, precisa in plano:
        if not all(k in ctx for k in precisa):
            print(f"  pulado  {nome}: faltam dados")
            continue
        try:
            fn(ctx)
            feitos += 1
        except Exception as e:  # um erro não interrompe os outros gráficos
            print(f"  erro    {nome}: {type(e).__name__}: {e}")
    print(f"\n{feitos} de {len(plano)} grupos de gráficos gerados em {saida.resolve()}")
    if feitos == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
