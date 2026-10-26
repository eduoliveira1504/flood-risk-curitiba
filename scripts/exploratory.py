"""Análise exploratória da seção 4.1.3 do TCC — números e gráficos.

Reproduz as três constatações que orientaram o projeto:

1. NDVI x WorldCover: um limiar de NDVI < 0,2 estima bem menos superfície
   impermeável do que a classe "área construída" (50) do WorldCover. A causa
   são os pixels mistos (rua + árvore + quintal em 10 m), o que justifica a U-Net.
2. Declividade: a cidade é predominantemente plana (mediana ~4°, maioria < 5°),
   então a declividade sozinha discrimina pouco e é normalizada por percentis.
3. Correlação entre os fatores do índice na grade de 200 m (impermeabilidade,
   declividade e distância à drenagem): relacionados, mas nenhum redundante.

Recortes: as estatísticas 1 e 2 usam todo o raster de referência (o retângulo
da imagem Sentinel-2, não só o município); a 3 usa as células da grade publicada
em ``site/data/susceptibility.geojson``.

Uso (na raiz do repositório, depois de rodar o pipeline):

    python scripts/exploratory.py            # imprime os números e salva os PNGs
    python scripts/exploratory.py --sem-figuras

As figuras vão para ``reports/figures/exploratoria_*.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

RAIZ = Path(__file__).resolve().parents[1]
S2 = RAIZ / "data/interim/s2_median.tif"
WORLDCOVER = RAIZ / "data/interim/worldcover.tif"
DECLIVIDADE = RAIZ / "data/interim/slope.tif"
GRADE = RAIZ / "site/data/susceptibility.geojson"
SAIDA = RAIZ / "reports/figures"

LIMIAR_NDVI = 0.2
CLASSE_CONSTRUIDA = 50  # WorldCover: "Built-up"

# Paleta do painel (laranja = impermeável/construído, azul = demais)
LARANJA, ESCURO, AZUL = "#d25c22", "#7a2e0c", "#3b6c99"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


# ----------------------------------------------------------------- cálculos
def ndvi_vs_worldcover() -> dict:
    with rasterio.open(S2) as src:
        nomes = list(src.descriptions)
        red = src.read(nomes.index("B04") + 1).astype("float32")
        nir = src.read(nomes.index("B08") + 1).astype("float32")
    with rasterio.open(WORLDCOVER) as src:
        wc = src.read(1)

    soma = nir + red
    valido = (soma > 0) & (wc > 0)
    ndvi = np.where(valido, (nir - red) / np.where(soma > 0, soma, 1), np.nan)

    n = int(valido.sum())
    construido = valido & (wc == CLASSE_CONSTRUIDA)
    abaixo = valido & (ndvi < LIMIAR_NDVI)
    bins = np.linspace(-0.2, 1.0, 61)
    return {
        "pixels": n,
        "frac_ndvi_abaixo_limiar": abaixo.sum() / n,
        "frac_worldcover_construida": construido.sum() / n,
        # parte da área construída que o limiar NÃO pega (pixels mistos)
        "frac_construida_perdida": (construido & ~abaixo).sum() / construido.sum(),
        "bins": bins,
        "hist_construida": np.histogram(ndvi[construido], bins)[0],
        "hist_demais": np.histogram(ndvi[valido & ~construido], bins)[0],
    }


def declividade() -> dict:
    with rasterio.open(DECLIVIDADE) as src:
        s = src.read(1, masked=True).compressed()
    s = s[np.isfinite(s)]
    bins = np.linspace(0, 30, 61)
    return {
        "pixels": int(s.size),
        "quantis": dict(zip(("p25", "mediana", "p75", "p95"), np.percentile(s, [25, 50, 75, 95]))),
        "frac_abaixo_5": float((s < 5).mean()),
        "maximo": float(s.max()),
        "bins": bins,
        "hist": np.histogram(s, bins)[0],
    }


def correlacoes() -> dict:
    grade = json.loads(GRADE.read_text(encoding="utf-8"))
    props = [f["properties"] for f in grade["features"]]
    chaves = {"impermeabilidade": "i", "declividade": "d", "distancia": "r"}
    dados = {nome: np.array([p[k] for p in props], dtype=float) for nome, k in chaves.items()}
    dados["impermeabilidade"] *= 100
    r = lambda a, b: float(np.corrcoef(dados[a], dados[b])[0, 1])  # noqa: E731
    return {
        "celulas": len(props),
        "dados": dados,
        "imperm_media": float(dados["impermeabilidade"].mean()),
        "r": {
            ("impermeabilidade", "declividade"): r("impermeabilidade", "declividade"),
            ("impermeabilidade", "distancia"): r("impermeabilidade", "distancia"),
            ("declividade", "distancia"): r("declividade", "distancia"),
        },
    }


# ----------------------------------------------------------------- figuras
def _estilo():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt


def figura_ndvi(res: dict, plt) -> Path:
    b = res["bins"]
    c, w = (b[:-1] + b[1:]) / 2, b[1] - b[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.6), gridspec_kw={"width_ratios": [1.9, 1]})
    a1.bar(c, res["hist_demais"] / 1e3, width=w, color=AZUL, alpha=0.75, label="Demais classes do WorldCover")
    a1.bar(c, res["hist_construida"] / 1e3, width=w, color=LARANJA, alpha=0.85, label="Área construída (WorldCover)")
    a1.axvline(LIMIAR_NDVI, color="k", ls="--", lw=1.2)
    a1.text(LIMIAR_NDVI + 0.015, a1.get_ylim()[1] * 0.97, "limiar NDVI = 0,2", fontsize=8.5, va="top")
    a1.set_xlabel("NDVI do mosaico Sentinel-2")
    a1.set_ylabel("Pixels de 10 m (milhares)")
    a1.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    a1.text(0, 1.16, "(a) Distribuição do NDVI", transform=a1.transAxes, fontsize=9.5, fontweight="bold")

    vals = [100 * res["frac_ndvi_abaixo_limiar"], 100 * res["frac_worldcover_construida"]]
    barras = a2.bar(["NDVI < 0,2", "WorldCover\n(construída)"], vals, color=[AZUL, LARANJA], width=0.55)
    for r, v in zip(barras, vals):
        a2.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}%".replace(".", ","), ha="center", fontweight="bold")
    a2.set_ylim(0, max(vals) * 1.18)
    a2.set_ylabel("% da área analisada")
    a2.text(0, 1.16, "(b) Área impermeável estimada", transform=a2.transAxes, fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    destino = SAIDA / "exploratoria_ndvi_worldcover.png"
    plt.savefig(destino, dpi=220)
    plt.close()
    return destino


def figura_declividade(res: dict, plt) -> Path:
    from matplotlib.ticker import FuncFormatter

    b = res["bins"]
    c, w = (b[:-1] + b[1:]) / 2, b[1] - b[0]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(c, res["hist"], width=w, color=[LARANJA if x < 5 else "#b8b8b8" for x in c])
    topo = res["hist"].max() * 1.05
    ax.set_ylim(0, topo)
    rotulos = {"p25": "P25", "mediana": "mediana", "p75": "P75", "p95": "P95"}
    for k, v in res["quantis"].items():
        ax.axvline(v, color="k", ls=":", lw=1)
        ax.text(v + 0.25, topo * 0.985, f"{rotulos[k]} = {v:.2f}°".replace(".", ","), fontsize=8.5, va="top",
                rotation=90, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.axvline(5, color=ESCURO, lw=1.6)
    ax.text(10, topo * 0.66, f"{pct(res['frac_abaixo_5'])} da área\ncom declividade < 5°", fontsize=10,
            color=ESCURO, fontweight="bold", va="center")
    ax.set_xlim(0, 30)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:.0f}"))
    ax.set_xlabel("Declividade (graus) — método de Horn, Copernicus DEM GLO-30")
    ax.set_ylabel("Pixels de 10 m (milhares)")
    plt.tight_layout()
    destino = SAIDA / "exploratoria_declividade.png"
    plt.savefig(destino, dpi=220)
    plt.close()
    return destino


def figura_correlacoes(res: dict, plt) -> Path:
    d = res["dados"]
    rot = {"impermeabilidade": "Impermeabilidade (%)", "declividade": "Declividade média (°)",
           "distancia": "Distância à drenagem (m)"}
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.3))
    for ax, ((x, y), r), letra in zip(axs, res["r"].items(), "abc"):
        # corta o 0,5% extremo só no desenho (o r usa todas as células)
        manter = np.ones_like(d[x], dtype=bool)
        if x == "declividade":
            manter &= d[x] < np.quantile(d[x], 0.995)
        if y == "distancia":
            manter &= d[y] < np.quantile(d[y], 0.995)
        ax.hexbin(d[x][manter], d[y][manter], gridsize=32, cmap="Oranges", mincnt=1, bins="log")
        ax.set_xlabel(rot[x])
        ax.set_ylabel(rot[y])
        ax.text(0.04, 0.95, f"r = {r:+.2f}".replace(".", ","), transform=ax.transAxes, va="top",
                fontweight="bold", fontsize=10, color=ESCURO, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
        ax.set_title(f"({letra})", loc="left", fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    destino = SAIDA / "exploratoria_correlacoes.png"
    plt.savefig(destino, dpi=220)
    plt.close()
    return destino


# ----------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sem-figuras", action="store_true", help="só imprime os números")
    args = parser.parse_args()

    nd, dc, co = ndvi_vs_worldcover(), declividade(), correlacoes()

    print("1) NDVI x WorldCover  (pixels válidos: {:,})".format(nd["pixels"]).replace(",", "."))
    print(f"   NDVI < {LIMIAR_NDVI}:              {pct(nd['frac_ndvi_abaixo_limiar'])}")
    print(f"   WorldCover construída:   {pct(nd['frac_worldcover_construida'])}")
    print(f"   construída com NDVI >= limiar (perdida): {pct(nd['frac_construida_perdida'])}")
    q = dc["quantis"]
    print("2) Declividade  (pixels: {:,})".format(dc["pixels"]).replace(",", "."))
    print(f"   P25 {q['p25']:.2f}°  mediana {q['mediana']:.2f}°  P75 {q['p75']:.2f}°  P95 {q['p95']:.2f}°"
          f"  máx {dc['maximo']:.1f}°")
    print(f"   área < 5°: {pct(dc['frac_abaixo_5'])}")
    print(f"3) Correlações na grade de 200 m  ({co['celulas']:,} células)".replace(",", "."))
    for (a, b), r in co["r"].items():
        print(f"   {a} x {b}: {r:+.2f}")
    print(f"   impermeabilidade média: {co['imperm_media']:.0f}%")

    if not args.sem_figuras:
        plt = _estilo()
        SAIDA.mkdir(parents=True, exist_ok=True)
        for f in (figura_ndvi(nd, plt), figura_declividade(dc, plt), figura_correlacoes(co, plt)):
            print(f"   figura: {f.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
