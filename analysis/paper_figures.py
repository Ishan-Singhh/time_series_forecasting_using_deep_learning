"""Figures of the Urban Science manuscript (600 dpi / vector), from saved aggregates.

    python analysis/paper_figures.py          # needs analysis/horizon_mdpi.py (both boroughs) run first
"""
from pathlib import Path

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_mdpi" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MAN = ROOT / "data/processed/results_full/figdata"
BKN = ROOT / "data/brooklyn/processed/results_full/figdata"
VERM, BLUE, GREEN, BLACK, GREY, PURPLE = "#D55E00", "#0072B2", "#009E73", "#000000", "#777777", "#8E4A86"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Palatino Linotype", "TeX Gyre Pagella", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.5,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / name)


def horizon():
    d = pl.read_csv(MAN / "horizon_mdpi.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    style = {"mta": ("MTA, published", BLACK, "-", 1.8), "mta_cal": ("MTA, calibrated", BLACK, "--", 1.2),
             "hist": ("Historical average", GREEN, ":", 1.8), "lgbm": ("LightGBM", BLUE, "-", 1.5),
             "ours": ("Main model", VERM, "-", 2.0)}
    for k, (lab, c, ls, lw) in style.items():
        a.plot(d["h"], d[k], ls, color=c, lw=lw, label=lab)
        if k != "mta":
            b.plot(d["h"], 100 * (1 - d[k] / d["mta"]), ls, color=c, lw=lw)
    b.axhline(0, color=BLACK, lw=1.8)
    a.set(xlabel="Stops ahead", ylabel="MAE (s)", xticks=[1, 5, 10, 15, 20], ylim=(0, None))
    b.set(xlabel="Stops ahead", ylabel="Reduction in MAE (%)", xticks=[1, 5, 10, 15, 20])
    for ax, t in ((a, "(a)"), (b, "(b)")):
        ax.set_title(t, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.legend(*a.get_legend_handles_labels(), ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    save(fig, "horizon")


def graph_gain():
    m, k = pl.read_csv(MAN / "horizon_mdpi.csv"), pl.read_csv(BKN / "horizon_mdpi.csv")
    t = pl.read_csv(MAN / "tod.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    a.plot(m["h"], m["nograph"] - m["l1"], "o-", color=VERM, lw=1.5, ms=3.5, label="Manhattan")
    a.plot(k["h"], k["nograph"] - k["l1"], "s--", color=BLUE, lw=1.5, ms=3.5, label="Brooklyn")
    a.set(xlabel="Stops ahead", ylabel="Gain from the graph (s)", xticks=[1, 5, 10, 15, 20], ylim=(0, None))
    a.legend(frameon=False, loc="upper left", handlelength=3)
    # 95% block-bootstrap intervals, from analysis/figure_check.py
    log = (ROOT / "analysis/figure_check_manhattan.log").read_text()
    ci = {int(h): (float(lo), float(hi)) for h, lo, hi in re.findall(r"hour +(\d+):.*?\[([-+.\d]+), ([-+.\d]+)\]", log)}
    g = (t["seq_mta"] - t["stgnn_mta"]).to_list()
    err = [[max(v - ci[h][0], 0) for h, v in zip(t["hour"], g)], [max(ci[h][1] - v, 0) for h, v in zip(t["hour"], g)]]
    assert len(ci) == 24
    b.bar(t["hour"], g, yerr=err, color=VERM, width=0.75, error_kw={"lw": 0.9, "ecolor": "#333333"})
    b.axhline(0, color=BLACK, lw=0.8)
    b.set(xlabel="Hour of departure", ylabel="Gain from the graph (s)", xticks=range(0, 24, 3))
    for ax, s in ((a, "(a)"), (b, "(b)")):
        ax.set_title(s, loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "graph_gain")


def robustness():
    d = pl.read_csv(MAN / "robustness.csv")
    fig, a = plt.subplots(figsize=(4.2, 2.7))
    for m, lab, c, f in (("stgnn_mta_q", "Main model", VERM, "o-"), ("gwnet_mta", "Graph WaveNet", BLUE, "s--"),
                         ("stgnn_mta_qsdrop", "Robust variant", PURPLE, "^-.")):
        s = d.filter(pl.col("model") == m).sort("hidden")
        a.plot(s["hidden"], s["MAE"], f, color=c, lw=1.6, ms=4.5, label=lab)
    a.axhline(d.filter(pl.col("model") == "seq_mta")["MAE"][0], color=GREY, ls=":", lw=1.6, label="Without graph")
    a.set(xlabel="Network observations hidden (%)", ylabel="MAE (s)", xticks=[0, 25, 50, 75, 90])
    a.legend(frameon=False, loc="upper left", handlelength=3.2)
    save(fig, "robustness")


if __name__ == "__main__":
    robustness()
    horizon()
    graph_gain()
