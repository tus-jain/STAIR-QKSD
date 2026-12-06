import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stair_qksd.store import DATA, FIGURES

INK = "#222222"
GREY = "#9a9a9a"
RED = "#c0392b"
STYLE = {
    "best": ("Best achievable rank", "#8a8a8a", (0, (1, 1.5)), 1.0),
    "STAIR": ("STAIR", "#2a78d6", "-", 1.8),
    "overlap_bound": ("Overlap bound", "#eb6834", "--", 1.2),
    "joint_exact": (r"Joint bound (exact $\Vert\hat H\Vert$)", "#1baf7a", "-.", 1.2),
    "joint_lambda": (r"Joint bound ($\lambda$)", "#7b4fa3", (0, (5, 1.5, 1, 1.5)), 1.2),
    "trace": ("Trace criterion", "#eda100", ":", 1.4),
    "auto_tot3": ("AutoThresholding", "#8c564b", (0, (3, 1.2)), 1.3),
}
BLUE = STYLE["STAIR"][1]
NAME = {"STAIR": "STAIR", "auto_tot3": "AutoThresholding",
        "joint_exact": r"Joint-bound cutoff (exact $\Vert\hat H\Vert$)",
        "joint_lambda": r"Joint-bound cutoff ($\lambda$)", "overlap_bound": "Overlap-bound cutoff",
        "trace": "Trace criterion", "best": "Best achievable rank (reference)"}
PLAIN = {m: n.replace(r"$\Vert\hat H\Vert$", "||H||").replace(r"$\lambda$", "lambda") for m, n in NAME.items()}
ORDER = ["STAIR", "auto_tot3", "joint_exact", "joint_lambda", "overlap_bound", "trace"]
COL = {m: STYLE[m][1] for m in ORDER}
T = np.logspace(-2, 4, 500)
TI = np.logspace(-3, 2, 500)
FLOOR = 0.01


def apply_style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 7.6, "axes.linewidth": 0.7,
        "lines.linewidth": 1.3, "legend.frameon": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.5, "grid.linestyle": ":", "axes.axisbelow": True, "axes.edgecolor": INK,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def kept(frame):
    return frame[frame.x_best.abs() <= 1]


def benchmark(family="molecules"):
    d = pd.read_csv(DATA / "benchmark" / f"{family}.csv.gz", low_memory=False)
    if family == "molecules":
        cat = pd.read_csv(DATA / "molecules" / "catalog.csv")
        d = d.merge(cat[["key", "template", "stretch", "basis", "qubits"]], on="key", how="left")
    return kept(d)


def absx(d, m):
    v = d[f"x_{m}"].abs().to_numpy(float)
    return np.where(np.isfinite(v), v, np.inf)


def infid(d, m):
    F = d[f"F_{m}"].to_numpy(float)
    return 100.0 * np.clip(np.where(np.isfinite(F), 1.0 - F, 1.0), 0.0, 1.0)


def survival(x, grid):
    x = np.sort(x)
    return 1.0 - np.searchsorted(x, grid, side="right") / len(x)


def guides(ax):
    for t in (1, 10):
        ax.axvline(t, color=GREY, lw=0.6, ls=":", zorder=0)


def tail_axes(ax, grid, n, xlabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0.5 / n, 1.3)
    ax.set_xlabel(xlabel)


def tails(ax, g, rules, style, infidelity, n):
    grid = TI if infidelity else T
    for m in rules:
        l, c, ls, lw = style[m]
        v = infid(g, m) if infidelity else absx(g, m)
        y = survival(v, grid)
        ax.step(grid, np.where(y > 0, y, np.nan), where="post", color=c, ls=ls, lw=lw, label=l)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(0.5 / n, 1.3)
    if not infidelity:
        guides(ax)


def paired_panel(ax, diff, grid, n, xlabel, other):
    for v, col, ls, lab in ((diff, BLUE, "-", r"STAIR better by more than $t$"),
                            (-diff, RED, "--", f"{other} better by more than $t$")):
        y = survival(v, grid)
        ax.step(grid, np.where(y > 0, y, np.nan), where="post", color=col, ls=ls, lw=1.4, label=lab)
    tail_axes(ax, grid, n, xlabel)
    ax.xaxis.set_major_locator(mpl.ticker.LogLocator(numticks=4))
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())


def better(ax, txt, x=1.0, y=-0.02, ha="right"):
    ax.text(x, y, txt, transform=ax.transAxes, ha=ha, va="top", fontsize=7.6, color="#555555", style="italic")


def fmt(v):
    return "0%" if v == 0 else f"{v:.2f}%" if v < 0.995 else (f"{v:.1f}%" if v < 99.95 else "100%")


def strata_frame(d):
    d = d.copy()
    d["p0 bin"] = pd.cut(d.p0, [0, 0.2, 0.5, 0.8, 1.0001], labels=[r"$<0.2$", "0.2-0.5", "0.5-0.8", r"$>0.8$"])
    d["n_c bin"] = pd.cut(np.log10(d.n_c), [2.99, 4, 5, 6.01],
                          labels=[r"$10^3$-$10^4$", r"$10^4$-$10^5$", r"$10^5$-$10^6$"])
    d["M bin"] = pd.cut(d.M, [0, 12, 24, 48, 64], labels=["8-12", "16-24", "32-48", "64"])
    d["q bin"] = pd.cut(d.qubits, [9, 12, 16, 20], labels=["10-12", "14-16", "18-20"])
    d["s bin"] = pd.cut(d.stretch, [0.8, 1.3, 1.8, 2.7], labels=["0.85-1.3", "1.3-1.8", "1.8-2.6"])
    d["basis2"] = d.basis.str.upper()
    return d, ["p0 bin", "n_c bin", "M bin", "q bin", "s bin", "basis2"]
