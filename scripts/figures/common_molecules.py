import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figures.common import COL, NAME, PLAIN, ORDER, STYLE, absx, apply_style, better, save, tails
from stair_qksd.store import DATA

MOLTEX = {"H2O": r"H$_2$O", "NH3": r"NH$_3$", "CH4": r"CH$_4$", "N2": r"N$_2$", "CO": "CO", "LiH": "LiH"}
MARKERS = {"STAIR": ("o", 7.5), "auto_tot3": ("s", 5.0), "joint_exact": ("D", 4.6), "joint_lambda": ("v", 5.0),
           "overlap_bound": ("^", 5.0), "trace": ("X", 5.5)}


def load():
    d = pd.read_csv(DATA / "common_molecules" / "calculations.csv.gz")
    systems = json.loads((DATA / "common_molecules" / "systems.json").read_text())
    return d[d.x_best.abs() <= 1], systems


def label(key, s, two=True):
    st = "equilibrium" if s["stretch"] == 1.0 else f"stretched {s['stretch']:g}$\\times$"
    sep = "\n" if two else ", "
    return f"{MOLTEX[s['molecule']]} ({st}){sep}$M={s['M']}$, $n_c=10^{{{int(round(np.log10(s['n_c'])))}}}$"


def bars(d, systems):
    order = list(systems)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, k, title, sub in ((a0, 0, "(a) Reach chemical accuracy", "higher is better"),
                              (a1, 1, r"(b) Error above $10\times$ chemical accuracy", "lower is better")):
        for yi in y:
            ax.axhline(yi, color="#e6e6e6", lw=0.8, zorder=0)
        for m in ORDER[::-1]:
            vals = []
            for key in order:
                x = absx(d[d.key == key], m)
                vals.append(100 * np.mean(x <= 1) if k == 0 else 100 * np.mean(x > 10))
            mk, ms = MARKERS[m]
            ax.plot(vals, y, ls="none", marker=mk, ms=ms, color=COL[m], mec="white" if m != "STAIR" else COL[m],
                    mew=0.5, label=NAME[m] if k == 0 else None, zorder=5 if m == "STAIR" else 3)
        ax.set_xlim(-3, 103)
        ax.set_xlabel("calculations (%)")
        ax.grid(axis="y", visible=False)
        ax.set_title(title + "\n", loc="left", fontsize=8.6)
        better(ax, sub, x=0.0, y=1.075, ha="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a0.set_yticks(y)
    a0.set_yticklabels([label(k, systems[k]) for k in order], fontsize=7.4)
    a0.tick_params(axis="y", length=0)
    a0.set_ylim(-0.6, len(order) - 0.4)
    h, l = a0.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, fontsize=7.2, bbox_to_anchor=(0.55, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
    save(fig, "fig_real2026")


def curves(d, systems):
    order = list(systems)
    st = {m: (NAME[m],) + STYLE[m][1:] for m in ["best"] + ORDER}
    n, ncol = len(order), 3
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 2.35 * nrow + 0.6), sharey=True, squeeze=False)
    for i, key in enumerate(order):
        ax = axs[i // ncol, i % ncol]
        g = d[d.key == key]
        tails(ax, g, ["best"] + ORDER, st, False, len(g))
        ax.set_ylim(5e-4, 1.4)
        ax.set_title(f"({'abcdefghi'[i]}) " + label(key, systems[key], two=False), loc="left", fontsize=7.6)
        if i // ncol == nrow - 1:
            ax.set_xlabel("energy error $t$ (chem. acc.)")
        if i % ncol == 0:
            ax.set_ylabel("fraction with\nerror above $t$")
    for j in range(n, nrow * ncol):
        axs[j // ncol, j % ncol].axis("off")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7.0, handlelength=2.4)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / (2.35 * nrow + 0.6)), h_pad=0.6, w_pad=0.5)
    save(fig, "figR_real_curves2026")


def numbers(d, systems):
    for key, s in systems.items():
        g = d[d.key == key]
        w, v = np.asarray(s["weights"]), np.asarray(s["values"])
        line = f"{key}: p0 {w[np.argmin(v)]:.2f}, {s['qubits']} qubits, M {s['M']}, n_c {s['n_c']}, kept {len(g)}"
        for m in ("STAIR", "auto_tot3", "overlap_bound"):
            x = absx(g, m)
            line += f"; {PLAIN[m]} {100*np.mean(x <= 1):.1f}% / {100*np.mean(x > 10):.1f}%"
        print(line)


if __name__ == "__main__":
    apply_style()
    data, systems = load()
    bars(data, systems)
    curves(data, systems)
    numbers(data, systems)
