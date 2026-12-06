import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figures.common import INK, apply_style, save, tails
from stair_qksd.store import DATA

STYLE = {"best": ("Best achievable rank", "#8a8a8a", (0, (1, 1.5)), 1.0),
         "STAIR": ("STAIR", "#2a78d6", "-", 1.8),
         "first_gap": ("First-gap rule", "#e87ba4", "--", 1.3),
         "deepest_mark": ("Deepest-mark rule", "#008300", "-.", 1.3)}
RANK_STYLE = {"STAIR": ("STAIR", "#2a78d6", "-", 1.7), "first_gap": ("First-gap rule", "#e87ba4", "--", 1.2),
              "deepest_mark": ("Deepest-mark rule", "#008300", "-.", 1.2)}


def subscripts(formula):
    return re.sub(r"(\d+)", r"$_{\1}$", formula)


def symlog_label(v, _):
    if v == 0:
        return "$0$"
    s, a = ("-" if v < 0 else ""), abs(v)
    if a in (1, 10):
        return f"${s}{int(a)}$"
    return f"${s}10^{{{int(round(np.log10(a)))}}}$"


def walk_panel(ax, a, title, rmax, refuse_text=(0, 12), jump_text=(0, 14), refuse_rad=0.0, jump_rad=-0.5):
    r = np.arange(1, rmax + 1)
    xr = np.array(a["x"][:rmax])
    ax.set_yscale("symlog", linthresh=1, linscale=0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(symlog_label))
    ax.axhspan(-1, 1, color="#e8f1fb", zorder=0)
    ax.axhline(0, color="#9a9a9a", lw=0.5, zorder=0)
    ax.plot(r, xr, color=INK, lw=1.0, marker="o", ms=3.2, label=r"$x=(\widetilde E_r-E_0)/e_{\rm target}$")
    visited = [1] + [m[1] for m in a["moves"]]
    vis = [q for q in visited if q <= rmax]
    ax.plot(vis, xr[np.array(vis) - 1], ls="none", marker="o", ms=4.6, color=STYLE["STAIR"][1], zorder=5,
            label="ranks visited by STAIR")
    mk = [q for q in a["marked"] if q <= rmax]
    ax.plot(mk, np.full(len(mk), 0.045), ls="none", marker="^", ms=4.2, color=INK,
            transform=ax.get_xaxis_transform(), label="marked rank")
    red, blue = "#c0392b", STYLE["STAIR"][1]
    for q in a["refused"]:
        src = max(v for v in visited if v < q)
        ax.annotate("", xy=(q, xr[q - 1]), xytext=(src, xr[src - 1]),
                    arrowprops=dict(arrowstyle="->", color=red, lw=1.1, ls="--", shrinkA=3, shrinkB=5,
                                    connectionstyle=f"arc3,rad={refuse_rad}"), zorder=6)
        ax.plot([q], [xr[q - 1]], ls="none", marker="x", ms=7, mew=1.6, color=red, zorder=7)
        ax.annotate("refused", xy=(q, xr[q - 1]), xytext=refuse_text, textcoords="offset points",
                    ha="center", va="center", fontsize=7.4, color=red)
    for m in a["moves"]:
        if m[2] == "jump":
            ax.annotate("", xy=(m[1], xr[m[1] - 1]), xytext=(m[0], xr[m[0] - 1]),
                        arrowprops=dict(arrowstyle="->", color=blue, lw=1.2, shrinkA=3, shrinkB=4,
                                        connectionstyle=f"arc3,rad={jump_rad}"), zorder=6)
            ya, yb = xr[m[0] - 1], xr[m[1] - 1]
            ymid = np.sign(ya) * np.sqrt(abs(ya * yb)) if ya * yb > 0 else 0.0
            ax.annotate("jump", xy=(0.5 * (m[0] + m[1]), ymid), xytext=jump_text, textcoords="offset points",
                        ha="center", va="center", fontsize=7.4, color=blue)
    tags = {}
    for key in ("STAIR", "first_gap", "deepest_mark"):
        tags.setdefault(a[f"rank_{key}"], []).append(key)
    for k, keys in tags.items():
        for j, key in enumerate(keys):
            lab, c, ls, lw = RANK_STYLE[key]
            ax.axvline(k + 0.12 * (j - (len(keys) - 1) / 2), color=c, ls=ls, lw=lw, zorder=1)
    ax.set_xlim(0.5, rmax + 0.5)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("rank $r$")
    ax.set_title(title, loc="left", fontsize=8.6)


def main():
    d = pd.read_csv(DATA / "walks" / "nh3.csv.gz")
    d = d[d.x_best.abs() <= 1]
    mol = pd.read_csv(DATA / "molecules" / "catalog.csv").set_index("key")
    spin = pd.read_csv(DATA / "spin_models" / "catalog.csv").set_index("key")
    W = json.loads((DATA / "walks" / "examples.json").read_text())
    nh3 = mol.loc[11279]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.3))
    rules = ["best", "STAIR", "first_gap", "deepest_mark"]
    tails(axs[0, 0], d, rules, STYLE, False, len(d))
    tails(axs[0, 1], d, rules, STYLE, True, len(d))
    name = (f"{subscripts(nh3.formula)}, stretch {nh3.stretch:.2f}, {nh3.basis.upper()}, "
            f"$M={int(d.M.iloc[0])}$, $n_c=10^{{{int(round(np.log10(d.n_c.iloc[0])))}}}$")
    axs[0, 0].set_title(f"(a) {name}", loc="left", fontsize=8.0)
    axs[0, 1].set_title("(b) state infidelity", loc="left", fontsize=8.0)
    axs[0, 0].set_xlabel(r"$t$")
    axs[0, 0].set_ylabel(r"$P(|x|>t)$")
    axs[0, 1].set_xlabel(r"$t$ (%)")
    axs[0, 1].set_ylabel(r"$P(I>t)$")
    axs[0, 0].legend(loc="upper right", fontsize=6.4, handlelength=1.6, labelspacing=0.25, borderaxespad=0.3)
    c, dd = W["c"], W["d"]
    mc, sd = mol.loc[c["key"]], spin.loc[dd["key"]]
    walk_panel(axs[1, 0], c, rf"(c) {subscripts(mc.formula)}, stretch {mc.stretch:.2f}, {mc.basis.upper()}, "
               rf"$M={c['M']}$: STAIR stops", 7, refuse_text=(-26, 6), refuse_rad=0.35)
    walk_panel(axs[1, 1], dd, rf"(d) {sd.family.upper()} {sd.geometry}, {sd.n_qubits} qubits, $M={dd['M']}$: STAIR jumps",
               14, refuse_text=(4, -17), jump_text=(0, 17), refuse_rad=0.5, jump_rad=-0.8)
    axs[1, 0].set_ylabel(r"$x$")
    axs[1, 0].set_ylim(-200, 300)
    axs[1, 1].set_ylim(-5, 20000)
    h, l = axs[1, 0].get_legend_handles_labels()
    for key in ("STAIR", "first_gap", "deepest_mark"):
        lb, col, ls, lw = RANK_STYLE[key]
        h.append(plt.Line2D([], [], color=col, ls=ls, lw=lw))
        l.append(f"{lb} rank")
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.2, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(w_pad=1.2, h_pad=1.0, rect=(0, 0.075, 1, 1))
    save(fig, "fig6_walks2026")
    for m in ("STAIR", "first_gap", "deepest_mark"):
        print(f"{STYLE[m][0]}: success {100*np.mean(d[f'x_{m}'].abs() <= 1):.1f}% of {len(d)} kept calculations")


if __name__ == "__main__":
    apply_style()
    main()
