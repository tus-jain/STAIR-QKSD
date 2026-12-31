import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import BLUE, GREY, INK, STYLE, apply_style, save
from scripts.figures.hardware import E0, RC, RS, boot_energies

TOP = 10


def main(Eb):
    fig = plt.figure(figsize=(3.4, 3.3))
    ax = fig.add_axes([0.2, 0.125, 0.77, 0.835])
    ranks = np.arange(1, 8)
    data = [(Eb[:, r - 1] - E0)[np.isfinite(Eb[:, r - 1])] for r in ranks]
    ax.fill_between([5.5, 7.6], -60, TOP, color="#fbe7dc", zorder=0, lw=0)
    bp = ax.boxplot(data, positions=ranks, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.1), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for k, b in enumerate(bp["boxes"]):
        b.set_facecolor("#cfe0f5" if k < 5 else "#f6c7ae")
        b.set_edgecolor(INK)
        b.set_linewidth(0.7)
    ax.plot([0.4, 7.6], [0, 0], color=GREY, lw=0.8, ls="--", zorder=1)
    ax.text(0.5, -2.5, r"$E_0$", fontsize=7.6, color="#666666", va="top")
    ax.text(3.0, -50, "stable", ha="center", fontsize=7.8, color="#1b4f91", fontweight="bold")
    ax.text(6.0, -50, "unstable", ha="center", fontsize=7.8, color="#b5461b", fontweight="bold")
    ax.plot([0.4, 7.6], [TOP, TOP], color="#bbbbbb", lw=0.6, clip_on=False)
    counts = np.bincount(RS, minlength=8)
    y_stair, y_rules = 17.5, 28
    for r in sorted(set(RS.tolist())):
        ax.text(r, y_stair, f"{100 * counts[r] / len(RS):.0f}%", ha="center", va="center", fontsize=7.0,
                color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc=BLUE, ec="none"))
    for r, label, color in ((RC["auto_tot3"], "AutoThr.", STYLE["auto_tot3"][1]), (RC["trace"], "Trace", "#c08a00"),
                            (RC["overlap_bound"], "Cutoffs", STYLE["overlap_bound"][1])):
        ax.plot([r], [y_rules], "o", ms=6.0, color=color, clip_on=False)
        ax.text(r, y_rules + 4.2, label, ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.text(0.33, y_stair, "STAIR", ha="right", va="center", fontsize=7.4, color=INK)
    ax.text(0.33, y_rules, "other rules", ha="right", va="center", fontsize=7.4, color=INK)
    ax.text(0.45, 39.5, "rank returned on the measured matrices", fontsize=7.2, color="#444444", va="bottom")
    ax.set_xlim(0.4, 7.6)
    ax.set_ylim(-60, 40)
    ax.spines["left"].set_bounds(-60, TOP)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_yticks([-60, -40, -20, 0])
    ax.yaxis.grid(False)
    ax.xaxis.grid(False)
    for r in ranks:
        ax.plot([r, r], [-60, 36], color="#eeeeee", lw=0.6, zorder=0)
    ax.set_ylabel(r"energy error $\widetilde E_r-E_0$", y=0.35)
    ax.set_xlabel("rank (overlap eigenvectors kept)", labelpad=2)
    save(fig, "figH1_ranks_merged")


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    apply_style()
    main(boot_energies())
