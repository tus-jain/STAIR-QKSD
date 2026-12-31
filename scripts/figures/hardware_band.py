import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import BLUE, GREY, INK, STYLE, apply_style, save
from scripts.figures.hardware import E0, RC, RS, boot_energies

H = 2.75
TOP = 26
SHADE = "#fdf0e8"
OTHERS = (("auto_tot3", "AutoThr.", STYLE["auto_tot3"][1], STYLE["auto_tot3"][1]),
          ("trace", "Trace", "#c08a00", "#8a6000"),
          ("overlap_bound", "Cutoffs", STYLE["overlap_bound"][1], "#b8441a"))


def arrow(color):
    return dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0)


def main(Eb):
    fig = plt.figure(figsize=(3.4, H))
    ax = fig.add_axes([0.2, 0.41 / H, 0.77, (H - 0.47) / H])
    ranks = np.arange(1, 8)
    data = [(Eb[:, r - 1] - E0)[np.isfinite(Eb[:, r - 1])] for r in ranks]
    ax.fill_between([5.5, 7.6], -60, TOP, color=SHADE, zorder=0, lw=0)
    bp = ax.boxplot(data, positions=ranks, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.1), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for k, b in enumerate(bp["boxes"]):
        b.set_facecolor("#cfe0f5" if k < 5 else "#f6c7ae")
        b.set_edgecolor(INK)
        b.set_linewidth(0.7)
    ax.plot([0.4, 7.6], [0, 0], color=GREY, lw=0.8, ls="--", zorder=1)
    ax.text(0.5, -1.6, r"$E_0$", fontsize=7.6, color="#666666", va="top")
    ax.text(3.0, -56.5, "stable", ha="center", va="center", fontsize=7.8, color="#1b4f91", fontweight="bold")
    ax.plot([0.7, 0.7, 5.3, 5.3], [-51.5, -53, -53, -51.5], color="#1b4f91", lw=0.8, solid_joinstyle="miter")
    ax.text(6.55, -56.5, "unstable", ha="center", fontsize=7.8, color="#b5461b", fontweight="bold", va="center",
            bbox=dict(fc=SHADE, ec="none", pad=0.6))
    low = [np.percentile(d, 5) for d in data]
    high = [np.percentile(d, 95) for d in data]
    counts = np.bincount(RS, minlength=8)
    for r in np.nonzero(counts)[0]:
        ax.annotate("", xy=(r, low[r - 1] - 1.5), xytext=(r, -13.5), arrowprops=arrow(BLUE))
        ax.text(r, -14.5, f"STAIR\n{100 * counts[r] / len(RS):.0f}%", ha="center", va="top", fontsize=6.7, color=BLUE,
                linespacing=1.0)
    for key, name, color, text_color in OTHERS:
        r = RC[key]
        ax.annotate("", xy=(r, high[r - 1] + 1.5), xytext=(r, 15.5), arrowprops=arrow(color))
        ax.text(r, 16.5, name, ha="center", va="bottom", fontsize=6.7, color=text_color)
    ax.set_xlim(0.4, 7.6)
    ax.set_ylim(-60, TOP)
    ax.spines["left"].set_bounds(-60, 10)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([-60, -40, -20, 0])
    ax.grid(False)
    ax.set_xticks(ranks)
    ax.set_ylabel(r"energy error $\widetilde E_r-E_0$", y=0.4)
    ax.set_xlabel("rank (overlap eigenvectors kept)", labelpad=2)
    save(fig, "figH1_ranks_merged")


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    apply_style()
    main(boot_energies())
