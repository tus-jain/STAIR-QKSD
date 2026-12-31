import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figures.common import BLUE, INK, apply_style, better, save
from stair_qksd.store import DATA

METHODS = [("qlanczos", "QLanczos"), ("qse", "QSE"), ("noqe", "NOQE")]
RULES = [("published", "Published rule of each method", "#5f707b"), ("STAIR", "STAIR", BLUE)]
PANELS = [(0, "(a) Reach chemical accuracy", "higher is better"),
          (1, r"(b) Error above $100\times$ chem. acc.", "lower is better"),
          (2, "(c) False low energy", "lower is better")]


def rates(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return 100 * np.mean(ok & (np.abs(x) <= 1)), 100 * np.mean(ok & (np.abs(x) > 100)), 100 * np.mean(ok & (x < -1))


def main():
    kept = {m: (lambda d: d[d.x_best.abs() <= 1])(pd.read_csv(DATA / "subspace_methods" / f"{m}.csv.gz"))
            for m, _ in METHODS}
    stats = {(m, r): rates(kept[m][f"x_{r}"]) for m, _ in METHODS for r, _, _ in RULES}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45), sharex=True)
    x = np.arange(len(METHODS))
    w = 0.36
    for ax, (k, title, sub) in zip(axs, PANELS):
        for j, (r, label, color) in enumerate(RULES):
            v = np.array([stats[(m, r)][k] for m, _ in METHODS])
            ax.bar(x + (j - 0.5) * w, v, w * 0.92, color=color, alpha=0.9, label=label, edgecolor="none", zorder=3)
            for xi, vi in zip(x + (j - 0.5) * w, v):
                ax.text(xi, vi + 1.5, f"{vi:.0f}" if vi >= 1 or vi == 0 else (f"{vi:.1f}" if vi >= 0.05 else "0"),
                        ha="center", va="bottom", fontsize=6.2, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in METHODS], fontsize=7.0)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title + "\n", fontsize=8.6, loc="left")
        better(ax, sub, x=0.0, y=1.075, ha="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 105)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("calculations (%)")
    h, labels = axs[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="lower center", ncol=2, fontsize=7.6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
    save(fig, "figN6_family")
    for m, lab in METHODS:
        p, s = stats[(m, "published")], stats[(m, "STAIR")]
        print(f"{lab}: {len(kept[m])} kept; success {s[0]:.1f}% against {p[0]:.1f}%, "
              f"above 100x {s[1]:.2f}% against {p[1]:.1f}%, false low {s[2]:.2f}% against {p[2]:.1f}%")


if __name__ == "__main__":
    apply_style()
    main()
