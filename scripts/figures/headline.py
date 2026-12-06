import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import COL, NAME, PLAIN, ORDER, absx, apply_style, benchmark, better, fmt, save


def main():
    d = benchmark()
    stats = {}
    for m in ORDER:
        x, xs = absx(d, m), d[f"x_{m}"].to_numpy(float)
        stats[m] = (100 * np.mean(x <= 1), 100 * np.mean(x > 100), 100 * np.mean(xs < -1))
    panels = [("(a) Reach chemical accuracy", "higher is better", 0, 100),
              (r"(b) Error above $100\times$ chem. acc.", "lower is better", 1, 75),
              (r"(c) False low energy", "lower is better", 2, 85)]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (title, sub, k, xmax) in zip(axs, panels):
        v = [stats[m][k] for m in ORDER]
        ax.barh(y, v, color=[COL[m] for m in ORDER], height=0.66, alpha=0.9)
        for yi, vi, m in zip(y, v, ORDER):
            ax.text(vi + xmax * 0.02, yi, fmt(vi), va="center", fontsize=7.6,
                    fontweight="bold" if m == "STAIR" else "normal")
        ax.set_xlim(0, xmax)
        ax.set_title(title + "\n", fontsize=8.6, loc="left")
        ax.set_xlabel("calculations (%)")
        ax.grid(axis="y", visible=False)
        better(ax, sub, x=0.0, y=1.075, ha="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([NAME[m] for m in ORDER], fontsize=7.8)
    axs[0].tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig2_headline2026")
    for m in ORDER:
        print(f"{PLAIN[m]}: success {stats[m][0]:.1f}%, |x|>100 {stats[m][1]:.2f}%, x<-1 {stats[m][2]:.2f}%")


if __name__ == "__main__":
    apply_style()
    main()
