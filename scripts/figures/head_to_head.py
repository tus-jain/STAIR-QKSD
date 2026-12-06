import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import BLUE, INK, NAME, PLAIN, ORDER, RED, absx, apply_style, benchmark, fmt, save


def main():
    d = benchmark()
    comp = ORDER[1:]
    xs = absx(d, "STAIR")
    rows = []
    for m in comp:
        with np.errstate(invalid="ignore"):
            diff = absx(d, m) - xs
        rows.append([100 * np.mean(diff > 1), 100 * np.mean(diff < -1), 100 * np.mean(diff > 100),
                     100 * np.mean(diff < -100)])
    rows = np.array(rows)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    y = np.arange(len(comp))[::-1]
    for ax, (iw, il), title, lim in ((axs[0], (0, 1), "(a) Better by more than chemical accuracy", 80),
                                    (axs[1], (2, 3), r"(b) Better by more than $100\times$ chem. acc.", 80)):
        ax.barh(y, rows[:, iw], color=BLUE, height=0.6, label="STAIR better")
        ax.barh(y, -rows[:, il], color=RED, height=0.6, label="other rule better")
        for yi, w, l in zip(y, rows[:, iw], rows[:, il]):
            ax.text(w + 1.5, yi, fmt(w), va="center", fontsize=7.4, color=BLUE)
            ax.text(-l - 1.5, yi, fmt(l), va="center", ha="right", fontsize=7.4, color=RED)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_xlim(-30, lim)
        ax.set_title(title, fontsize=8.4, loc="left")
        ax.set_xlabel("calculations (%)")
        ax.grid(axis="y", visible=False)
        ax.set_xticks([-20, 0, 20, 40, 60, 80])
        ax.set_xticklabels(["20", "0", "20", "40", "60", "80"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(["STAIR vs " + NAME[m] for m in comp], fontsize=7.6)
    axs[0].tick_params(axis="y", length=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.6, bbox_to_anchor=(0.62, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    save(fig, "fig5_headtohead2026")
    for m, r in zip(comp, rows):
        print(f"STAIR vs {PLAIN[m]}: better by >1 {r[0]:.2f}%, worse by >1 {r[1]:.2f}%, "
              f"better by >100 {r[2]:.2f}%, worse by >100 {r[3]:.3f}%")


if __name__ == "__main__":
    apply_style()
    main()
