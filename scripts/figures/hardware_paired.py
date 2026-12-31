import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import BLUE, INK, RED, apply_style, fmt, save
from scripts.figures.hardware import HWG, boot_energies, errors, paired_rows

H = 2.75
LABELS = ["vs AutoThresholding", "vs trace criterion", "vs cutoffs"]


def panel(ax, rows, y, iw, il, title):
    ax.barh(y, rows[:, iw], color=BLUE, height=0.6, label="STAIR better")
    ax.barh(y, -rows[:, il], color=RED, height=0.6, label="other rule better")
    pad = 0.02 * 153
    for yi, w, l in zip(y, rows[:, iw], rows[:, il]):
        ax.text(w + pad, yi, fmt(w), va="center", fontsize=7.0, color=BLUE)
        ax.text(-l - pad, yi, fmt(l), va="center", ha="right", fontsize=7.0, color=RED)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlim(-48, 105)
    ax.set_xticks([-40, 0, 40, 80])
    ax.set_xticklabels(["40", "0", "40", "80"])
    ax.set_title(title, fontsize=8.2, loc="left")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(y)
    ax.set_yticklabels(LABELS, fontsize=7.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main(e):
    comp = HWG[1:]
    rows = paired_rows(e, [k for k, _, _ in comp])
    y = np.arange(len(comp))[::-1]
    fig = plt.figure(figsize=(3.4, H))
    a = fig.add_axes([0.30, 1.52 / H, 0.66, 0.82 / H])
    b = fig.add_axes([0.30, 0.42 / H, 0.66, 0.82 / H], sharex=a)
    panel(a, rows, y, 0, 1, "(a) Smaller error by more than 1")
    panel(b, rows, y, 2, 3, "(b) Smaller error by more than 10")
    plt.setp(a.get_xticklabels(), visible=False)
    b.set_xlabel("resamples (%)", labelpad=2)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.2, bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "figN15_hardware_paired")
    for (_, name, _), r in zip(comp, rows):
        print(f"vs {name.replace(chr(10), ' ')}: STAIR better by >1 in {r[0]:.1f}%, worse in {r[1]:.1f}%; "
              f"better by >10 in {r[2]:.1f}%, worse in {r[3]:.1f}%")


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    apply_style()
    main(errors(boot_energies()))
