import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory, offset_copy

from scripts.figures.common import COL, INK, absx, apply_style, better, save
from scripts.figures.common_molecules import MOLTEX, load

RULES = ["STAIR", "auto_tot3", "joint_exact", "overlap_bound", "trace"]
LABEL = {"STAIR": "STAIR", "auto_tot3": "AutoThresholding", "joint_exact": "Joint-bound cutoffs (both)",
         "overlap_bound": "Overlap-bound cutoff", "trace": "Trace criterion"}
PANELS = [(0, "(a) Reach chemical accuracy", "higher is better"),
          (1, r"(b) Error above $10\times$ chemical accuracy", "lower is better")]
H = 2.75


def main(d, systems):
    order = list(systems)
    for key in order:
        g = d[d.key == key]
        assert np.allclose(g.x_joint_exact, g.x_joint_lambda, equal_nan=True), key
    groups = (([i for i, k in enumerate(order) if systems[k]["stretch"] != 1.0], r"stretched $1.5\times$"),
              ([i for i, k in enumerate(order) if systems[k]["stretch"] == 1.0], "equilibrium"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, H))
    x = np.arange(len(order))
    w = 0.165
    for ax, (k, title, sub) in zip(axs, PANELS):
        for j, m in enumerate(RULES):
            v = [100 * (np.mean(absx(d[d.key == key], m) <= 1) if k == 0 else np.mean(absx(d[d.key == key], m) > 10))
                 for key in order]
            xs = x + (j - 2) * w
            ax.bar(xs, v, w * 0.92, color=COL[m], label=LABEL[m] if k == 0 else None, zorder=3)
            for xi, vi in zip(xs, v):
                if vi == 0:
                    ax.text(xi, 1.2, "0", ha="center", va="bottom", fontsize=6.2, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([MOLTEX[systems[kk]["molecule"]] for kk in order], fontsize=7.6)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.55, len(order) - 0.45)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="x", visible=False)
        ax.set_title(title + "\n", loc="left", fontsize=8.6)
        better(ax, sub, x=0.0, y=1.075, ha="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for idx, txt in groups:
            a, b = min(idx) - 0.42, max(idx) + 0.42
            ax.plot([a, b], [0, 0], color="#999999", lw=0.6, clip_on=False,
                    transform=offset_copy(tr, fig=fig, y=-17, units="points"))
            ax.text((a + b) / 2, 0, txt, ha="center", va="baseline", fontsize=7.0, color="#444444",
                    transform=offset_copy(tr, fig=fig, y=-25.5, units="points"))
    axs[0].set_ylabel("calculations (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7.4, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout(rect=(0, 0.055, 1, 1), w_pad=1.5)
    save(fig, "figN4_common_molecules")
    for key in order:
        g = d[d.key == key]
        print(key, len(g), " | ".join(f"{m} {100 * np.mean(absx(g, m) <= 1):.1f}/{100 * np.mean(absx(g, m) > 10):.1f}"
                                      for m in RULES))


if __name__ == "__main__":
    apply_style()
    main(*load())
