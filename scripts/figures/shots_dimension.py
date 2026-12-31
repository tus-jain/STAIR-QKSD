import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import NAME, PLAIN, STYLE, apply_style, benchmark, better, save

ORDER = ["STAIR", "auto_tot3", "joint_exact", "joint_lambda", "overlap_bound", "trace"]
MARK = {"STAIR": "o", "auto_tot3": "s", "joint_exact": "^", "joint_lambda": "v", "overlap_bound": "D", "trace": "x"}
PANELS = [((0, 0), "(a) Success against the number of shots", "higher is better"),
          ((0, 1), "(b) Success against the Krylov dimension", "higher is better"),
          ((1, 0), "(c) False low energies against the number of shots", "lower is better"),
          ((1, 1), "(d) False low energies against the Krylov dimension", "lower is better")]


def rates(x):
    x = np.asarray(x, float)
    return 100 * np.mean(np.abs(x) <= 1), 100 * np.mean(x < -1)


def main():
    d = benchmark()
    edges = np.arange(3.0, 6.01, 0.5)
    d["group"] = np.clip(np.digitize(np.log10(d.n_c), edges) - 1, 0, len(edges) - 2)
    centres = 10 ** ((edges[:-1] + edges[1:]) / 2)
    Ms = sorted(d.M.unique())
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey="row")
    stats = {}
    for m in ORDER[::-1]:
        label, color, ls, lw = STYLE[m]
        x = d[f"x_{m}"]
        by_shots = [rates(x[d.group == k]) for k in range(len(centres))]
        by_M = [rates(x[d.M == M]) for M in Ms]
        stats[m] = (by_shots, by_M)
        kw = dict(color=color, ls=ls, lw=max(lw, 1.2) + (0.4 if m == "STAIR" else 0), marker=MARK[m], ms=3.8,
                  mfc=color if m == "STAIR" else "white", mew=0.9, label=NAME[m], zorder=5 if m == "STAIR" else 3)
        axs[0, 0].plot(centres, [s[0] for s in by_shots], **kw)
        axs[1, 0].plot(centres, [s[1] for s in by_shots], **kw)
        axs[0, 1].plot(Ms, [s[0] for s in by_M], **kw)
        axs[1, 1].plot(Ms, [s[1] for s in by_M], **kw)
    for ax in axs[:, 0]:
        ax.set_xscale("log")
        ax.set_xlim(1.3e3, 8e5)
    for ax in axs[:, 1]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ms)
        ax.set_xticklabels([str(M) for M in Ms])
        ax.minorticks_off()
        ax.set_xlim(7, 72)
    for ax in axs[0]:
        ax.set_ylim(0, 100)
    for ax in axs[1]:
        ax.set_ylim(-2, 82)
    axs[1, 0].set_xlabel(r"Hadamard-test shots per batch, $n_c$")
    axs[1, 1].set_xlabel(r"Krylov dimension $M$")
    axs[0, 0].set_ylabel("reach chemical accuracy (%)")
    axs[1, 0].set_ylabel("false low energy (%)")
    for (i, j), title, sub in PANELS:
        axs[i, j].set_title(title + "\n", fontsize=8.6, loc="left")
        better(axs[i, j], sub, x=0.0, y=1.075, ha="left")
        for sp in ("top", "right"):
            axs[i, j].spines[sp].set_visible(False)
    h, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], labels[::-1], loc="lower center", ncol=3, fontsize=7.6, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.6, w_pad=1.0)
    save(fig, "figN3_shots_M")
    for m in ORDER:
        by_shots, by_M = stats[m]
        print(f"{PLAIN[m]}: success {by_shots[0][0]:.1f}-{by_shots[-1][0]:.1f}% over n_c, "
              f"{by_M[0][0]:.1f}-{by_M[-1][0]:.1f}% over M; largest false-low rate "
              f"{max(s[1] for s in by_shots + by_M):.2f}%")


if __name__ == "__main__":
    apply_style()
    main()
