import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figures.common import NAME, PLAIN, STYLE, apply_style, benchmark, better, save
from stair_qksd.store import DATA

ORDER = ["STAIR", "auto_tot3", "joint_exact", "joint_lambda", "overlap_bound", "trace"]
MARK = {"STAIR": "o", "auto_tot3": "s", "joint_exact": "^", "joint_lambda": "v", "overlap_bound": "D", "trace": "x"}
Q_EDGES = [0.5, 1, 2, 4, 8, np.inf]
Q_LABELS = ["0.5-1", "1-2", "2-4", "4-8", r"$>8$"]
TITLES = [["(a) Number of shots", "(b) Krylov dimension", "(c) Hamiltonian noise"],
          ["(d) Number of shots", "(e) Krylov dimension", "(f) Hamiltonian noise"]]


def rates(x):
    x = np.asarray(x, float)
    return 100 * np.mean(np.abs(x) <= 1), 100 * np.mean(x < -1)


def main():
    d = benchmark()
    cat = pd.read_csv(DATA / "molecules" / "catalog.csv")[["key", "lam"]].rename(columns={"lam": "lam_cat"})
    d = d.merge(cat, on="key")
    d["Q"] = d.lam_cat * 1e-3 / 1.6e-3 * np.sqrt(d.n_c / d.n_h)
    edges = np.arange(3.0, 6.01, 0.5)
    d["group"] = np.clip(np.digitize(np.log10(d.n_c), edges) - 1, 0, len(edges) - 2)
    centres = 10 ** ((edges[:-1] + edges[1:]) / 2)
    Ms = sorted(d.M.unique())
    qx = np.arange(len(Q_LABELS))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey="row")
    stats = {}
    for m in ORDER[::-1]:
        label, color, ls, lw = STYLE[m]
        x = d[f"x_{m}"]
        by_shots = [rates(x[d.group == k]) for k in range(len(centres))]
        by_M = [rates(x[d.M == M]) for M in Ms]
        by_Q = [rates(x[(d.Q > lo) & (d.Q <= hi)]) for lo, hi in zip(Q_EDGES[:-1], Q_EDGES[1:])]
        stats[m] = (by_shots, by_M, by_Q)
        kw = dict(color=color, ls=ls, lw=max(lw, 1.2) + (0.4 if m == "STAIR" else 0), marker=MARK[m], ms=3.6,
                  mfc=color if m == "STAIR" else "white", mew=0.9, label=NAME[m], zorder=5 if m == "STAIR" else 3)
        for row in (0, 1):
            axs[row, 0].plot(centres, [s[row] for s in by_shots], **kw)
            axs[row, 1].plot(Ms, [s[row] for s in by_M], **kw)
            axs[row, 2].plot(qx, [s[row] for s in by_Q], **kw)
    for ax in axs[:, 0]:
        ax.set_xscale("log")
        ax.set_xlim(1.3e3, 8e5)
    for ax in axs[:, 1]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ms)
        ax.set_xticklabels([str(M) for M in Ms])
        ax.minorticks_off()
        ax.set_xlim(7, 72)
    for ax in axs[:, 2]:
        ax.set_xticks(qx)
        ax.set_xticklabels(Q_LABELS)
        ax.set_xlim(-0.4, len(qx) - 0.6)
    for ax in axs[0]:
        ax.set_ylim(0, 100)
    for ax in axs[1]:
        ax.set_ylim(-2, 92)
    axs[1, 0].set_xlabel(r"shots per batch, $n_c$")
    axs[1, 1].set_xlabel(r"Krylov dimension $M$")
    axs[1, 2].set_xlabel(r"Hamiltonian noise scale $Q$")
    axs[0, 0].set_ylabel("reach chemical accuracy (%)")
    axs[1, 0].set_ylabel("false low energy (%)")
    for i in range(2):
        for j in range(3):
            axs[i, j].set_title(TITLES[i][j] + "\n", fontsize=8.6, loc="left")
            better(axs[i, j], "higher is better" if i == 0 else "lower is better", x=0.0, y=1.075, ha="left")
            for sp in ("top", "right"):
                axs[i, j].spines[sp].set_visible(False)
    h, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], labels[::-1], loc="lower center", ncol=3, fontsize=7.6, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.6, w_pad=0.8)
    save(fig, "figN3_shots_M")
    for m in ORDER:
        by_shots, by_M, by_Q = stats[m]
        print(f"{PLAIN[m]}: success {by_shots[0][0]:.1f}-{by_shots[-1][0]:.1f}% over n_c, "
              f"{by_M[0][0]:.1f}-{by_M[-1][0]:.1f}% over M, {by_Q[0][0]:.1f}-{by_Q[-1][0]:.1f}% over Q; "
              f"false low {by_Q[0][1]:.1f}-{by_Q[-1][1]:.1f}% over Q")


if __name__ == "__main__":
    apply_style()
    main()
