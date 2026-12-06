import matplotlib.pyplot as plt

from scripts.figures.common import GREY, T, TI, absx, apply_style, benchmark, infid, paired_panel, save

COMP = ["overlap_bound", "joint_exact", "joint_lambda", "trace", "auto_tot3"]
SHORT = {"overlap_bound": "Overlap bound", "joint_exact": r"Joint, exact $\Vert\hat H\Vert$",
         "joint_lambda": r"Joint, $\lambda$", "trace": "Trace criterion", "auto_tot3": "AutoThresholding"}


def main():
    d = benchmark()
    n = len(d)
    fig, axs = plt.subplots(2, len(COMP), figsize=(7.2, 4.2), sharey=True)
    xs, Is = absx(d, "STAIR"), infid(d, "STAIR")
    for j, m in enumerate(COMP):
        paired_panel(axs[0, j], absx(d, m) - xs, T, n, r"difference $t$ in $|x|$", "other rule")
        paired_panel(axs[1, j], infid(d, m) - Is, TI, n, r"difference $t$ in $I$ (%)", "other rule")
        axs[0, j].set_title(f"({'abcde'[j]}) {SHORT[m]}", loc="left", fontsize=7.4)
        axs[1, j].set_title(f"({'fghij'[j]})", loc="left", fontsize=7.4)
        axs[0, j].axvline(1, color=GREY, lw=0.6, ls=":", zorder=0)
        axs[1, j].axvline(10, color=GREY, lw=0.6, ls=":", zorder=0)
    axs[0, 0].set_ylabel("fraction of calculations\n(energy error)")
    axs[1, 0].set_ylabel("fraction of calculations\n(infidelity)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.3, h_pad=0.8)
    save(fig, "fig5_paired2026")


if __name__ == "__main__":
    apply_style()
    main()
