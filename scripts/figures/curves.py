import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import GREY, NAME, ORDER, STYLE, T, TI, absx, apply_style, benchmark, better, infid, save, survival


def main(family="molecules"):
    d = benchmark(family)
    acc = "chemical accuracy" if family == "molecules" else r"$10^{-3}W$"
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 2.85))
    for m in ["best"] + ORDER:
        l, c, ls, lw = STYLE[m]
        for ax, v, grid in ((a0, absx(d, m), T), (a1, infid(d, m), TI)):
            yv = survival(v, grid)
            ax.step(grid, np.where(yv > 0, yv, np.nan), where="post", color=c, ls=ls, lw=lw,
                    label=NAME[m] if ax is a0 else None)
    for ax, grid in ((a0, T), (a1, TI)):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(1e-5, 1.4)
    a0.axvline(1, color=GREY, lw=0.7, ls=":", zorder=0)
    a0.text(1.15, 2e-5, "chemical\naccuracy" if family == "molecules" else r"$10^{-3}W$", fontsize=7.2,
            color="#666666", va="bottom")
    a1.axvline(10, color=GREY, lw=0.7, ls=":", zorder=0)
    a1.text(11.5, 2e-5, r"$10\%$", fontsize=7.2, color="#666666", va="bottom")
    a0.set_xlabel(r"energy error $t$ (units of " + acc + ")")
    a0.set_ylabel(r"fraction of calculations" + "\n" + r"with error above $t$")
    a1.set_xlabel(r"state infidelity $t$ (%)")
    a1.set_ylabel(r"fraction of calculations" + "\n" + r"with infidelity above $t$")
    a0.set_title("(a) Energy error", loc="left", fontsize=8.8)
    a1.set_title("(b) State infidelity", loc="left", fontsize=8.8)
    for ax in (a0, a1):
        better(ax, "lower curve is better", y=1.075)
    a0.xaxis.set_major_locator(mpl.ticker.FixedLocator([1e-2, 1, 1e2, 1e4]))
    a1.xaxis.set_major_locator(mpl.ticker.FixedLocator([1e-2, 1, 1e2]))
    for ax in (a0, a1):
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    h, l = a0.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7.2, handlelength=2.6,
               columnspacing=1.1)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=1.5)
    save(fig, "fig3_curves2026" if family == "molecules" else "figS_spin2026")
    if family == "molecules":
        crossing(d)


def crossing(d):
    def above(v, t):
        return len(v) - np.searchsorted(v, t, side="right")

    s = np.sort(absx(d, "STAIR"))
    others = [np.sort(absx(d, m)) for m in ORDER if m != "STAIR"]
    ts = np.unique(np.concatenate([s] + others))
    ts = ts[np.isfinite(ts) & (ts >= T[0])]
    fewest = np.array([above(s, t) < min(above(v, t) for v in others) for t in ts])
    no_more = np.array([above(s, t) <= min(above(v, t) for v in others) for t in ts])
    print(f"STAIR has fewer calculations with |x| above t than every other rule for {T[0]:g} <= t < {ts[~fewest][0]:.0f}, "
          f"and not more for t < {ts[~no_more][0]:.0f}")


if __name__ == "__main__":
    apply_style()
    main(*sys.argv[1:])
