import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import FLOOR, NAME, PLAIN, ORDER, STYLE, absx, apply_style, benchmark, better, infid, save, strata_frame

WORDS = {"p0 bin": "reference weight $p_0$", "n_c bin": "shots $n_c$", "M bin": "Krylov dimension $M$",
         "q bin": "qubits", "s bin": "stretch", "basis2": "basis"}


def main():
    d, groups = strata_frame(benchmark())
    rules = ["best"] + ORDER
    xs, labels, seps, vals = [], [], [], {m: ([], []) for m in rules}
    pos = 0
    for col in groups:
        cats = list(d[col].cat.categories) if hasattr(d[col], "cat") else sorted(d[col].unique())
        start = len(xs)
        for c in cats:
            g = d[d[col] == c]
            for m in rules:
                vals[m][0].append(100 * np.mean(absx(g, m) > 100))
                vals[m][1].append(100 * np.mean(infid(g, m) > 90))
            xs.append(pos)
            labels.append(str(c))
            pos += 1
        seps.append((start, len(xs) - 1, WORDS[col]))
        pos += 0.8
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True)
    for m in rules:
        l, c, ls, lw = STYLE[m]
        for k, ax in enumerate((ax0, ax1)):
            if m == "best" and k == 0:
                continue
            v = np.array(vals[m][k])
            for lo, hi, _ in seps:
                idx = np.arange(lo, hi + 1)
                yv = np.where(v[idx] > 0, v[idx], FLOOR)
                ok = v[idx] > 0
                ax.plot(np.array(xs)[idx], yv, color=c, ls=ls, lw=lw, label=NAME[m] if (lo == 0 and k == 1) else None)
                ax.plot(np.array(xs)[idx][ok], yv[ok], ls="none", marker="o", ms=3, color=c)
                ax.plot(np.array(xs)[idx][~ok], yv[~ok], ls="none", marker="o", ms=3.4, mfc="white", mec=c, mew=0.9)
    ax0.set_ylabel("error above $100\\times$\nchem. acc. (%)")
    ax1.set_ylabel("state infidelity\nabove $90\\%$ (%)")
    for ax in (ax0, ax1):
        ax.set_yscale("log")
        ax.set_ylim(FLOOR * 0.6, 150)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.4)
    for j, (lo, hi, name) in enumerate(seps):
        ax0.text(0.5 * (xs[lo] + xs[hi]), 190, name, ha="center", va="bottom", fontsize=8.0)
        for ax in (ax0, ax1):
            ax.axvspan(xs[lo] - 0.4, xs[hi] + 0.4, color="#f2f2f2" if j % 2 else "white", zorder=-1)
    ax0.set_title("(a) Energy", loc="left", fontsize=8.6, pad=16)
    ax1.set_title("(b) State", loc="left", fontsize=8.6)
    better(ax0, "percentage of calculations, lower is better", x=1.0, y=1.2, ha="right")
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    save(fig, "fig4_groups2026")
    i0, i1 = labels.index("8-12"), labels.index("64")
    for m in ("overlap_bound", "STAIR"):
        print(f"{PLAIN[m]}: |x|>100 in {vals[m][0][i0]:.2f}% at M=8-12 and {vals[m][0][i1]:.2f}% at M=64")


if __name__ == "__main__":
    apply_style()
    main()
