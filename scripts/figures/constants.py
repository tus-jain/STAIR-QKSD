import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figures.common import BLUE, PLAIN, STYLE, apply_style, save
from stair_qksd.store import DATA

COMP = ["overlap_bound", "joint_exact", "joint_lambda", "trace", "auto_tot3"]
KNOBS = [("B=", r"Batches $B$", 25), ("alpha=", r"False-mark level $\alpha$", 0.05)]


def kept():
    d = pd.read_csv(DATA / "constants" / "calculations.csv.gz", keep_default_na=False, na_values=[""])
    d["setting"] = d.setting.astype(str)
    best = d[d.rule == "best"][["key", "slot", "x"]].rename(columns={"x": "x_best"})
    d = d[d.rule != "best"].merge(best, on=["key", "slot"])
    return d[d.x_best.abs() <= 1]


def stats(g):
    a, x, I = g.x.abs(), g.x, 1.0 - g.F
    return pd.Series({"n": len(g), "succ": 100 * (a <= 1).mean(), "gt10": 100 * (a > 10).mean(),
                      "n10": int((a > 10).sum()), "n100": int((a > 100).sum()), "neg": int((x < -1).sum()),
                      "I10": 100 * (I <= 0.1).mean(), "I90": int((I > 0.9).sum())})


def knob_rows(S, pre, default):
    rows = [(float(st[len(pre):]), r) for st, r in S.iterrows() if st.startswith(pre)]
    rows.append((default, S.loc["B=25"]))
    return sorted({v: r for v, r in rows}.items())


def figure(S, C):
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.25))
    panels = [(0, "succ"), (0, "gt10"), (1, "succ"), (1, "gt10")]
    ticks = ([10, 25, 50, 100], [0.01, 0.05, 0.2])
    for k, (j, col) in enumerate(panels):
        pre, xl, default = KNOBS[j]
        kr = knob_rows(S, pre, default)
        v = np.array([x for x, _ in kr])
        ax = axs[k]
        for m in COMP:
            l, c, ls, lw = STYLE[m]
            ax.axhline(C.loc[m, col], color=c, ls=ls, lw=lw, label=l)
        ax.plot(v, np.array([r[col] for _, r in kr]), color=BLUE, lw=1.8, marker="o", ms=3.4, label="STAIR", zorder=5)
        ax.axvline(default, color="#9a9a9a", lw=0.6, ls=":", zorder=0)
        ax.set_xscale("log")
        if j == 0:
            ax.set_xlim(8, 125)
        ax.set_xticks(ticks[j])
        ax.set_xticklabels([f"{t:g}" for t in ticks[j]])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xl)
        if col == "succ":
            ax.set_ylim(0, 100)
            ax.set_ylabel(r"Success (%)")
        else:
            ax.set_yscale("log")
            ax.set_ylim(0.5, 100)
            ax.set_ylabel(r"$|x|>10$ (%)")
        ax.set_title(f"({'abcd'[k]})", loc="left", fontsize=8.6)
    h, l = axs[0].get_legend_handles_labels()
    order = [l.index("STAIR")] + [i for i in range(len(l)) if l[i] != "STAIR"]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=6,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.9, columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 0.995, 0.88), w_pad=0.9)
    save(fig, "figE_constants")


def table(S, C):
    print("Table: STAIR with one constant changed at a time")
    print("rule, success (%), |x|>10, |x|>100, x<-1, I<=10% (%), I>90%")
    for st, r in S.iterrows():
        print(f"STAIR {st}: {r.succ:.1f}, {int(r.n10)}, {int(r.n100)}, {int(r.neg)}, {r.I10:.1f}, {int(r.I90)}")
    for m, r in C.iterrows():
        print(f"{PLAIN[m]}: {r.succ:.1f}, {int(r.n10)}, {int(r.n100)}, {int(r.neg)}, {r.I10:.1f}, {int(r.I90)}")


if __name__ == "__main__":
    apply_style()
    d = kept()
    stair = d[d.rule == "STAIR"]
    S = stair.groupby("setting", sort=False).apply(stats, include_groups=False)
    C = d[d.rule != "STAIR"].groupby("rule", sort=False).apply(stats, include_groups=False)
    figure(S, C)
    table(S, C)
    print(f"{int(S.n.iloc[0])} kept calculations from {stair.key.nunique()} molecules")
