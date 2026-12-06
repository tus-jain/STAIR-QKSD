import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import BLUE, GREY, INK, RED, STYLE, apply_style, fmt, guides, paired_panel, save, survival, \
    tail_axes
from stair_qksd.hardware import prefix_energies
from stair_qksd.store import DATA

with np.load(DATA / "hardware" / "matrices.npz", allow_pickle=False) as _z:
    S_BOOT, H_BOOT = _z["S_boot"], _z["H_boot"]
SECTOR = json.loads((DATA / "hardware" / "sector.json").read_text())
PART = json.loads((DATA / "hardware" / "partitions.json").read_text())
E0 = SECTOR["E0"]
WIDTH = SECTOR["E_max"] - SECTOR["E0"]
RC = PART["rule_ranks"]
RS = np.array([p["rank"] for p in PART["random"]])
RANK = {"cut": RC["overlap_bound"], "trace": RC["trace"], "AT": RC["auto_tot3"]}
GROUPS = [("STAIR", "STAIR", "STAIR"), ("cut", "Overlap and joint bounds", "overlap_bound"),
          ("trace", "Trace criterion", "trace"), ("AT", "AutoThresholding", "auto_tot3")]
HWG = [("STAIR", "STAIR", BLUE), ("AT", "AutoThresholding", STYLE["auto_tot3"][1]),
       ("trace", "Trace criterion", "#c08a00"), ("cut", "Overlap- and\njoint-bound cutoffs", STYLE["overlap_bound"][1])]
T = np.logspace(-1, np.log10(300), 600)
PS = np.linspace(50, 99.9, 400)
GUIDE = dict(color=GREY, lw=0.6, ls=":", zorder=0)


def boot_energies():
    return np.array([prefix_energies(H, S) for S, H in zip(S_BOOT, H_BOOT)])


def errors(Eb):
    e = {k: Eb[:, r - 1] - E0 for k, r in RANK.items()}
    e["STAIR"] = np.concatenate([Eb[:, r - 1] - E0 for r in RS])
    return e


def inf_abs(x):
    return np.where(np.isfinite(x), np.abs(x), np.inf)


def tiled(e, k):
    return np.tile(e[k], len(RS))


def logticks(ax):
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([1e-1, 1e0, 1e1, 1e2]))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def fig_ranks(Eb):
    fig = plt.figure(figsize=(3.4, 3.35))
    ax = fig.add_axes([0.2, 0.44, 0.77, 0.47])
    st = fig.add_axes([0.2, 0.04, 0.77, 0.2], sharex=ax)
    ranks = np.arange(1, 8)
    data = [(Eb[:, r - 1] - E0)[np.isfinite(Eb[:, r - 1])] for r in ranks]
    ax.axvspan(5.5, 7.6, color="#fbe7dc", zorder=0)
    bp = ax.boxplot(data, positions=ranks, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.1), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for k, b in enumerate(bp["boxes"]):
        b.set_facecolor("#cfe0f5" if k < 5 else "#f6c7ae")
        b.set_edgecolor(INK)
        b.set_linewidth(0.7)
    ax.axhline(0, color=GREY, lw=0.8, ls="--", zorder=1)
    ax.text(0.5, -2.5, r"$E_0$", fontsize=7.6, color="#666666", va="top")
    for lo, hi, lab, c in ((0.65, 5.35, "stable", "#1b4f91"), (5.65, 7.35, "unstable", "#b5461b")):
        ax.plot([lo, lo, hi, hi], [9.0, 10.5, 10.5, 9.0], color=c, lw=0.9, clip_on=False)
        ax.text((lo + hi) / 2, 11.3, lab, ha="center", va="bottom", fontsize=7.8, color=c, fontweight="bold")
    ax.set_xlim(0.4, 7.6)
    ax.set_ylim(-60, 20)
    ax.set_ylabel(r"energy error $\widetilde E_r-E_0$")
    ax.tick_params(axis="x", labelbottom=True)
    ax.set_xlabel("rank (overlap eigenvectors kept)", labelpad=2)
    counts = np.bincount(RS, minlength=8)
    rows = [("STAIR", [(r, f"{counts[r]}%") for r in sorted(set(RS.tolist()))], BLUE),
            ("AutoThr.", [(RC["auto_tot3"], "")], STYLE["auto_tot3"][1]), ("Trace", [(RC["trace"], "")], "#c08a00"),
            ("Cutoffs", [(RC["overlap_bound"], "")], STYLE["overlap_bound"][1])]
    for j, (lab, cells, c) in enumerate(rows):
        yy = len(rows) - 1 - j
        for r, txt in cells:
            if txt:
                st.text(r, yy, txt, ha="center", va="center", fontsize=7.0, color="white", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.18", fc=c, ec="none"))
            else:
                st.plot([r], [yy], "o", ms=6.5, color=c)
    st.set_yticks(range(len(rows)))
    st.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.4)
    st.set_ylim(-0.6, len(rows) - 0.4)
    st.tick_params(axis="x", labelbottom=False, length=0)
    st.tick_params(axis="y", length=0)
    st.grid(False)
    for sp in st.spines.values():
        sp.set_visible(False)
    for r in ranks:
        st.axvline(r, color="#eeeeee", lw=0.6, zorder=0)
    st.set_title("rank returned on the measured matrices", fontsize=7.6, loc="left", pad=3, color="#444444")
    save(fig, "figH1_ranks2026")


def paired_rows(e, comp):
    xs = inf_abs(e["STAIR"])
    rows = []
    for k in comp:
        with np.errstate(invalid="ignore"):
            diff = inf_abs(tiled(e, k)) - xs
        rows.append([100 * np.mean(diff > 1), 100 * np.mean(diff < -1), 100 * np.mean(diff > 10),
                     100 * np.mean(diff < -10)])
    return np.array(rows)


def fig_rules(e):
    fig = plt.figure(figsize=(7.2, 2.2))
    a = fig.add_axes([0.155, 0.2, 0.2, 0.6])
    big = [100 * np.mean(inf_abs(e[k]) > WIDTH) for k, _, _ in HWG]
    y = np.arange(len(HWG))[::-1]
    a.barh(y, big, color=[g[2] for g in HWG], height=0.6, alpha=0.9)
    for yi, v in zip(y, big):
        a.text(v * 1.25, yi, fmt(v), va="center", fontsize=7.4)
    a.set_xscale("log")
    a.set_xlim(0.05, 1500)
    a.set_yticks(y)
    a.set_yticklabels([g[1] for g in HWG], fontsize=7.4)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("resamples (%)")
    a.grid(axis="y", visible=False)
    a.set_title("(a) Error larger than the\nspectral width $W$", loc="left", fontsize=8.4)
    a.text(0.98, 0.98, "lower is better", transform=a.transAxes, ha="right", va="top", fontsize=7.2, color="#555555",
           style="italic")
    comp = HWG[1:]
    rows = paired_rows(e, [k for k, _, _ in comp])
    yc = np.arange(len(comp))[::-1]
    b = fig.add_axes([0.53, 0.2, 0.215, 0.6])
    c = fig.add_axes([0.775, 0.2, 0.215, 0.6], sharey=b)
    for ax, (iw, il), title in ((b, (0, 1), "(b) Smaller error by more than 1"), (c, (2, 3), "(c) By more than 10")):
        ax.barh(yc, rows[:, iw], color=BLUE, height=0.6, label="STAIR better")
        ax.barh(yc, -rows[:, il], color=RED, height=0.6, label="other rule better")
        for yi, w, l in zip(yc, rows[:, iw], rows[:, il]):
            ax.text(w + 2, yi, fmt(w), va="center", fontsize=7.2, color=BLUE)
            ax.text(-l - 2, yi, fmt(l), va="center", ha="right", fontsize=7.2, color=RED)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_xlim(-48, 105)
        ax.set_title(title, fontsize=8.4, loc="left")
        ax.set_xlabel("resamples (%)")
        ax.grid(axis="y", visible=False)
        ax.set_xticks([-40, 0, 40, 80])
        ax.set_xticklabels(["40", "0", "40", "80"])
        ax.tick_params(axis="y", length=0)
    b.set_yticks(yc)
    b.set_yticklabels(["vs " + g[1].replace("\n", " ") if g[0] != "cut" else "vs cutoffs" for g in comp], fontsize=7.4)
    plt.setp(c.get_yticklabels(), visible=False)
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=7.4, bbox_to_anchor=(0.995, 1.0))
    for ax in (a, b, c):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    save(fig, "figH2_rules2026")


def fig_sign(e):
    fig = plt.figure(figsize=(3.4, 1.95))
    a = fig.add_axes([0.33, 0.2, 0.64, 0.75])
    y = np.arange(len(HWG))[::-1]
    parts = []
    for k, _, _ in HWG:
        v = e[k]
        n = len(v)
        f = np.where(np.isfinite(v), v, np.nan)
        parts.append((100 * np.sum(f < -3) / n, 100 * np.sum(np.abs(f) <= 3) / n, 100 * np.sum(f > 3) / n))
    parts = np.array(parts)
    left = np.zeros(len(HWG))
    for j, c in enumerate(("#d6604d", "#bdbdbd", "#4393c3")):
        a.barh(y, parts[:, j], left=left, color=c, height=0.6)
        for yi, l0, v in zip(y, left, parts[:, j]):
            if v >= 7:
                a.text(l0 + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7.0,
                       color=INK if j == 1 else "white")
        left += parts[:, j]
    for xx, txt, c, ha in ((1, "more than 3\nbelow $E_0$", "#b2182b", "left"),
                           (50, "within 3\nof $E_0$", "#555555", "center"),
                           (99, "more than 3\nabove $E_0$", "#2166ac", "right")):
        a.text(xx, y[0] + 0.45, txt, ha=ha, va="bottom", fontsize=6.8, color=c, linespacing=1.05)
    a.set_ylim(-0.5, len(HWG) - 0.5 + 0.8)
    a.set_xlim(0, 100)
    a.set_yticks(y)
    a.set_yticklabels([g[1] for g in HWG], fontsize=7.4)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("resamples (%)")
    a.grid(axis="y", visible=False)
    for sp in ("top", "right", "left"):
        a.spines[sp].set_visible(False)
    save(fig, "figH3_sign2026")


def fig_partitions(e):
    fig = plt.figure(figsize=(7.2, 4.7))
    gs = fig.add_gridspec(2, 6)
    top = [fig.add_subplot(gs[0, 2 * j:2 * j + 2]) for j in range(3)]
    a3, a4 = fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])
    xs = inf_abs(e["STAIR"])
    for ax, (k, l, st), tg, xmax in zip(top, GROUPS[1:], "abc", (150, 80, 25)):
        xo = inf_abs(tiled(e, k))
        d = np.where(np.isinf(xo) & np.isfinite(xs), np.inf, xo - xs)
        paired_panel(ax, d, T, len(d), r"difference $t$ in $|e|$", "other rule")
        ax.set_xlim(0.1, xmax)
        ax.set_ylim(5e-5, 1.3)
        ax.axvline(1, **GUIDE)
        ax.axvline(10, **GUIDE)
        logticks(ax)
        ax.set_title(f"({tg}) {l}", loc="left", fontsize=7.4)
    for ax in top[1:]:
        ax.sharey(top[0])
        ax.tick_params(labelleft=False)
    top[0].set_ylabel("fraction of resamples")
    for k, l, st in GROUPS:
        lab, c, ls, lw = STYLE[st]
        a3.plot(PS, np.percentile(inf_abs(e[k]), PS), color=c, ls=ls, lw=lw, label=l)
        y = survival(np.where(np.isfinite(e[k]), -e[k], -np.inf), T)
        a4.step(T, np.where(y > 0, y, np.nan), where="post", color=c, ls=ls, lw=lw)
    a3.set_yscale("log")
    a3.set_xlim(50, 100)
    a3.set_ylim(0.8, 200)
    a3.set_xlabel(r"$p$")
    a3.set_ylabel(r"$p$th percentile of $|e|$")
    a3.axvline(90, **GUIDE)
    tail_axes(a4, T, len(xs), r"$t$")
    a4.set_xlim(0.1, 150)
    a4.set_ylim(2e-4, 1.3)
    guides(a4)
    logticks(a4)
    a4.set_ylabel(r"$P(e<-t)$")
    for ax, tg in zip((a3, a4), "de"):
        ax.set_title(f"({tg})", loc="left", fontsize=8.6)
    h1, l1 = top[0].get_legend_handles_labels()
    h2, l2 = a3.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=2.6, fontsize=7.2)
    fig.legend(h2, l2, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.505), handlelength=2.6, fontsize=7.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.5, h_pad=3.2)
    save(fig, "figH_partitions")


def smooth_density(x, grid, h):
    x = x[np.isfinite(x)]
    dx = grid[1] - grid[0]
    edges = np.append(grid - dx / 2, grid[-1] + dx / 2)
    n, _ = np.histogram(x, bins=edges)
    k = np.exp(-0.5 * (np.arange(-int(4 * h / dx), int(4 * h / dx) + 1) * dx / h) ** 2)
    return np.convolve(n, k / k.sum(), mode="same") / (len(x) * dx)


def fig_signed(e):
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(3.4, 4.5), sharex=True)
    grid = np.arange(-150, 20, 0.02)
    for k, l, st in GROUPS[1:] + GROUPS[:1]:
        lab, c, ls, lw = STYLE[st]
        x = e[k][np.isfinite(e[k])]
        a0.plot(grid, smooth_density(x, grid, 0.6), color=c, ls=ls, lw=lw, label=l)
        a1.plot(grid, np.searchsorted(np.sort(x), grid, side="right") / len(x), color=c, ls=ls, lw=lw)
        if k in ("STAIR", "AT"):
            for ax in (a0, a1):
                ax.axvline(np.mean(x), color=c, ls=(0, (3, 2)), lw=1.1, zorder=4)
    for ax in (a0, a1):
        ax.axvline(0, color="#6a6a6a", lw=1.6, zorder=1)
        ax.set_xscale("symlog", linthresh=1, linscale=0.5)
        ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([-100, -10, -1, 0, 1, 10]))
        ax.xaxis.set_major_formatter(mpl.ticker.FixedFormatter(
            [r"$-100$", r"$-10$", r"$-1$", r"$0$", r"$1$", r"$10$"]))
        ax.xaxis.set_minor_locator(mpl.ticker.SymmetricalLogLocator(base=10, linthresh=1, subs=np.arange(2, 10)))
    a1.set_xlim(-150, 20)
    a0.set_ylim(0, None)
    a0.set_ylabel(r"density of $e$")
    a1.set_ylim(0, 1)
    a1.set_xlabel(r"$e$")
    a1.set_ylabel("fraction of resamples\n" + r"with error below $e$")
    a0.set_title("(a)", loc="left", fontsize=8.6)
    a1.set_title("(b)", loc="left", fontsize=8.6)
    h, l = a0.get_legend_handles_labels()
    fig.legend(h[-1:] + h[:-1], l[-1:] + l[:-1], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=6.6,
               handlelength=2.4, columnspacing=1.0, labelspacing=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6)
    save(fig, "figH_signed")


def numbers(Eb, e):
    print(f"E0 {E0:.2f}, highest level {SECTOR['E_max']:.2f}, width {SECTOR['E_max'] - E0:.2f}")
    print(f"processing all 300 twirls differs from the published matrices by "
          f"{PART['contiguous']['max_difference_from_published']:.2g}, below 1e-4")
    print("ranks on the measured matrices:", RC, "| STAIR, consecutive batches:", PART["contiguous"]["rank"])
    print("STAIR ranks over the random divisions:", {int(r): int(n) for r, n in zip(*np.unique(RS, return_counts=True))})
    missing = [int(np.sum(~np.isfinite(Eb[:, r - 1]))) for r in range(1, 11)]
    print("resamples without an energy at ranks 1-10:", missing)
    for r in range(1, 11):
        a = inf_abs(Eb[:, r - 1] - E0)
        print(f"rank {r}: p90 |e| {np.percentile(a, 90):.2f}, |e|>W in {100*np.mean(a > WIDTH):.1f}%")
    xs = inf_abs(e["STAIR"])
    stats = {}
    for k, l, _ in GROUPS:
        x, a = e[k], inf_abs(e[k])
        fin = np.isfinite(x)
        s = {"median": np.median(a), "p90": np.percentile(a, 90), "gtW": 100 * np.mean(a > WIDTH),
             "mean": np.mean(x[fin]), "below3": 100 * np.mean(np.where(fin, x, np.nan) < -3),
             "above3": 100 * np.mean(np.where(fin, x, np.nan) > 3), "max": np.max(a[fin])}
        if k != "STAIR":
            d = inf_abs(tiled(e, k)) - xs
            df = d[np.isfinite(d)]
            s.update(max_win=df.max(), max_loss=max(0.0, -df.min()))
        stats[k] = s
        print(l + ": " + ", ".join(f"{q} {v:.2f}" for q, v in s.items()))
    for k in ("cut", "trace", "AT"):
        print(f"|e|>W relative to STAIR, {k}: {stats[k]['gtW'] / stats['STAIR']['gtW']:.1f}x")
    rows = paired_rows(e, ["AT", "trace", "cut"])
    for k, r in zip(("AT", "trace", "cut"), rows):
        print(f"STAIR vs {k}: better by >1 {r[0]:.1f}%, worse by >1 {r[1]:.1f}%, better by >10 {r[2]:.1f}%, "
              f"worse by >10 {r[3]:.2f}%")
    for r in sorted(set(RS.tolist())):
        print(f"rank {r}: mean signed error {np.nanmean(Eb[:, r - 1] - E0):+.3f}")


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    apply_style()
    Eb = boot_energies()
    e = errors(Eb)
    fig_ranks(Eb)
    fig_rules(e)
    fig_sign(e)
    fig_partitions(e)
    fig_signed(e)
    numbers(Eb, e)
