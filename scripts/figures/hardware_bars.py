import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.common import INK, apply_style, better, fmt, save
from scripts.figures.hardware import HWG, WIDTH, boot_energies, errors, inf_abs

H = 2.15
SIGN = (("#d6604d", 0, "more than 3 below $E_0$", "#b2182b", "left"), ("#bdbdbd", 50, "within 3", "#555555", "center"),
        ("#4393c3", 100, "more than 3 above", "#2166ac", "right"))


def main(e):
    fig = plt.figure(figsize=(7.2, H))
    a = fig.add_axes([0.155, 0.43 / H, 0.25, (H - 0.86) / H])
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
    a.set_title("(a) Error larger than the spectral width $W$\n", loc="left", fontsize=8.4)
    better(a, "lower is better", x=0.0, y=1.075, ha="left")
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    b = fig.add_axes([0.6, 0.43 / H, 0.38, (H - 0.86) / H])
    parts = []
    for k, _, _ in HWG:
        v = e[k]
        f = np.where(np.isfinite(v), v, np.nan)
        parts.append((100 * np.sum(f < -3) / len(v), 100 * np.sum(np.abs(f) <= 3) / len(v), 100 * np.sum(f > 3) / len(v)))
    parts = np.array(parts)
    left = np.zeros(len(HWG))
    for j, (color, _, _, _, _) in enumerate(SIGN):
        b.barh(y, parts[:, j], left=left, color=color, height=0.6)
        for yi, l0, v in zip(y, left, parts[:, j]):
            if v >= 7:
                b.text(l0 + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7.0,
                       color=INK if j == 1 else "white")
        left += parts[:, j]
    for _, xx, txt, color, ha in SIGN:
        b.text(xx, y[0] + 0.42, txt, ha=ha, va="bottom", fontsize=6.9, color=color)
    b.set_ylim(-0.5, len(HWG) - 0.5 + 0.45)
    b.set_xlim(0, 100)
    b.set_yticks(y)
    b.set_yticklabels([g[1] for g in HWG], fontsize=7.4)
    b.tick_params(axis="y", length=0)
    b.set_xlabel("resamples (%)")
    b.grid(axis="y", visible=False)
    b.set_title("(b) Sign of the error\n", loc="left", fontsize=8.4)
    for sp in ("top", "right", "left"):
        b.spines[sp].set_visible(False)
    save(fig, "figN5_hardware")
    for (k, name, _), v, p in zip(HWG, big, parts):
        print(f"{name.replace(chr(10), ' ')}: |e| > W in {v:.2f}%, below/within/above 3: {p[0]:.1f}/{p[1]:.1f}/{p[2]:.1f}%")


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    apply_style()
    main(errors(boot_energies()))
