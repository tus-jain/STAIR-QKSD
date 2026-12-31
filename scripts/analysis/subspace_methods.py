import numpy as np
import pandas as pd

from stair_qksd.store import DATA

METHODS = [("qlanczos", "QLanczos"), ("qse", "QSE"), ("noqe", "NOQE")]
RULES = [("published", "Published rule"), ("trace", "Trace criterion"), ("overlap_bound", "Overlap-bound cutoff"),
         ("auto", "AutoThresholding"), ("STAIR", "STAIR"), ("best", "Best achievable rank")]


def stats(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return (100 * np.mean(ok & (np.abs(x) <= 1)), 100 * np.mean(ok & (np.abs(x) > 100)),
            100 * np.mean(ok & (x < -1)), 1.6 * np.nanmedian(np.abs(x)))


def main():
    for method, label in METHODS:
        d = pd.read_csv(DATA / "subspace_methods" / f"{method}.csv.gz")
        k = d[d.x_best.abs() <= 1]
        systems = k.system.nunique() if method == "qlanczos" else k.groupby(["system", "setting"]).ngroups
        print(f"{label}: {len(k)} of {len(d)} calculations kept, {systems} systems, M = {k.M.min()}-{k.M.max()}")
        for r, name in RULES:
            if method == "qse" and r == "trace":
                continue
            s, c, low, med = stats(k[f"x_{r}"])
            print(f"  {name:21s} success {s:5.1f}%  above 100x {c:6.2f}%  false low {low:6.2f}%  median |e| {med:8.2f} mHa")
        ratio = stats(k.x_STAIR)[0] / stats(k.x_published)[0]
        print(f"  STAIR reaches chemical accuracy {ratio:.2f} times as often as the published rule")
        for n, g in k.groupby("n"):
            st, ob, tr = stats(g.x_STAIR), stats(g.x_overlap_bound), stats(g.x_trace)
            print(f"  n = {n:.0e}: {len(g)} kept, STAIR success {st[0]:.1f}% false low {st[2]:.1f}%, "
                  f"overlap-bound false low {ob[2]:.1f}%, trace false low {tr[2]:.1f}%")


if __name__ == "__main__":
    main()
