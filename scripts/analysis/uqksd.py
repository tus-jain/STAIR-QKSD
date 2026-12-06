import numpy as np
import pandas as pd

from stair_qksd.store import DATA


def main():
    u = pd.read_csv(DATA / "uqksd" / "molecules.csv.gz")
    q = pd.read_csv(DATA / "benchmark" / "molecules.csv.gz", usecols=["key", "slot", "x_best"])
    d = u.merge(q.rename(columns={"x_best": "x_best_qksd"}), on=["key", "slot"])
    k = d[d.x_best_qksd.abs() <= 1]
    print(f"UQKSD calculations {len(u):,}, kept {len(k):,}")
    for m in ("STAIR", "overlap_bound", "best"):
        for name, g in (("kept", k), ("all", d)):
            a = g[f"x_{m}"].abs().fillna(np.inf)
            print(f"{m}, {name}: success {100*np.mean(a <= 1):.1f}%, |x|>10 {int(np.sum(a > 10))}, "
                  f"|x|>100 {int(np.sum(a > 100))}, x<-1 {int(np.sum(g[f'x_{m}'] < -1))}")


if __name__ == "__main__":
    main()
