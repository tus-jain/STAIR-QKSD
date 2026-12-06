import sys
from multiprocessing import Pool

import pandas as pd

from stair_qksd.spin_models import make
from stair_qksd.store import DATA, save_levels

N_DRAWN = 2000


def main(n=N_DRAWN, workers=4):
    got = {}
    with Pool(workers) as pool:
        for res in pool.imap_unordered(make, range(n), chunksize=2):
            if res is not None:
                got[res[0]["key"]] = res
    (DATA / "spin_models").mkdir(parents=True, exist_ok=True)
    save_levels(DATA / "spin_models" / "levels.npz",
                {k: {"values": out["values"], "weights": out["weights"], "e_ref": out["e_ref"],
                     "alpha_i": out["alpha_i"], "lam": out["lam"], "norm_H": out["sector_norm"]}
                 for k, (info, out) in got.items()})
    catalog = pd.DataFrame([{**info, "p0": out["p0"], "levels": out["n_reach"], "sector_dim": out["sector_dim"],
                             "lam": out["lam"], "W": float(out["values"][-1] - out["values"][0])}
                            for info, out in got.values()]).sort_values("key")
    catalog = catalog[["key", "family", "geometry", "n_qubits", "lam", "W"]]
    catalog.to_csv(DATA / "spin_models" / "catalog.csv", index=False, float_format="%.10g")
    print(f"{len(got)} of {n} systems kept", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
