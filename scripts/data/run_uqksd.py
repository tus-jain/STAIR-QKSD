import sys
from multiprocessing import Pool

import pandas as pd

from stair_qksd import benchmark as bm
from stair_qksd import systems, uqksd
from stair_qksd.measurement import Grader
from stair_qksd.store import DATA, load_levels

CALCULATIONS = 2
EXTRA = 11
_LEVELS = {}


def run_key(key):
    if not _LEVELS:
        _LEVELS.update(load_levels(DATA / "molecules" / "levels.npz"))
    s = systems.benchmark_molecule(key, _LEVELS[key])
    rows = []
    for c in bm.draw_calculations(key, s, "molecules")[:CALCULATIONS]:
        M, n_c = c["M"], c["n_c"]
        shots = bm.BATCHES * (2 * (M - 1) * n_c + (2 * M - 1) * bm.n_h_for(s, n_c))
        rng = bm.noise_rng(bm.FAMILY["molecules"], key, c["slot"], EXTRA)
        row = uqksd.evaluate(s, M, shots // (2 * M * uqksd.B), rng, Grader(s, M))
        rows.append({"key": key, "slot": c["slot"], "M": M, "n_c": n_c, **row})
    return rows


def main(workers=7):
    keys = sorted(load_levels(DATA / "molecules" / "levels.npz"))
    with Pool(workers) as pool:
        rows = [r for rr in pool.imap(run_key, keys, chunksize=4) for r in rr]
    (DATA / "uqksd").mkdir(parents=True, exist_ok=True)
    columns = ["key", "slot", "x_overlap_bound", "x_best", "x_STAIR"]
    pd.DataFrame(rows)[columns].to_csv(DATA / "uqksd" / "molecules.csv.gz", index=False, float_format="%.6g")
    print(f"{len(rows)} calculations", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
