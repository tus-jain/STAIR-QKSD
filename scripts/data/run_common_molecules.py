import json
import math
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from stair_qksd import benchmark as bm
from stair_qksd.systems import from_levels
from stair_qksd.store import DATA

FAMILY_ID = 7
STAGE = 2
CALCULATIONS = 1000
_SYSTEMS = {}


def system(key):
    if not _SYSTEMS:
        for k, d in json.loads((DATA / "common_molecules" / "systems.json").read_text()).items():
            v = np.asarray(d["values"])
            _SYSTEMS[k] = (from_levels(k, v, d["weights"], d["e_ref"], d["alpha_i"], d["lam"], float(np.max(np.abs(v)))), d)
    return _SYSTEMS[key]


def job(args):
    key, slot = args
    s, d = system(key)
    M, n_c = d["M"], d["n_c"]
    extra = STAGE * 1_000_000 + M * 10_000 + int(round(math.log10(n_c))) * 1000
    row = bm.evaluate(s, M, n_c, bm.noise_rng(FAMILY_ID, d["seed"], slot, extra=extra))
    return {"key": key, "slot": slot, **row}


def main(workers=7):
    keys = json.loads((DATA / "common_molecules" / "systems.json").read_text())
    jobs = [(k, j) for k in keys for j in range(CALCULATIONS)]
    with Pool(workers) as pool:
        rows = pool.map(job, jobs, chunksize=8)
    columns = ["key", "x_best", "x_STAIR", "x_overlap_bound", "x_joint_exact", "x_joint_lambda", "x_trace", "x_auto_tot3"]
    pd.DataFrame(rows)[columns].to_csv(DATA / "common_molecules" / "calculations.csv.gz", index=False, float_format="%.17g")
    print(f"{len(rows)} calculations", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
