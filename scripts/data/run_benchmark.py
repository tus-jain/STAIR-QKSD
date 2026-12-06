import sys
from multiprocessing import Pool

import pandas as pd

from stair_qksd import benchmark as bm
from stair_qksd import systems
from stair_qksd.store import DATA, load_levels

FAMILIES = {"molecules": systems.benchmark_molecule, "spin_models": systems.spin_model}
_LEVELS = {}
MOLECULE_COLUMNS = [
    "key", "slot", "M", "n_c", "n_h", "p0", "x_best", "F_best", "rank_STAIR", "x_STAIR", "F_STAIR",
    "rank_first_gap", "x_first_gap", "rank_deepest_mark", "x_deepest_mark", "x_lowest_bound", "x_overlap_bound",
    "F_overlap_bound", "x_joint_exact", "F_joint_exact", "x_joint_lambda", "F_joint_lambda", "x_trace", "F_trace",
    "x_auto_tot1", "x_auto_tot3", "F_auto_tot3", "x_auto_tot5", "x_auto_ref1", "x_auto_ref3", "x_auto_ref5",
    "x_loading", "lowest_loading", "x_loading_S", "lowest_loading_S", "x_norm_largest", "x_norm_top5",
    "x_norm_above", "x_reference_largest", "x_reference_top5", "x_reference_above"]
SPIN_COLUMNS = [
    "key", "slot", "M", "n_c", "n_h", "x_best", "F_best", "rank_STAIR", "x_STAIR", "F_STAIR",
    "rank_first_gap", "x_first_gap", "rank_deepest_mark", "x_deepest_mark", "x_lowest_bound", "x_overlap_bound",
    "F_overlap_bound", "x_joint_exact", "F_joint_exact", "x_joint_lambda", "F_joint_lambda", "x_trace", "F_trace",
    "x_auto_tot3", "F_auto_tot3"]


def run_system(task):
    family, key = task
    if family not in _LEVELS:
        _LEVELS[family] = load_levels(DATA / family / "levels.npz")
    s = FAMILIES[family](key, _LEVELS[family][key])
    rows = []
    for c in bm.draw_calculations(key, s, family):
        rng = bm.noise_rng(bm.FAMILY[family], key, c["slot"])
        row = bm.evaluate(s, c["M"], c["n_c"], rng, extras=family == "molecules")
        rows.append({"key": key, "slot": c["slot"], **row})
    return rows


def main(family, workers=7):
    keys = sorted(load_levels(DATA / family / "levels.npz"))
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap(run_system, [(family, k) for k in keys], chunksize=4):
            rows += r
    out = DATA / "benchmark" / f"{family}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = MOLECULE_COLUMNS if family == "molecules" else SPIN_COLUMNS
    pd.DataFrame(rows)[columns].to_csv(out, index=False, float_format="%.17g")
    print(f"{out.name}: {len(rows)} calculations of {len(keys)} systems", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 7)
