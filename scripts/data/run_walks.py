import json
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from stair_qksd import benchmark as bm
from stair_qksd import stair, systems
from stair_qksd.store import DATA, load_levels

KEY, M, N_C, CALCULATIONS, FAMILY_ID = 11279, 64, 10**4, 3000, 5
_LEVELS = {}


def levels(family):
    if family not in _LEVELS:
        _LEVELS[family] = load_levels(DATA / family / "levels.npz")
    return _LEVELS[family]


def molecule(key):
    return systems.benchmark_molecule(key, levels("molecules")[key])


def fixed_job(j):
    s = molecule(KEY)
    seed = zlib.crc32(f"mol:{KEY}".encode())
    return {"calculation": j, **bm.evaluate(s, M, N_C, bm.noise_rng(FAMILY_ID, seed, M * 10**7 + N_C, j))}


def walk(family, key, slot):
    make = systems.benchmark_molecule if family == "molecules" else systems.spin_model
    s = make(key, levels(family)[key])
    c = [c for c in bm.draw_calculations(key, s, family) if c["slot"] == slot][0]
    p = bm.measure(s, c["M"], c["n_c"], bm.noise_rng(bm.FAMILY[family], key, slot))
    ctx = bm.stair_context(p, s)
    rank, info = stair.run(ctx)
    x = []
    for r in range(1, int(np.sum(ctx.lam > 0)) + 1):
        e, v = stair.state(ctx, r)
        x.append((e - s.ground_shifted) / s.target if v is not None and np.isfinite(e) else np.nan)
    return {"family": family, "key": int(key), "slot": int(slot), "M": int(c["M"]), "n_c": int(c["n_c"]),
            "marked": [int(q) for q in info["path"][1:]], "moves": info["moves"],
            "refused": [int(q) for q in info["refused"]], "rank_STAIR": int(rank),
            "rank_first_gap": int(stair.first_gap(info["marks"])), "rank_deepest_mark": int(info["path"][-1]),
            "x": x}


def examples():
    def kept(family):
        d = pd.read_csv(DATA / "benchmark" / f"{family}.csv.gz", low_memory=False)
        return d[d.x_best.abs() <= 1].sort_values(["M", "key", "slot"], kind="stable")
    mol, spin = kept("molecules"), kept("spin_models")
    cands = {"c": mol[(mol.x_STAIR.abs() <= 1) & (mol.x_deepest_mark.abs() > 10) & (mol.rank_STAIR < mol.rank_deepest_mark)
                      & (mol.rank_STAIR >= 3)],
             "d": spin[(spin.x_STAIR.abs() <= 1) & (spin.x_first_gap.abs() > 1) & (spin.rank_STAIR > spin.rank_first_gap)]}
    out = {}
    for tag, cd in cands.items():
        family = "molecules" if tag == "c" else "spin_models"
        for row in cd.itertuples():
            a = walk(family, row.key, row.slot)
            x = a["x"]
            ok = abs(x[a["rank_STAIR"] - 1]) <= 1
            if tag == "c":
                ok = ok and len(a["moves"]) >= 2 and bool(a["refused"]) and abs(x[a["rank_deepest_mark"] - 1]) > 10
            else:
                ok = ok and any(m[2] == "jump" for m in a["moves"]) and abs(x[a["rank_first_gap"] - 1]) > 1
            if ok:
                out[tag] = a
                break
    return out


def main(workers=7):
    (DATA / "walks").mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        rows = pool.map(fixed_job, range(CALCULATIONS), chunksize=25)
    columns = ["M", "n_c", "x_best", "F_best", "x_STAIR", "F_STAIR", "x_first_gap", "F_first_gap",
               "x_deepest_mark", "F_deepest_mark"]
    pd.DataFrame(rows)[columns].to_csv(DATA / "walks" / "nh3.csv.gz", index=False, float_format="%.6g")
    picked = examples()
    fields = ("key", "M", "marked", "moves", "refused", "rank_STAIR", "rank_first_gap", "rank_deepest_mark", "x")
    stored = {tag: {name: item[name] for name in fields} for tag, item in picked.items()}
    (DATA / "walks" / "examples.json").write_text(json.dumps(stored, indent=1))


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
