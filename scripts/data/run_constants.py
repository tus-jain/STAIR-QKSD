import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from stair_qksd import benchmark as bm
from stair_qksd import comparators as cmp
from stair_qksd import stair, systems
from stair_qksd.measurement import Grader, folds, pencil, sample_batches
from stair_qksd.store import DATA, load_levels

KEY = 202611120101
MICRO_BATCHES = 300
B_VALUES = (10, 15, 25, 50, 100)
ALPHAS = (0.01, 0.02, 0.1, 0.2)
N_MOLECULES = 300
CALCULATIONS = 16
_LEVELS = {}


def molecule(key):
    if not _LEVELS:
        _LEVELS.update(load_levels(DATA / "molecules" / "levels.npz"))
    return systems.benchmark_molecule(key, _LEVELS[key])


def selected_keys():
    keys = np.asarray(sorted(load_levels(DATA / "molecules" / "levels.npz")), dtype=int)
    return np.sort(np.random.default_rng(KEY).choice(keys, size=N_MOLECULES, replace=False))


def calculations(key, s):
    allowed = bm.allowed_M(s)
    if not allowed:
        return []
    rng = np.random.default_rng(np.random.SeedSequence([KEY, key, 1]))
    out = []
    for slot in range(CALCULATIONS):
        N_c = max(MICRO_BATCHES, int(25.0 * 10.0 ** rng.uniform(3.0, 6.0) // MICRO_BATCHES) * MICRO_BATCHES)
        N_h = max(MICRO_BATCHES, int((s.neyman_ratio * N_c) // MICRO_BATCHES) * MICRO_BATCHES)
        out.append({"slot": slot, "M": int(rng.choice(allowed)), "N_c": N_c, "N_h": N_h})
    return out


def grade(s, ctx, rank, g):
    if not 1 <= rank <= ctx.M:
        return np.nan, np.nan
    e, c = stair.state(ctx, rank)
    if c is None or not np.isfinite(e):
        return np.nan, np.nan
    return float((e - s.ground_shifted) / s.target), g.fidelity(c)


def context(s, p, alpha):
    H_f, S_f = folds(p, s)
    return stair.context(p.H, p.S, H_f, S_f, level=alpha)


def run_key(key):
    s = molecule(key)
    rows = []
    for c in calculations(key, s):
        M, N_c, N_h = c["M"], c["N_c"], c["N_h"]
        rng = np.random.default_rng(np.random.SeedSequence([KEY, key, c["slot"], 2]))
        c_micro, h_micro = sample_batches(s, M, N_c // MICRO_BATCHES, N_h // MICRO_BATCHES, MICRO_BATCHES, rng)
        g = Grader(s, M)
        base = {"key": key, "slot": c["slot"], "M": M, "N_c": N_c, "N_h": N_h}

        def record(rule, setting, ctx, rank):
            x, F = grade(s, ctx, rank, g)
            rows.append({**base, "rule": rule, "setting": setting, "rank": rank, "x": x, "F": F})

        for B in B_VALUES:
            group = MICRO_BATCHES // B
            cb = c_micro.reshape(B, group, -1).mean(axis=1)
            hb = h_micro.reshape(B, group, -1).mean(axis=1)
            p = pencil(s, M, N_c // B, N_h // B, cb, hb)
            ctx = context(s, p, stair.LEVEL)
            record("STAIR", f"B={B}", ctx, stair.run(ctx)[0])
            if B == 25:
                p25, ctx25 = p, ctx
        for alpha in ALPHAS:
            ctx = context(s, p25, alpha)
            record("STAIR", f"alpha={alpha:g}", ctx, stair.run(ctx)[0])
        E, _ = stair.prefix_energies(ctx25)
        lam = ctx25.lam
        ranks = {"overlap_bound": cmp.overlap_bound_rank(p25), "joint_exact": cmp.joint_bound_rank(p25, s.lam, s.norm_H),
                 "joint_lambda": cmp.joint_bound_rank(p25, s.lam, s.lam), "trace": cmp.trace_rank(p25.S),
                 "auto_tot3": cmp.autothresholding_rank(E, lam, cmp.auto_start_rank(lam, N_c), M, s.E_ref, 3)}
        for rule, rank in ranks.items():
            record(rule, "", ctx25, rank)
        F = [grade(s, ctx25, r, g)[1] if lam[r - 1] > 0 else np.nan for r in range(1, M + 1)]
        fin = np.flatnonzero(np.isfinite(F))
        record("best", "", ctx25, int(fin[np.argmax(np.asarray(F)[fin])]) + 1 if fin.size else 0)
    return rows


def main(workers=7):
    with Pool(workers) as pool:
        rows = [r for rr in pool.map(run_key, [int(k) for k in selected_keys()]) for r in rr]
    (DATA / "constants").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows)[["key", "slot", "rule", "setting", "x", "F"]].to_csv(
        DATA / "constants" / "calculations.csv.gz", index=False, float_format="%.17g")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
