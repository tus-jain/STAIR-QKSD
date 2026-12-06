import json

from stair_qksd import benchmark as bm
from stair_qksd import comparators as cmp
from stair_qksd import stair, systems
from stair_qksd.measurement import Grader
from stair_qksd.store import DATA, load_levels

KEY, SLOT, M, N_C, EXTRA = 313, 14, 7, 894425, 7


def main():
    s = systems.benchmark_molecule(KEY, load_levels(DATA / "molecules" / "levels.npz")[KEY])
    p = bm.measure(s, M, N_C, bm.noise_rng(bm.FAMILY["molecules"], KEY, SLOT, EXTRA))
    ctx = bm.stair_context(p, s)
    rank, info = stair.run(ctx)
    g = Grader(s, M)
    n = int(sum(ctx.lam > 0))
    out = {"formula": "H4", "M": M, "n_c": N_C, "lam": ctx.lam.tolist(),
           "rank_overlap_bound": cmp.overlap_bound_rank(p), "rank_STAIR": int(rank),
           "marked": [int(q) for q in info["path"][1:]], "moves": info["moves"],
           "x": [float((info["E"][r] - s.ground_shifted) / s.target) for r in range(n)],
           "x_err": [stair.jackknife_sd(info["E_b"][:, r]) / s.target for r in range(n)],
           "I": [100 * (1 - g.fidelity(stair.state(ctx, r)[1])) for r in range(1, n + 1)]}
    (DATA / "overview").mkdir(parents=True, exist_ok=True)
    (DATA / "overview" / "example.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
