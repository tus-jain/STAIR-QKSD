import numpy as np

from . import comparators as cmp
from . import stair
from .linalg import hermitize
from .measurement import Grader, folds, pencil, sample_batches

KEY_CELLS = 202611100001
KEY_NOISE = 202611100002
FAMILY = {"molecules": 1, "spin_models": 2}
M_GRID = (8, 12, 16, 24, 32, 48, 64)
LOG_NC = (3.0, 6.0)
BATCHES = 25
NEYMAN_CAP = 40.0
CALCULATIONS_PER_SYSTEM = 32
AUTO_SETTINGS = [(frame, r) for frame in ("tot", "ref") for r in (1, 3, 5)]


def n_h_for(s, n_c):
    return max(1, int(round(min(s.neyman_ratio, NEYMAN_CAP) * n_c)))


def noiseless_best_x(s, M):
    g = Grader(s, M)
    lam, U = np.linalg.eigh(g.S)
    lam, U = lam[::-1], U[:, ::-1]
    errors = []
    for r in range(1, M + 1):
        if lam[r - 1] <= 0.0:
            break
        W = U[:, :r] / np.sqrt(lam[:r])[None, :]
        _, Y = np.linalg.eigh(hermitize(W.conj().T @ g.H @ W))
        errors.append(g.exact_error(W @ Y[:, 0]))
    return float(np.min(errors) / s.target) if errors else np.inf


def allowed_M(s):
    return [M for M in M_GRID if noiseless_best_x(s, M) <= 1.0]


def draw_calculations(key, s, family, n=CALCULATIONS_PER_SYSTEM):
    ok = allowed_M(s)
    if not ok:
        return []
    rng = np.random.default_rng(np.random.SeedSequence([KEY_CELLS, FAMILY[family], int(key)]))
    out = []
    for slot in range(n):
        n_c = int(round(10 ** rng.uniform(*LOG_NC)))
        out.append({"slot": slot, "M": int(rng.choice(ok)), "n_c": n_c})
    return out


def noise_rng(family_id, key, slot, extra=0):
    return np.random.default_rng(np.random.SeedSequence([KEY_NOISE, family_id, int(key), int(slot), int(extra)]))


def measure(s, M, n_c, rng, B=BATCHES):
    n_h = n_h_for(s, n_c)
    c_b, h_b = sample_batches(s, M, n_c, n_h, B, rng)
    return pencil(s, M, n_c, n_h, c_b, h_b)


def stair_context(p, s):
    H_f, S_f = folds(p, s)
    return stair.context(p.H, p.S, H_f, S_f)


def evaluate(s, M, n_c, rng, extras=False, grader=None):
    p = measure(s, M, n_c, rng)
    g = Grader(s, M) if grader is None else grader
    ctx = stair_context(p, s)
    d, sd = stair.contrasts(ctx)
    m = stair.marks(ctx, d, sd)
    E, E_b = stair.prefix_energies(ctx)
    lam = ctx.lam

    x = np.full(M, np.nan)
    F = np.full(M, np.nan)
    for r in range(1, M + 1):
        if lam[r - 1] <= 0:
            break
        e, c = stair.state(ctx, r)
        if c is None or not np.isfinite(e):
            continue
        x[r - 1] = (e - s.ground_shifted) / s.target
        F[r - 1] = g.fidelity(c)
    E_rank = x * s.target + s.ground_shifted

    ranks = {}
    fin = np.flatnonzero(np.isfinite(F))
    ranks["best"] = int(fin[np.argmax(F[fin])]) + 1 if fin.size else 0
    ranks["STAIR"] = stair.descent(ctx, m, E, E_b)[0]
    ranks["first_gap"] = stair.first_gap(m)
    ranks["deepest_mark"] = ([1] + [q for q in range(2, M + 1) if m[q - 1]])[-1]
    ranks["lowest_bound"] = stair.lowest_bound(ctx, E, E_b)
    ranks["overlap_bound"] = cmp.overlap_bound_rank(p)
    ranks["joint_exact"] = cmp.joint_bound_rank(p, s.lam, s.norm_H)
    ranks["joint_lambda"] = cmp.joint_bound_rank(p, s.lam, s.lam)
    ranks["trace"] = cmp.trace_rank(p.S)
    k0 = cmp.auto_start_rank(lam, p.N)
    for frame, r in AUTO_SETTINGS:
        ranks[f"auto_{frame}{r}"] = cmp.autothresholding_rank(E_rank, lam, k0, M, s.E_ref if frame == "tot" else 0.0, r)

    row = {"M": M, "n_c": int(n_c), "n_h": p.n_h, "p0": s.ground_overlap}
    for rule, k in ranks.items():
        ok = 1 <= k <= M and np.isfinite(x[k - 1])
        row[f"rank_{rule}"] = k
        row[f"x_{rule}"] = x[k - 1] if ok else np.nan
        row[f"F_{rule}"] = F[k - 1] if ok else np.nan
    if not extras:
        return row

    H, S = hermitize(p.H), hermitize(p.S)

    def grade(name, c):
        row[f"x_{name}"] = (cmp.rayleigh_quotient(H, S, c) - s.ground_shifted) / s.target if c is not None else np.nan
        row[f"F_{name}"] = g.fidelity(c) if c is not None else np.nan

    r_H, r_S = cmp.loading_radii(p, s.lam, s.alpha_I, s.E_ref)
    c, value = cmp.diagonal_loading(p.H, p.S, r_H, r_S)
    grade("loading", c)
    row["lowest_loading"] = (value - s.ground_shifted) / s.target if c is not None else np.nan
    c, value = cmp.diagonal_loading(p.H, p.S, 0.0, r_S)
    grade("loading_S", c)
    row["lowest_loading_S"] = (value - s.ground_shifted) / s.target if c is not None else np.nan
    for name, c in cmp.eigenvector_heuristics(H, S).items():
        grade(name, c)
    return row
