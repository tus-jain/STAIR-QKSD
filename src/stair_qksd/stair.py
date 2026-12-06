from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.stats import t as student_t

from .linalg import hermitize, ordered_eigh

LEVEL = 0.05


def z_margin(M, level=LEVEL, B=None):
    q = 1.0 - level / (2.0 * max(int(M - 1), 1))
    if B is None:
        return float(NormalDist().inv_cdf(q))
    return float(student_t.ppf(q, df=B - 1))


@dataclass
class Context:
    M: int
    B: int
    lam: np.ndarray
    U: np.ndarray
    K: np.ndarray
    lam_b: np.ndarray
    K_b: np.ndarray
    z_M: float


def context(H, S, H_folds, S_folds, level=LEVEL):
    H, S = hermitize(H), hermitize(S)
    M, B = H.shape[0], H_folds.shape[0]
    lam, U = ordered_eigh(S)
    K = hermitize(U.conj().T @ H @ U)
    lam_b = np.empty((B, M))
    K_b = np.empty((B, M, M), dtype=complex)
    for b in range(B):
        lb, Ub = ordered_eigh(S_folds[b])
        o = np.einsum("iq,iq->q", U.conj(), Ub)
        Ub = Ub * np.where(np.abs(o) > 0, np.conj(o) / np.maximum(np.abs(o), 1e-300), 1.0)[None, :]
        lam_b[b] = lb
        K_b[b] = hermitize(Ub.conj().T @ H_folds[b] @ Ub)
    return Context(M, B, lam, U, K, lam_b, K_b, z_margin(M, level))


def subspace_energy(lam, K, r):
    idx = np.arange(r)
    if r == 0 or np.any(lam[idx] <= 0.0):
        return np.nan, None
    w = 1.0 / np.sqrt(lam[idx])
    mu, Y = np.linalg.eigh(hermitize(K[np.ix_(idx, idx)] * np.outer(w, w)))
    y = w * Y[:, 0]
    k = int(np.argmax(np.abs(y)))
    return float(mu[0]), y * (np.conj(y[k]) / abs(y[k]))


def fold_energies(ctx, r):
    idx = np.arange(r)
    lb = ctx.lam_b[:, idx]
    ok = np.all(lb > 0.0, axis=1)
    w = 1.0 / np.sqrt(np.where(lb > 0.0, lb, 1.0))
    mu, _ = np.linalg.eigh(ctx.K_b[:, idx][:, :, idx] * (w[:, :, None] * w[:, None, :]))
    return np.where(ok, mu[:, 0], np.nan)


def state(ctx, r):
    E, y = subspace_energy(ctx.lam, ctx.K, r)
    if y is None:
        return np.nan, None
    return E, ctx.U[:, :r] @ y


def prefix_energies(ctx):
    E = np.full(ctx.M, np.nan)
    E_b = np.full((ctx.B, ctx.M), np.nan)
    for r in range(1, ctx.M + 1):
        if ctx.lam[r - 1] <= 0.0:
            break
        E[r - 1] = subspace_energy(ctx.lam, ctx.K, r)[0]
        E_b[:, r - 1] = fold_energies(ctx, r)
    return E, E_b


def jackknife_sd(v):
    v = np.asarray(v, float)
    if not np.all(np.isfinite(v)):
        return np.inf
    B = v.size
    return float(np.sqrt((B - 1) / B * np.sum((v - v.mean()) ** 2)))


def contrasts(ctx):
    M, B = ctx.M, ctx.B
    d = np.full(M, np.nan)
    s = np.full(M, np.inf)
    diag_K_b = np.real(np.einsum("bii->bi", ctx.K_b))
    for q in range(2, M + 1):
        if ctx.lam[q - 1] <= 0.0:
            break
        E = subspace_energy(ctx.lam, ctx.K, q - 1)[0]
        d[q - 1] = np.real(ctx.K[q - 1, q - 1]) - E * ctx.lam[q - 1]
        d_b = diag_K_b[:, [q - 1]] - fold_energies(ctx, q - 1)[:, None] * ctx.lam_b[:, [q - 1]]
        sd = np.sqrt((B - 1) / B * np.sum(np.abs(d_b - d_b.mean(axis=0)) ** 2, axis=0))
        s[q - 1] = np.where(~np.all(np.isfinite(d_b), axis=0), np.inf, sd)[0]
    return d, s


def marks(ctx, d, s):
    ok = np.isfinite(np.abs(d)) & np.isfinite(np.abs(s))
    m = ok & (ctx.lam > 0.0) & (np.abs(d) > ctx.z_M * s)
    m[0] = False
    return m


def first_gap(m):
    c = 1
    for q in range(2, len(m) + 1):
        if not m[q - 1]:
            break
        c = q
    return c


def lowest_bound(ctx, E, E_b):
    # The rank with the lowest energy plus z_M times its jackknife error (Appendix A).
    s = np.array([jackknife_sd(E_b[:, r]) for r in range(ctx.M)])
    u = E + ctx.z_M * s
    u = np.where(np.isfinite(u), u, np.inf)
    return int(np.argmin(u)) + 1 if np.isfinite(u).any() else 1


def _drop(E, E_b, B, a, b):
    D = E[a - 1] - E[b - 1]
    Db = E_b[:, a - 1] - E_b[:, b - 1]
    if not (np.isfinite(D) and np.all(np.isfinite(Db))):
        return np.nan, np.inf
    return B * D - (B - 1) * float(np.mean(Db)), jackknife_sd(Db)


def descent(ctx, m, E, E_b):
    path = [1] + [q for q in range(2, ctx.M + 1) if m[q - 1]]
    z, B = ctx.z_M, ctx.B
    p, moves, refused = 0, [], []
    while True:
        nxt = None
        for k in range(p + 1, len(path)):
            D, sD = _drop(E, E_b, B, path[p], path[k])
            if not np.isfinite(D):
                continue
            if D - z * sD > 0:
                nxt, kind = k, ("resolved" if k == p + 1 else "jump")
                break
            if k == p + 1 and sD <= jackknife_sd(E_b[:, path[p] - 1]):
                nxt, kind = k, "quiet"
                break
            if k == p + 1:
                refused.append(path[k])
        if nxt is None:
            break
        moves.append((path[p], path[nxt], kind))
        p = nxt
    return path[p], path, moves, refused


def run(ctx):
    d, s = contrasts(ctx)
    m = marks(ctx, d, s)
    E, E_b = prefix_energies(ctx)
    rank, path, moves, refused = descent(ctx, m, E, E_b)
    return rank, {"d": d, "s": s, "marks": m, "E": E, "E_b": E_b, "path": path, "moves": moves, "refused": refused}
