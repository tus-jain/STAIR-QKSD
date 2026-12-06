import math

import numpy as np

from . import comparators as cmp
from . import stair
from .linalg import hermitize, ordered_eigh

B = 25
UNIT_CIRCLE = 0.1
AMPLITUDE = 1e-2


def lags(s, M, n, rng):
    c, _ = s.exact_lags(M + 1)
    means = np.concatenate([c[1:].real, c[1:].imag])
    if np.max(np.abs(means)) > 1 + 1e-12:
        raise RuntimeError("a measured mean lies outside [-1, 1]")
    p = np.clip((1 + means) / 2, 0, 1)
    v = 2.0 * rng.binomial(n, np.broadcast_to(p, (B, 2 * M))) / n - 1.0
    cb = np.ones((B, M + 1), complex)
    cb[:, 1:] = v[:, :M] + 1j * v[:, M:]
    return cb


def _lag(c, L):
    pos = np.take(c, np.clip(L, 0, None), axis=-1)
    neg = np.conj(np.take(c, np.clip(-L, 0, None), axis=-1))
    return np.where(L >= 0, pos, neg)


def matrices(c, M):
    j = np.arange(M)[:, None]
    k = np.arange(M)[None, :]
    return _lag(c, k - j), _lag(c, k - j + 1)


def roots(lam, U, F, r, vectors=True):
    w = 1.0 / np.sqrt(lam[:r])
    Ur = U[:, :r]
    R = (Ur.conj().T @ F @ Ur) * np.outer(w, w)
    if not vectors:
        return np.linalg.eigvals(R), None
    mu, Y = np.linalg.eig(R)
    return mu, Ur @ (w[:, None] * Y)


def valid(mu, c, M):
    ok = np.zeros(len(mu), bool)
    idx = np.flatnonzero(np.abs(np.abs(mu) - 1) < UNIT_CIRCLE)
    if idx.size == 0:
        return ok
    a = np.abs(np.linalg.lstsq(mu[idx][None, :] ** np.arange(M)[:, None], c[:M], rcond=None)[0])
    if a.max() <= 0:
        return ok
    ok[idx] = a / a.max() > AMPLITUDE
    return ok


def pick(mu, c, M, s, window):
    cand = np.flatnonzero(valid(mu, c, M))
    if cand.size == 0:
        return None, np.nan
    E = s.E_ref - np.angle(mu[cand]) / s.tau
    lo, hi = window
    P = 2 * np.pi / s.tau
    img = E + np.ceil((lo - E) / P) * P
    inside = img <= hi
    if inside.any():
        j = int(np.argmin(np.where(inside, img, np.inf)))
        return int(cand[j]), float(img[j])
    d_hi, d_lo = img - hi, lo - (img - P)
    j = int(np.argmin(np.minimum(d_hi, d_lo)))
    return int(cand[j]), float(img[j] if d_hi[j] <= d_lo[j] else img[j] - P)


def wald2(x, cov, rel=1e-10):
    x, cov = np.asarray(x, float), np.asarray(cov, float)
    T2 = np.zeros(x.shape[0])
    ok = np.all(np.isfinite(cov.reshape(len(cov), -1)), axis=1) & np.all(np.isfinite(x), axis=1)
    if not ok.any():
        return T2
    w, V = np.linalg.eigh(cov[ok])
    proj = np.einsum("nij,ni->nj", V, x[ok])
    keep = w > rel * np.maximum(w[:, -1:], 1e-300)
    T2[ok] = np.sum(np.where(keep, proj ** 2 / np.where(keep, w, 1.0), 0.0), axis=1)
    return T2


def native(s, F, S, F_l, S_l, eps, window, grader, c):
    M = S.shape[0]
    P = 2 * np.pi / s.tau
    lam, U = ordered_eigh(S)
    out = {}
    rank = max(1, int(np.sum(lam > eps)))
    mu, C = roots(lam, U, F, rank)
    i, e = pick(mu, c, M, s, window)
    out["overlap_bound"] = (C[:, i] if i is not None else None, e, rank)
    rmax = int(np.sum(np.cumprod(lam > 0)))
    E = np.full(M, np.nan)
    mut = np.full(M, np.nan, complex)
    vectors = [None] * M
    lam_b = np.empty((B, M))
    U_b = []
    for b in range(B):
        lb, Ub = ordered_eigh(S_l[b])
        lam_b[b] = lb
        U_b.append(Ub)
    E_b = np.full((B, M), np.nan)
    mu_b = np.full((B, M), np.nan, complex)
    best = (None, np.nan, 0, -1.0)
    for r in range(1, rmax + 1):
        mu, C = roots(lam, U, F, r)
        i, e = pick(mu, c, M, s, window)
        if i is None:
            continue
        E[r - 1], mut[r - 1], vectors[r - 1] = e, mu[i], C[:, i]
        f = grader.fidelity(C[:, i])
        if np.isfinite(f) and f > best[3]:
            best = (C[:, i], e, r, f)
        for b in range(B):
            if lam_b[b, r - 1] <= 0:
                continue
            mb, _ = roots(lam_b[b], U_b[b], F_l[b], r, vectors=False)
            e0 = s.E_ref - np.angle(mb) / s.tau
            img = e0 + np.round((e - e0) / P) * P
            j = int(np.argmin(np.abs(img - e)))
            E_b[b, r - 1], mu_b[b, r - 1] = img[j], mb[j]
    out["best"] = best[:3]
    KF = np.diag(U.conj().T @ F @ U)
    KF_b = np.array([np.diag(U_b[b].conj().T @ F_l[b] @ U_b[b]) for b in range(B)])
    chi = float(-2.0 * math.log(stair.LEVEL / max(M - 1, 1)))
    z = stair.z_margin(M)
    have = np.flatnonzero(np.isfinite(E))
    start = int(have[0]) + 1 if have.size else 1
    path = [start]
    f = (B - 1) / B
    for q in range(start + 1, rmax + 1):
        d = KF[q - 1] - mut[q - 2] * lam[q - 1]
        db = KF_b[:, q - 1] - mu_b[:, q - 2] * lam_b[:, q - 1]
        if not np.all(np.isfinite(db)):
            continue
        xr, xi = db.real - db.real.mean(), db.imag - db.imag.mean()
        cov = f * np.array([[np.sum(xr * xr), np.sum(xr * xi)], [np.sum(xr * xi), np.sum(xi * xi)]])
        if wald2(np.array([[d.real, d.imag]]), cov[None])[0] > chi:
            path.append(q)
    p = 0
    while True:
        nxt = None
        for k in range(p + 1, len(path)):
            a, bq = path[p], path[k]
            D = E[a - 1] - E[bq - 1]
            Db = E_b[:, a - 1] - E_b[:, bq - 1]
            if not (np.isfinite(D) and np.all(np.isfinite(Db))):
                continue
            Dc, sD = B * D - (B - 1) * float(np.mean(Db)), stair.jackknife_sd(Db)
            if abs(Dc) - z * sD > 0:
                nxt = k
                break
            if k == p + 1 and sD <= stair.jackknife_sd(E_b[:, a - 1]):
                nxt = k
                break
        if nxt is None:
            break
        p = nxt
    r = path[p]
    out["STAIR"] = (vectors[r - 1], E[r - 1], r)
    return out


def evaluate(s, M, n_u, rng, grader):
    cb = lags(s, M, n_u, rng)
    ca = cb.mean(axis=0)
    cl = (B * ca[None, :] - cb) / (B - 1)
    S, F = matrices(ca, M)
    S_l, F_l = matrices(cl, M)
    S = hermitize(S)
    S_l = np.array([hermitize(x) for x in S_l])
    eps = cmp.overlap_bound_epsilon(M, 2 * (M - 1) * B * n_u)
    window = (s.E_ref - math.pi / s.tau, s.E_ref + math.pi / s.tau)
    res = native(s, F, S, F_l, S_l, eps, window, grader, ca)
    row = {"n_u": n_u}
    for m, (c, e, rank) in res.items():
        row[f"rank_{m}"] = rank
        row[f"x_{m}"] = (e - s.E0) / s.target if np.isfinite(e) else np.nan
        row[f"F_{m}"] = grader.fidelity(c) if c is not None else np.nan
    return row
