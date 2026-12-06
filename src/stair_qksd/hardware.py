import json
import math

import numpy as np

from . import comparators as cmp
from . import stair
from .linalg import ordered_eigh
from .store import DATA

NOISE = (1.0, 1.5, 3.0)
LAGS = range(1, 10)
M = 10
B = 25
TWIRLS = 300
SHOTS_PER_TWIRL = 500
N = TWIRLS * SHOTS_PER_TWIRL
SEED = 20261112
PARTITIONS = 100


def load_inputs():
    item = json.loads((DATA / "hardware" / "inputs.json").read_text())
    for name in ("H_meas_coeffs", "S_meas_coeffs", "pauli_coeffs"):
        item[name] = np.asarray(item[name][0], float) + 1j * np.asarray(item[name][1], float)
    with np.load(DATA / "hardware" / "twirls.npz", allow_pickle=False) as z:
        raw = {(lag, noise): z[f"lag{lag}_noise{noise:g}".replace(".", "p")] for lag in LAGS for noise in NOISE}
    with np.load(DATA / "hardware" / "matrices.npz", allow_pickle=False) as z:
        matrices = {name: z[name] for name in z.files}
    return item, raw, matrices


def toeplitz_from_first_row(row):
    row = np.asarray(row, dtype=complex)
    m = len(row)
    out = np.empty((m, m), dtype=complex)
    for i in range(m):
        for j in range(m):
            out[i, j] = row[j - i] if j >= i else np.conj(row[i - j])
    return out


def assemble(item, per_lag):
    phase = np.exp(-1j * item["z_coefficient_sum"] * np.arange(1, 10) * item["dt"] / 2.0)
    h_row, s_row = [item["H00"]], [1.0]
    nh = len(item["H_meas_labels"])
    for lag, vals in enumerate(per_lag):
        h_row.append(phase[lag] * np.dot(item["H_meas_coeffs"], vals[:nh]))
        s_row.append(phase[lag] * np.dot(item["S_meas_coeffs"], vals[nh:]))
    return toeplitz_from_first_row(h_row), toeplitz_from_first_row(s_row)


def _extrapolate_many(x, y, error):
    w = 1.0 / error ** 2
    s0, s1, s2 = np.sum(w, 1), np.sum(w * x, 1), np.sum(w * x * x, 1)
    t0, t1 = np.sum(w * y, 1), np.sum(w * x * y, 1)
    det_lin = s0 * s2 - s1 * s1
    slope = (s0 * t1 - s1 * t0) / det_lin
    val_lin = (s2 * t0 - s1 * t1) / det_lin
    chi_lin = np.sum(((y - (slope[:, None] * x + val_lin[:, None])) / error) ** 2, 1)
    a, b = np.ones(len(y)), np.zeros(len(y))
    for _ in range(60):
        ex = np.exp(np.clip(-b[:, None] * x, -80, 80))
        res, ja, jb = y - a[:, None] * ex, ex, -a[:, None] * x * ex
        aa, ab, bb = np.sum(w * ja * ja, 1), np.sum(w * ja * jb, 1), np.sum(w * jb * jb, 1)
        ga, gb = np.sum(w * ja * res, 1), np.sum(w * jb * res, 1)
        damping = 1e-10 * np.maximum(aa + bb, 1.0)
        aa_d, bb_d = aa + damping, bb + damping
        det = aa_d * bb_d - ab * ab
        da, db = (bb_d * ga - ab * gb) / det, (aa_d * gb - ab * ga) / det
        scale = np.maximum(1.0, np.maximum(np.abs(da) / 10.0, np.abs(db) / 10.0))
        a += da / scale
        b = np.clip(b + db / scale, -100, 100)
        if max(float(np.nanmax(np.abs(da / scale))), float(np.nanmax(np.abs(db / scale)))) < 1e-11:
            break
    ex = np.exp(np.clip(-b[:, None] * x, -80, 80))
    res, ja, jb = y - a[:, None] * ex, ex, -a[:, None] * x * ex
    aa, ab, bb = np.sum(w * ja * ja, 1), np.sum(w * ja * jb, 1), np.sum(w * jb * jb, 1)
    err_exp = np.sqrt(bb / (aa * bb - ab * ab))
    chi_exp = np.sum((res / error) ** 2, 1)
    lin_ok = np.isfinite(val_lin) & (np.abs(val_lin) <= 1)
    exp_ok = np.isfinite(a) & (np.abs(a) <= 1)
    linear = lin_ok & (~exp_ok | (chi_lin < chi_exp) | ((a != 0) & (np.abs(err_exp / a) > 1)))
    out = np.where(linear, val_lin, a)
    out = np.where(~lin_ok & exp_ok, a, out)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("non-finite extrapolation")
    return out


def _lin_fun(x, a, b):
    return a * x + b


def _exp_fun(x, a, b):
    return a * np.exp(-b * x)


def extrapolate(x, y, error, maxfev=10000000):
    # The extrapolation of Yoshioka et al. (bootstrap_postprocessing.ipynb, cell 12): linear and
    # exponential fits with scipy's curve_fit at its default starting point, and the same choice
    # between them. The fallbacks are used only if a fit raises an exception.
    from scipy.optimize import curve_fit

    x, y = np.asarray(x, float), np.asarray(y, float)
    error = np.maximum(np.asarray(error, float), 1e-12)
    lin_failed = exp_failed = False
    try:
        p_lin, _ = curve_fit(_lin_fun, x, y, sigma=error, absolute_sigma=True, maxfev=maxfev)
        val_lin = p_lin[-1]
        chi_lin = float(np.sum(((y - _lin_fun(x, *p_lin)) / error) ** 2))
    except Exception:
        lin_failed = True
        val_lin = chi_lin = np.nan
    try:
        p_exp, c_exp = curve_fit(_exp_fun, x, y, sigma=error, absolute_sigma=True, maxfev=maxfev)
        val_exp, err_exp = p_exp[0], math.sqrt(np.diag(c_exp)[0])
        chi_exp = float(np.sum(((y - p_exp[0] * np.exp(-p_exp[1] * x)) / error) ** 2))
    except Exception:
        exp_failed = True
        val_exp = err_exp = chi_exp = np.nan
    lin_ok = not lin_failed and abs(val_lin) <= 1
    exp_ok = not exp_failed and abs(val_exp) <= 1
    if lin_ok and exp_ok:
        if chi_lin < chi_exp or (val_exp != 0 and abs(err_exp / val_exp) > 1):
            return float(val_lin)
        return float(val_exp)
    if lin_ok:
        return float(val_lin)
    if not exp_failed:
        return float(val_exp)
    return float(_extrapolate_many(x, y[None, :], error[None, :])[0])


def zero_noise_matrices(item, raw, indices):
    noises = np.asarray(NOISE, float)
    per_lag = []
    for lag in LAGS:
        means = np.stack([raw[(lag, noise)][indices].mean(0) for noise in NOISE])
        errors = np.stack([raw[(lag, noise)][indices].std(0, ddof=0) / math.sqrt(len(indices)) for noise in NOISE])
        per_lag.append(np.asarray([extrapolate(noises, means[:, j], errors[:, j]) for j in range(means.shape[1])]))
    return assemble(item, per_lag)


def partition(draw=None):
    indices = np.arange(TWIRLS)
    if draw is not None:
        np.random.default_rng(SEED + 900000 + 25 * 100 + draw).shuffle(indices)
    return [np.asarray(x, int) for x in np.array_split(indices, B)]


def folds(item, raw, parts):
    H, S = zero_noise_matrices(item, raw, np.concatenate(parts))
    fits = [zero_noise_matrices(item, raw, np.concatenate([p for j, p in enumerate(parts) if j != i]))
            for i in range(len(parts))]
    return H, S, np.stack([f[0] for f in fits]), np.stack([f[1] for f in fits])


def stair_rank(H, S, H_folds, S_folds):
    ctx = stair.context(H, S, H_folds, S_folds)
    return stair.run(ctx)


def rule_ranks(H, S, lam_pauli, norm_H):
    lam = ordered_eigh(S)[0]
    E = prefix_energies(H, S)
    b_s = 2 * (M - 1) * math.sqrt(2 * math.log(2 * M)) / math.sqrt(2 * (M - 1) * N)
    b_h = 2 * (math.sqrt(2) * (M - 1) + 1) * lam_pauli * math.sqrt(math.log(2 * M)) / math.sqrt((2 * M - 1) * N)
    eps = {"overlap_bound": cmp.overlap_bound_epsilon(M, 2 * (M - 1) * N),
           "joint_exact": min(1.0, max(b_s, b_h / norm_H)),
           "joint_lambda": min(1.0, max(b_s, b_h / lam_pauli))}
    ranks = {k: int(np.count_nonzero(lam > v)) for k, v in eps.items()}
    ranks["trace"] = cmp.trace_rank(S)
    ranks["auto_tot3"] = cmp.autothresholding_rank(E, lam, max(cmp.auto_start_rank(lam, N), 1), M, 0.0, 3)
    return ranks


def prefix_energies(H, S):
    lam, U = np.linalg.eigh((S + S.conj().T) / 2)
    lam, U = lam[::-1], U[:, ::-1]
    K = U.conj().T @ ((H + H.conj().T) / 2) @ U
    out = np.full(len(lam), np.nan)
    for r in range(1, len(lam) + 1):
        if lam[r - 1] <= 0:
            break
        d = 1 / np.sqrt(lam[:r])
        out[r - 1] = np.linalg.eigvalsh(d[:, None] * K[:r, :r] * d[None])[0]
    return out
