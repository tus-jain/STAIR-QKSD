import math

import numpy as np

from .linalg import hermitize

AUTO_START = 25.0
LOADING_KAPPA = 0.1


def rank_above(S, epsilon):
    return int(np.count_nonzero(np.linalg.eigvalsh(hermitize(S)) > float(epsilon)))


def overlap_bound_epsilon(M, total_overlap_samples):
    return float(2.0 * M * math.sqrt(2.0 * math.log(2.0 * M)) / math.sqrt(int(total_overlap_samples)))


def overlap_bound_rank(p):
    M = p.M
    return rank_above(p.S, overlap_bound_epsilon(M, 2 * (M - 1) * p.B * p.n_c))


def joint_bound_rank(p, lam, norm):
    M = p.M
    total_s = 2 * (M - 1) * p.B * p.n_c
    total_h = (2 * M - 1) * p.B * p.n_h
    b_s = 2.0 * (M - 1) * math.sqrt(2.0 * math.log(2.0 * M)) / math.sqrt(total_s)
    b_h = 2.0 * (math.sqrt(2.0) * (M - 1) + 1.0) * float(lam) * math.sqrt(math.log(2.0 * M)) / math.sqrt(total_h)
    return rank_above(p.S, float(min(1.0, max(b_s, b_h / float(norm)))))


def trace_rank(S):
    # Getelina et al., Eq. (17): the rank whose largest eigenvalues add up closest to tr S.
    # The diagonal of S is exactly 1, so the sum over all eigenvalues equals tr S; the minimum
    # is therefore taken over the ranks with positive eigenvalues, the smaller rank in a tie.
    values = np.linalg.eigvalsh(hermitize(S))[::-1]
    target = float(np.real(np.trace(S)))
    n_pos = int(np.count_nonzero(values > 0))
    if n_pos == 0:
        return 1
    return int(np.argmin(np.abs(np.cumsum(values[:n_pos]) - target))) + 1


def auto_start_rank(lam, N):
    return int(np.sum(lam > AUTO_START * math.sqrt(2.0 / N) * lam[0]))


def autothresholding_rank(E, lam, k0, M, shift, rho_exponent):
    kmax = min(int(np.sum(lam > 0)), M)
    k = max(k0, 1)
    for kk in range(k + 1, kmax + 1):
        a, b = E[k - 1] + shift, E[kk - 1] + shift
        den = min(abs(a), abs(b))
        if not np.isfinite(b) or den == 0 or abs(a - b) / den > 10.0 ** (-rho_exponent):
            break
        k = kk
    return k


def loading_radii(p, lam, alpha_I, E_ref, kappa=LOADING_KAPPA):
    M = p.M
    factor = 2.0 * (2 * M - 1) * math.log(4.0 * M / float(kappa))
    r_s = math.sqrt(factor / (p.B * p.n_c))
    r_h = float(lam) * math.sqrt(factor / (p.B * p.n_h)) + abs(float(alpha_I) - float(E_ref)) * r_s
    return float(r_h), float(r_s)


def diagonal_loading(H, S, r_H, r_S):
    M = H.shape[0]
    lam, U = np.linalg.eigh(hermitize(S) + r_S * np.eye(M))
    if lam[0] <= 0.0:
        return None, float("nan")
    W = U / np.sqrt(lam)[None, :]
    vals, vecs = np.linalg.eigh(hermitize(W.conj().T @ (hermitize(H) + r_H * np.eye(M)) @ W))
    c = W @ vecs[:, 0]
    return c / np.linalg.norm(c), float(vals[0])


def rayleigh_quotient(H, S, c):
    den = float(np.real(c.conj() @ S @ c))
    return float(np.real(c.conj() @ H @ c)) / den if den > 0 else np.nan


def eigenvector_heuristics(H, S):
    lam, U = np.linalg.eigh(S)
    lam, U = lam[::-1], U[:, ::-1]
    norm_S = float(lam[0])
    keep = lam > 1e-12 * norm_S
    W = U[:, keep] / np.sqrt(lam[keep])[None, :]
    mu, Y = np.linalg.eigh(hermitize(W.conj().T @ H @ W))
    C = W @ Y
    C = C / np.linalg.norm(C, axis=0)[None, :]
    out = {}
    for name, h in (("norm", np.real(np.einsum("ij,ij->j", C.conj(), S @ C))), ("reference", np.abs((S @ C)[0]))):
        largest = int(np.argmax(h))
        top = np.argsort(-h)[:5]
        lowest_of_top = int(top[np.argmin(mu[top])])
        ok = np.flatnonzero(h > 1e-2 * norm_S)
        lowest_above = int(ok[np.argmin(mu[ok])]) if ok.size else largest
        out[f"{name}_largest"] = C[:, largest]
        out[f"{name}_top5"] = C[:, lowest_of_top]
        out[f"{name}_above"] = C[:, lowest_above]
    return out
