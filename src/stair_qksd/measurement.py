from dataclasses import dataclass

import numpy as np

from .linalg import hermitize, toeplitz_hermitian


def component_means(s, M):
    c, h_ref = s.exact_lags(M)
    h_tilde = h_ref + (s.E_ref - s.alpha_I) * c
    c_means = np.concatenate([np.real(c[1:]), np.imag(c[1:])])
    h_means = np.concatenate([np.real(h_tilde), np.imag(h_tilde[1:])]) / s.lam
    if np.max(np.abs(h_means)) > 1.0 + 1e-12 or np.max(np.abs(c_means)) > 1.0 + 1e-12:
        raise RuntimeError("a measured mean lies outside [-1, 1]")
    return c_means, h_means


def sample_batches(s, M, n_c, n_h, B, rng):
    c_means, h_means = component_means(s, M)
    pc = np.clip((1.0 + c_means) / 2.0, 0.0, 1.0)
    ph = np.clip((1.0 + h_means) / 2.0, 0.0, 1.0)
    c_batch = 2.0 * rng.binomial(n_c, np.broadcast_to(pc, (B, len(pc)))) / n_c - 1.0
    h_batch = 2.0 * rng.binomial(n_h, np.broadcast_to(ph, (B, len(ph)))) / n_h - 1.0
    return c_batch, h_batch


def lags(c_vals, h_vals, s, M):
    shape = c_vals.shape[:-1]
    c = np.ones(shape + (M,), dtype=complex)
    c[..., 1:] = c_vals[..., : M - 1] + 1.0j * c_vals[..., M - 1:]
    h_tilde = np.zeros(shape + (M,), dtype=complex)
    h_tilde[..., :] = s.lam * h_vals[..., :M]
    h_tilde[..., 1:] += 1.0j * s.lam * h_vals[..., M:]
    return c, h_tilde + (s.alpha_I - s.E_ref) * c


@dataclass
class Pencil:
    H: np.ndarray
    S: np.ndarray
    c_batch: np.ndarray
    h_batch: np.ndarray
    n_c: int
    n_h: int

    @property
    def M(self):
        return self.H.shape[0]

    @property
    def B(self):
        return self.c_batch.shape[0]

    @property
    def N(self):
        return self.B * self.n_c


def pencil(s, M, n_c, n_h, c_batch, h_batch):
    c, h = lags(c_batch.mean(axis=0), h_batch.mean(axis=0), s, M)
    return Pencil(H=hermitize(toeplitz_hermitian(h)), S=toeplitz_hermitian(c), c_batch=c_batch, h_batch=h_batch,
                  n_c=int(n_c), n_h=int(n_h))


def folds(p, s):
    B = p.B
    c_loo = (p.c_batch.sum(axis=0)[None, :] - p.c_batch) / (B - 1)
    h_loo = (p.h_batch.sum(axis=0)[None, :] - p.h_batch) / (B - 1)
    c, h = lags(c_loo, h_loo, s, p.M)
    return hermitize(toeplitz_hermitian(h)), hermitize(toeplitz_hermitian(c))


class Grader:
    def __init__(self, s, M):
        c, h = s.exact_lags(M)
        self.system = s
        self.M = M
        self.H = hermitize(toeplitz_hermitian(h))
        self.S = hermitize(toeplitz_hermitian(c))
        self.factor = s.physical_factor(M)

    def exact_error(self, c):
        if c is None:
            return float("nan")
        psi = self.factor @ np.asarray(c, dtype=complex)
        norm = float(np.real(np.vdot(psi, psi)))
        if not np.isfinite(norm) or norm <= 0.0:
            return float("nan")
        return float(np.real(np.vdot(psi, self.system.shifted * psi))) / norm - self.system.ground_shifted

    def fidelity(self, c):
        if c is None:
            return float("nan")
        c = np.asarray(c, dtype=complex)
        den = float(np.real(np.vdot(c, self.S @ c)))
        if not np.isfinite(den) or den <= 0.0:
            return float("nan")
        s = self.system
        weight = float(np.sum(s.weights[np.isclose(s.energies, s.E0, atol=1e-10, rtol=0.0)]))
        if weight <= 0.0:
            return 0.0
        phase = np.exp(-1.0j * (s.E0 - s.E_ref) * s.tau * np.arange(self.M, dtype=float))
        return float(np.clip(weight * abs(np.dot(phase, c)) ** 2 / den, 0.0, 1.0))
