from dataclasses import dataclass

import numpy as np

CHEMICAL_ACCURACY = 1.6e-3
WEIGHT_FLOOR = 1e-12


@dataclass(frozen=True)
class System:
    name: str
    energies: np.ndarray
    weights: np.ndarray
    E0: float
    E_ref: float
    alpha_I: float
    lam: float
    tau: float
    width: float
    target: float
    ground_overlap: float
    norm_H: float

    @property
    def shifted(self):
        return self.energies - self.E_ref

    @property
    def ground_shifted(self):
        return self.E0 - self.E_ref

    @property
    def neyman_ratio(self):
        return self.lam / abs(self.alpha_I - self.E_ref)

    def exact_lags(self, n_lags):
        k = np.arange(n_lags, dtype=float)
        phases = np.exp(-1.0j * np.outer(self.shifted, k) * self.tau)
        c = self.weights @ phases
        h = (self.weights * self.shifted) @ phases
        c[0] = 1.0
        h[0] = float(np.real(h[0]))
        return c, h

    def physical_factor(self, M):
        k = np.arange(M, dtype=float)
        return np.sqrt(self.weights)[:, None] * np.exp(-1.0j * np.outer(self.shifted, k) * self.tau)


def accessible_width(energies, weights):
    keep = weights > WEIGHT_FLOOR
    return float(energies[keep].max() - energies[keep].min())


def benchmark_molecule(key, record):
    values = np.asarray(record["values"], float)
    w = np.asarray(record["weights"], float)
    o = np.argsort(values)
    values, w = values[o], w[o] / w.sum()
    width = accessible_width(values, w)
    return System(name=f"molecule {key}", energies=values, weights=w, E0=float(record["E0"]),
                  E_ref=float(record["e_ref"]), alpha_I=float(record["alpha_i"]), lam=float(record["lam"]),
                  tau=float(np.pi / width), width=width, target=CHEMICAL_ACCURACY,
                  ground_overlap=float(record["p0"]), norm_H=float(record["norm_H"]))


def spin_model(key, record):
    return from_levels(f"spin model {key}", record["values"], record["weights"], record["e_ref"], record["alpha_i"],
                       record["lam"], record["norm_H"], target="width")


def from_levels(name, values, weights, e_ref, alpha_i, lam, norm_H, target="chemical"):
    values = np.asarray(values, float)
    w = np.asarray(weights, float)
    o = np.argsort(values)
    values, w = values[o], w[o] / w[o].sum()
    keep = w > 1e-30
    values, w = values[keep], w[keep] / w[keep].sum()
    width = accessible_width(values, w)
    e0 = float(values[0])
    return System(name=name, energies=values, weights=w, E0=e0, E_ref=float(e_ref), alpha_I=float(alpha_i),
                  lam=float(lam), tau=float(np.pi / width), width=width,
                  target=CHEMICAL_ACCURACY if target == "chemical" else 1e-3 * width,
                  ground_overlap=float(w[np.isclose(values, e0, atol=1e-10, rtol=0)].sum()), norm_H=float(norm_H))
