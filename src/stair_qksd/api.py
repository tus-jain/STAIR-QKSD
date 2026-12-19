"""Public interface to Algorithm 1 of Jain and Mayhall, arXiv:2612.12031."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from . import stair
from ._lags import leave_one_out

Margin = Literal["normal", "student"]


@dataclass(frozen=True, eq=False)
class Diagnostics:
    """Rank selection details. Rank r corresponds to index r - 1 in arrays.

    Moves are (start, end, kind) with kind resolved, quiet, or jump.
    Refusals record failed next-mark tests, excluding undefined drops.
    Each row of loo_energies omits the corresponding batch.
    """

    margin: float
    overlap_eigenvalues: np.ndarray
    energies: np.ndarray
    loo_energies: np.ndarray
    contrasts: np.ndarray
    contrast_errors: np.ndarray
    marked_ranks: tuple[int, ...]
    moves: tuple[tuple[int, int, str], ...]
    refused_ranks: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class StairResult:
    """Full-data Ritz pair and fixed-rank delete-one-batch standard error.

    The coefficients are in the input Krylov basis with c† S c = 1.
    The standard error excludes rank selection variability and shared bias.
    """

    rank: int
    energy: float
    standard_error: float
    coefficients: np.ndarray
    diagnostics: Diagnostics


def _real(value, name):
    a = np.asarray(value)
    if a.ndim != 0 or a.dtype.kind not in "iuf" or not np.isfinite(float(a)):
        raise ValueError(f"{name} must be a finite real number")
    return float(a)


def _array(values, name, ndim):
    a = np.asarray(values)
    if a.ndim != ndim or not a.size:
        raise ValueError(f"{name} must be a nonempty {ndim}D array, got shape {a.shape}")
    if a.dtype.kind not in "iufc":
        raise ValueError(f"{name} must contain numeric values")
    a = a.astype(complex if np.iscomplexobj(a) else float, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain only finite values")
    return a


def _matrices(values, name, ndim):
    a = _array(values, name, ndim)
    if a.shape[-2] != a.shape[-1]:
        raise ValueError(f"{name} must contain square matrices")
    if ndim == 3 and len(a) < 2:
        raise ValueError(f"{name} needs at least two independent batches")
    if not np.allclose(a, a.conj().swapaxes(-1, -2), rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be Hermitian")
    return a


def solve(
    H: ArrayLike,
    S: ArrayLike,
    *,
    H_loo: ArrayLike,
    S_loo: ArrayLike,
    level: float = stair.LEVEL,
    margin: Margin = "normal",
) -> StairResult:
    """Select the rank from a full Hamiltonian, overlap, and paired omissions.

    H and S have shape (M, M). H_loo[b] and S_loo[b] are the estimates
    obtained by omitting group b and rerunning the entire estimator. Both
    stacks have shape (B, M, M), with B >= 2 equally weighted groups.
    Use solve_batches for independent matrix estimates from each group.

    level is the two-sided family level in Eq. 18. Set margin="student"
    for Appendix C's t margin with B - 1 degrees of freedom.
    """
    H = _matrices(H, "H", 2)
    S = _matrices(S, "S", 2)
    H_loo = _matrices(H_loo, "H_loo", 3)
    S_loo = _matrices(S_loo, "S_loo", 3)
    if H.shape != S.shape or H_loo.shape[1:] != H.shape or S_loo.shape != H_loo.shape:
        raise ValueError("H and S must match (M, M) and both omission stacks must match (B, M, M)")
    level = _real(level, "level")
    if not 0 < level < 1 or 1 - level / (2 * max(len(H) - 1, 1)) == 1:
        raise ValueError("level must lie strictly between 0 and 1 and give a finite margin")
    if margin not in ("normal", "student"):
        raise ValueError("margin must be 'normal' or 'student'")

    ctx = stair.context(H, S, H_loo, S_loo, level=level)
    if ctx.lam[0] <= 0:
        raise ValueError("S has no positive overlap eigenvalue")
    invalid = np.flatnonzero(ctx.lam_b[:, 0] <= 0)
    if invalid.size:
        raise ValueError(f"S_loo[{invalid[0]}] has no positive overlap eigenvalue")
    if margin == "student":
        ctx.z_M = stair.z_margin(ctx.M, level, B=ctx.B)

    rank, info = stair.run(ctx)
    energy, coefficients = stair.state(ctx, rank)
    se = stair.jackknife_sd(info["E_b"][:, rank - 1])
    if not (np.isfinite(energy) and np.isfinite(se) and np.isfinite(coefficients).all()):
        raise ValueError("Nonfinite selected solution or standard error. Check matrix scales.")
    diagnostics = Diagnostics(
        margin=ctx.z_M,
        overlap_eigenvalues=ctx.lam,
        energies=info["E"],
        loo_energies=info["E_b"],
        contrasts=info["d"],
        contrast_errors=info["s"],
        marked_ranks=tuple(info["path"][1:]),
        moves=tuple(info["moves"]),
        refused_ranks=tuple(info["refused"]),
    )
    return StairResult(rank, energy, se, coefficients, diagnostics)


def solve_batches(
    H_batches: ArrayLike,
    S_batches: ArrayLike,
    *,
    level: float = stair.LEVEL,
    margin: Margin = "normal",
) -> StairResult:
    """Average paired, equally weighted (B, M, M) matrices and run STAIR.

    Each pair must estimate the same quantities from an independent group.
    Only use this if the estimator combines linearly across groups.
    """
    H = _matrices(H_batches, "H_batches", 3)
    S = _matrices(S_batches, "S_batches", 3)
    if H.shape != S.shape:
        raise ValueError("H_batches and S_batches must have matching shape (B, M, M)")
    return solve(
        H.mean(axis=0), S.mean(axis=0),
        H_loo=leave_one_out(H), S_loo=leave_one_out(S), level=level, margin=margin,
    )
