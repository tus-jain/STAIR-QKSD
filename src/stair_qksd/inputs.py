"""Adapters for Toeplitz QKSD measurements."""

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from . import stair
from ._lags import component_lags, leave_one_out
from .api import Margin, StairResult, _array, _real, solve
from .linalg import toeplitz_hermitian


def _solve_rows(c, h, c_loo, h_loo, level, margin):
    return solve(
        toeplitz_hermitian(h), toeplitz_hermitian(c),
        H_loo=toeplitz_hermitian(h_loo), S_loo=toeplitz_hermitian(c_loo),
        level=level, margin=margin,
    )


def solve_lags(
    c: ArrayLike,
    h: ArrayLike,
    *,
    level: float = stair.LEVEL,
    margin: Margin = "normal",
) -> StairResult:
    """Solve from paired, equally weighted first rows of S and H, shape (B, M).

    Give complete complex lags, including c(0) = 1 and real h(0), in the
    desired energy frame. Each upper diagonal k uses lag k as given.
    """
    c = _array(c, "c", 2)
    h = _array(h, "h", 2)
    if c.shape != h.shape or len(c) < 2:
        raise ValueError("c and h must have matching shape (B, M) with B >= 2")
    if not np.allclose(c[:, 0], 1, rtol=0, atol=1e-12):
        raise ValueError("Include c(0) = 1 in the first column of each batch")
    if np.any(abs(h[:, 0].imag) > 1e-12):
        raise ValueError("h(0) must be real")
    return _solve_rows(c.mean(0), h.mean(0), leave_one_out(c), leave_one_out(h), level, margin)


def _count_means(counts, name):
    a = np.asarray(counts)
    if a.ndim != 3 or a.shape[2] != 2 or len(a) < 2 or not a.size:
        raise ValueError(f"{name} must be (B, components, 2) with B >= 2 and (+1, -1) counts")
    if a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError(f"{name} must contain nonnegative integer counts")
    # Keep totals exact when normalizing in float64, including for unsigned inputs.
    totals = a.sum(axis=-1, dtype=float)
    if np.any(totals <= 0) or np.any(totals >= 2**53):
        raise ValueError(f"{name} needs between 1 and 2**53 - 1 shots per component per batch")
    if np.any(totals != totals[0]):
        raise ValueError(f"{name} needs equal totals across batches for each component")
    return 2.0 * a[..., 0] / totals - 1.0


def solve_counts(
    c_counts: ArrayLike,
    h_counts: ArrayLike,
    *,
    h_scale: float,
    h_shift: float,
    level: float = stair.LEVEL,
    margin: Margin = "normal",
) -> StairResult:
    """Solve from batched (+1, -1) outcome counts for the Appendix E workflow.

    c_counts has shape (B, 2*M-2, 2), ordered Re c(1..M-1), Im c(1..M-1).
    h_counts has shape (B, 2*M-1, 2), ordered Re u(0..M-1), Im u(1..M-1).
    u is the dimensionless signal after sign conventions are applied.
    The Hamiltonian row is h_scale * u + h_shift * c. Supply both constants
    explicitly. The paper uses lambda and alpha_I - E_ref, respectively.
    """
    scale = _real(h_scale, "h_scale")
    shift = _real(h_shift, "h_shift")
    if scale <= 0:
        raise ValueError("h_scale must be positive")
    c = _count_means(c_counts, "c_counts")
    h = _count_means(h_counts, "h_counts")
    M = c.shape[1] // 2 + 1
    if c.shape[1] != 2 * (M - 1) or h.shape != (len(c), 2 * M - 1):
        raise ValueError("Expected paired batches with 2*M-2 overlap and 2*M-1 Hamiltonian components")

    # Match measurement.pencil and folds. Average each component before
    # restoring the common overlap contribution to the Hamiltonian.
    rows = component_lags(c.mean(0), h.mean(0), M, scale, shift)
    omissions = component_lags(leave_one_out(c), leave_one_out(h), M, scale, shift)
    return _solve_rows(*rows, *omissions, level, margin)


def _batch_counts(shots, batches, name):
    a = np.asarray(shots)
    if a.ndim != 2 or not a.size or a.shape[1] % batches:
        raise ValueError(f"{name} must be (components, shots) with shots divisible by batches")
    if a.dtype.kind not in "iuf" or not np.all((a == 1) | (a == -1)):
        raise ValueError(f"{name} must contain signed outcomes +1 or -1")
    grouped = a.reshape(len(a), batches, -1)
    plus = np.count_nonzero(grouped == 1, axis=-1).T
    return np.stack((plus, grouped.shape[-1] - plus), axis=-1)


def solve_shots(
    c_shots: ArrayLike,
    h_shots: ArrayLike,
    *,
    h_scale: float,
    h_shift: float,
    batches: int = 25,
    level: float = stair.LEVEL,
    margin: Margin = "normal",
) -> StairResult:
    """Split ordered ±1 shots into equal consecutive blocks per component.

    Rows use the component order of solve_counts. Shapes are (2*M-2, Nc)
    and (2*M-1, Nh). Both shot totals must divide evenly into B batches.
    Preserve shared acquisition order. Use explicit grouped counts or
    precomputed omissions when splitting would break experimental groups.
    """
    if isinstance(batches, bool) or not isinstance(batches, Integral) or batches < 2:
        raise ValueError("batches must be an integer >= 2")
    return solve_counts(
        _batch_counts(c_shots, batches, "c_shots"),
        _batch_counts(h_shots, batches, "h_shots"),
        h_scale=h_scale, h_shift=h_shift, level=level, margin=margin,
    )
