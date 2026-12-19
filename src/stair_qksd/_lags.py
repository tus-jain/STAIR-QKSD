"""Linear measurement operations shared with the paper simulations."""

import numpy as np


def leave_one_out(batches):
    return (batches.sum(axis=0)[None, ...] - batches) / (len(batches) - 1)


def component_lags(c_vals, h_vals, M, scale, shift):
    """Unpack the real and imaginary parts in the order of Appendix E."""
    shape = c_vals.shape[:-1]
    c = np.ones(shape + (M,), dtype=complex)
    c[..., 1:] = c_vals[..., : M - 1] + 1.0j * c_vals[..., M - 1:]
    h_tilde = np.zeros(shape + (M,), dtype=complex)
    h_tilde[..., :] = scale * h_vals[..., :M]
    h_tilde[..., 1:] += 1.0j * scale * h_vals[..., M:]
    return c, h_tilde + shift * c
