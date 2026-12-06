import numpy as np


def hermitize(A):
    return (A + np.conj(np.swapaxes(A, -1, -2))) / 2.0


def toeplitz_hermitian(rows):
    rows = np.asarray(rows, dtype=complex)
    size = rows.shape[-1]
    index = np.arange(size)
    offset = index[None, :] - index[:, None]
    gathered = rows[..., np.abs(offset)]
    matrix = np.where(offset >= 0, gathered, np.conj(gathered))
    matrix = matrix.copy()
    matrix[..., index, index] = np.real(rows[..., 0])[..., None]
    return matrix


def ordered_eigh(S):
    lam, U = np.linalg.eigh(hermitize(S))
    return lam[::-1].copy(), U[:, ::-1].copy()
