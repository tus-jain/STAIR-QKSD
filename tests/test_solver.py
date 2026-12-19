"""Regression tests for the public estimator, independent of the paper data."""

import numpy as np
import pytest
from scipy.stats import t

from stair_qksd import solve, solve_batches


def test_uses_supplied_point_and_fixed_rank_jackknife():
    # Nonlinear processing can make the point and the mean of the folds differ.
    H = np.diag([2.0, -1.5])
    S = np.diag([2.0, 1.0])
    values = np.array([-1.55, -1.62, -1.57, -1.56])
    H_loo = [np.diag([2.0, e]) for e in values]
    result = solve(H, S, H_loo=H_loo, S_loo=[S] * len(values))
    assert result.rank == 2
    assert result.energy == pytest.approx(-1.5)
    assert result.standard_error == pytest.approx(np.sqrt(3 / 4 * sum((values - values.mean()) ** 2)))
    np.testing.assert_allclose(result.diagnostics.loo_energies[:, 1], values)
    assert result.diagnostics.moves == ((1, 2, "resolved"),)
    assert result.diagnostics.marked_ranks == (2,)


def test_quiet_move_and_jump_over_refusal():
    S = np.diag([3, 2, 1])
    H = np.diag([0, 1, -10])
    quiet = solve_batches([H, H], [S, S])
    assert quiet.diagnostics.moves == ((1, 2, "quiet"), (2, 3, "resolved"))
    coupling = np.array([[0, 2, 0], [2, 0, 0], [0, 0, 0]])
    result = solve_batches([H, H + coupling, H - coupling], [S] * 3)
    assert result.rank == 3
    assert result.diagnostics.marked_ranks == (2, 3)
    assert result.diagnostics.refused_ranks == (2,)
    assert result.diagnostics.moves == ((1, 3, "jump"),)


def test_indefinite_overlap_and_unavailable_fold():
    S = np.diag([2, 1, -1])
    H = np.diag([4, -1, -10])
    bad = np.diag([2, 0, -1])
    result = solve(H, S, H_loo=[H, H], S_loo=[S, bad])
    assert result.rank == 1
    assert result.energy == pytest.approx(2)
    assert result.diagnostics.marked_ranks == (2,)
    assert np.isnan(result.diagnostics.loo_energies[1, 1])
    assert np.isnan(result.diagnostics.energies[2])
    assert result.diagnostics.moves == ()


def test_single_direction_and_student_option():
    H = np.arange(5.0)[:, None, None]
    S = np.ones_like(H)
    result = solve_batches(H, S)
    assert result.rank == 1
    assert result.energy == 2
    assert result.standard_error == pytest.approx(np.std(H, ddof=1) / np.sqrt(5))
    assert not result.diagnostics.marked_ranks
    result = solve_batches([np.eye(3)] * 5, [np.eye(3)] * 5, margin="student", level=0.1)
    assert result.diagnostics.margin == pytest.approx(t.ppf(1 - 0.1 / 4, df=4))


@pytest.mark.parametrize("changes, message", [
    ({"H": [[1, 1], [0, 1]]}, "Hermitian"),
    ({"S_loo": [[[1, 1j], [1j, 1]]] * 2}, "Hermitian"),
    ({"H_loo": np.ones((2, 2))}, "3D"),
    ({"H_loo": [np.eye(2)]}, "at least two"),
    ({"S_loo": [np.eye(2)] * 3}, "match"),
    ({"S": np.eye(3)}, "match"),
    ({"S": np.ones((2, 3))}, "square"),
    ({"H": np.zeros((0, 0))}, "nonempty"),
    ({"H_loo": np.full((2, 2, 2), np.nan)}, "finite"),
    ({"S": -np.eye(2)}, "no positive"),
    ({"S_loo": [np.eye(2), np.zeros((2, 2))]}, "no positive"),
    ({"level": 0.0}, "level"),
    ({"level": 1.0}, "level"),
    ({"level": 1e-80}, "level"),
    ({"level": np.nan}, "level"),
    ({"margin": "invalid"}, "margin"),
])
def test_bad_inputs(changes, message):
    I = np.eye(2)
    args = dict(H=I, S=I, H_loo=[I, I], S_loo=[I, I])
    with pytest.raises(ValueError, match=message):
        solve(**(args | changes))
