from pathlib import Path
import runpy

import numpy as np
import pytest

from stair_qksd import solve, solve_batches, solve_counts, solve_lags, solve_shots


def test_quickstart(capsys):
    root = Path(__file__).resolve().parents[1]
    path = root / "examples" / "quickstart.py"
    readme = (root / "README.md").read_text(encoding="utf-8")
    first_example = readme.split("```python\n", 1)[1].split("```", 1)[0].strip()
    # The runnable script also has a one-paragraph module docstring.
    assert first_example == path.read_text(encoding="utf-8").split("\n\n", 1)[1].strip()
    result = runpy.run_path(str(path))["result"]
    assert result.diagnostics.loo_energies.shape == (25, 2)
    assert f"`{capsys.readouterr().out.strip()}`" in readme
    assert result.rank == 2
    assert result.energy == pytest.approx(-1.014690, abs=1e-6)
    assert result.standard_error == pytest.approx(0.014485, abs=1e-6)


def test_same_experiment_from_shots_to_matrices():
    rng = np.random.default_rng(5)
    B = 10
    c = np.where(rng.random((2, 5000)) < [[0.8], [0.7]], 1, -1)
    h = np.where(rng.random((3, 9000)) < [[0.25], [0.35], [0.10]], 1, -1)

    def histogram(x):
        blocks = x.reshape(len(x), B, -1).transpose(1, 0, 2)
        return np.stack([(blocks == sign).sum(axis=2) for sign in (1, -1)], axis=-1)

    metadata = dict(h_scale=2.0, h_shift=-3.0)
    from_shots = solve_shots(c, h, batches=B, **metadata)
    from_counts = solve_counts(histogram(c), histogram(h), **metadata)
    # Independently construct the complex first rows, including the shared
    # noisy overlap term, then explicitly delete each batch.
    cr, ci = c.reshape(2, B, -1).mean(axis=2)
    u0, ur, ui = h.reshape(3, B, -1).mean(axis=2)
    overlap = np.column_stack((np.ones(B), cr + 1j * ci))
    ham = 2 * np.column_stack((u0, ur + 1j * ui)) - 3 * overlap
    from_lags = solve_lags(overlap, ham)

    def matrices(rows):
        return np.array([[[a, b], [b.conjugate(), a]] for a, b in rows])

    def omit(x):
        return np.stack([np.delete(x, i, axis=0).mean(axis=0) for i in range(B)])

    H, S = matrices(ham), matrices(overlap)
    point_h, point_s = H.mean(0), S.mean(0)
    expected = solve(point_h, point_s, H_loo=omit(H), S_loo=omit(S))
    for result in (from_shots, from_counts, from_lags, solve_batches(H, S)):
        assert result.rank == expected.rank == 2
        assert result.energy == pytest.approx(expected.energy)
        assert result.standard_error == pytest.approx(expected.standard_error)
        np.testing.assert_allclose(result.diagnostics.loo_energies, expected.diagnostics.loo_energies)
        v = result.coefficients
        np.testing.assert_allclose(v.conj() @ point_s @ v, 1)
        np.testing.assert_allclose(point_h @ v, result.energy * point_s @ v)


def test_order_of_multiple_lags_and_unequal_component_budgets():
    B = 5
    # Real components precede all imaginary components. Preserve each
    # component's total across batches, but totals can differ between lags.
    c = np.array([[7, 3], [6, 4], [10, 10], [11, 9]])
    h = np.array([[2, 8], [3, 7], [7, 3], [8, 2], [7, 13]])
    result = solve_counts([c] * B, [h] * B, h_scale=2, h_shift=0)
    direct = solve_lags([[1, 0.4, 0.2 + 0.1j]] * B, [[-1.2, -0.8 + 1.2j, 0.8 - 0.6j]] * B)
    np.testing.assert_allclose(result.diagnostics.energies, direct.diagnostics.energies)


def test_reject_loss_of_grouping_or_signal_convention():
    kwargs = dict(h_scale=1, h_shift=0)
    c = np.ones((2, 2, 2), dtype=int)
    h = np.ones((2, 3, 2), dtype=int)
    for bad in (c[0], c[:1], c.astype(float), -c, c * 0, np.ones((2, 3, 2), int)):
        with pytest.raises(ValueError):
            solve_counts(bad, h, **kwargs)
    with pytest.raises(ValueError, match="equal totals"):
        solve_counts(c, [h[0], h[1] + 1], **kwargs)
    for batches in (0, 1, 1.5, True, 3):
        with pytest.raises(ValueError, match="batches"):
            solve_shots(c[0], h[0], batches=batches, **kwargs)
    with pytest.raises(ValueError, match="signed outcomes"):
        solve_shots(c[0] * 0, h[0], batches=2, **kwargs)
    with pytest.raises(ValueError, match="h_scale"):
        solve_counts(c, h, h_scale=0, h_shift=1)
    with pytest.raises(ValueError, match="h_shift"):
        solve_counts(c, h, h_scale=2, h_shift=np.inf)
    with pytest.raises(ValueError, match="first column"):
        solve_lags(np.zeros((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError, match="real"):
        solve_lags(np.ones((2, 2)), np.full((2, 2), 1j))
