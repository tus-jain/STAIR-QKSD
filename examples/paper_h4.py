"""Replay Figure 1 from the checkout with PYTHONPATH=src:. python examples/paper_h4.py."""

import json

import numpy as np

from scripts.data.run_overview_example import EXTRA, KEY, M, N_C, SLOT
from stair_qksd import benchmark, solve_counts, stair, systems
from stair_qksd.store import DATA, load_levels


def counts(means, shots):
    """Invert the simulation's exact binomial count-to-mean transformation."""
    plus = np.rint((means + 1) * shots / 2).astype(np.int64)
    np.testing.assert_allclose(2 * plus / shots - 1, means, rtol=0, atol=1e-15)
    return np.stack((plus, shots - plus), axis=-1)


def main():
    record = load_levels(DATA / "molecules" / "levels.npz")[KEY]
    system = systems.benchmark_molecule(KEY, record)
    rng = benchmark.noise_rng(benchmark.FAMILY["molecules"], KEY, SLOT, EXTRA)
    measurement = benchmark.measure(system, M, N_C, rng)

    result = solve_counts(
        counts(measurement.c_batch, measurement.n_c),
        counts(measurement.h_batch, measurement.n_h),
        h_scale=system.lam,
        h_shift=system.alpha_I - system.E_ref,
    )
    total = result.energy + system.E_ref
    print(f"H4 rank {result.rank}, relative energy {result.energy:.12f} Ha, total {total:.12f} Ha")
    print(f"Fixed-rank SE {result.standard_error:.12f} Ha, signed error {total - system.E0:+.12f} Ha")
    print("Accepted moves", result.diagnostics.moves)

    # Compare both the paper code path and the archived figure data.
    ctx = benchmark.stair_context(measurement, system)
    rank, info = stair.run(ctx)
    expected = json.loads((DATA / "overview" / "example.json").read_text())
    assert result.rank == rank == expected["rank_STAIR"] == 3
    assert list(result.diagnostics.marked_ranks) == expected["marked"]
    assert [list(move) for move in result.diagnostics.moves] == expected["moves"]
    np.testing.assert_allclose(result.energy, stair.state(ctx, rank)[0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(result.diagnostics.loo_energies, info["E_b"], equal_nan=True)
    np.testing.assert_allclose(
        [result.energy, result.standard_error],
        [system.ground_shifted + system.target * expected["x"][rank - 1],
         system.target * expected["x_err"][rank - 1]],
        rtol=0, atol=1e-10,
    )


if __name__ == "__main__":
    main()
