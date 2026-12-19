"""Replay the IBM consecutive twirls with PYTHONPATH=src:. python examples/paper_ibm.py."""

import json

import numpy as np

from stair_qksd import hardware, solve, stair
from stair_qksd.store import DATA


def main():
    item, twirls, published = hardware.load_inputs()
    parts = hardware.partition()  # 25 consecutive groups of 12 complete twirls
    H_fit, S_fit, H_loo, S_loo = hardware.folds(item, twirls, parts)
    # The full refit checks agreement. The paper uses the published point
    # matrices for every method. H_boot and S_boot are never jackknife inputs.
    H, S = published["H_point"], published["S_point"]
    result = solve(H, S, H_loo=H_loo, S_loo=S_loo)
    difference = max(np.max(abs(H - H_fit)), np.max(abs(S - S_fit)))
    print(f"Maximum full refit difference {difference:.3g}")
    print(f"IBM rank {result.rank}, energy {result.energy:.12f}, fixed-rank SE {result.standard_error:.12f}")

    rank, info = hardware.stair_rank(H, S, H_loo, S_loo)
    expected = json.loads((DATA / "hardware" / "partitions.json").read_text())
    assert result.rank == rank == expected["contiguous"]["rank"] == 5
    energy = hardware.prefix_energies(H, S)[rank - 1]
    np.testing.assert_allclose(result.energy, energy, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.energy, 45.4259689931651, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.standard_error, stair.jackknife_sd(info["E_b"][:, rank - 1]))


if __name__ == "__main__":
    main()
