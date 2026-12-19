"""Levels -1 and +1 with weights 0.75 and 0.25, with cos(tau) = 0.6."""

import numpy as np
from stair_qksd import solve_shots

rng = np.random.default_rng(42)


def shots(means):
    p_plus = (1 + np.array(means)[:, None]) / 2
    return np.where(rng.random((len(means), 10_000)) < p_plus, 1, -1)


c = shots([0.6, 0.4])          # Re c(1), Im c(1)
h = shots([-0.5, -0.3, -0.8])  # Re h(0), Re h(1), Im h(1)
result = solve_shots(c, h, batches=25, h_scale=1.0, h_shift=0.0)
print(f"rank {result.rank}, energy {result.energy:.6f}, SE {result.standard_error:.6f}")
