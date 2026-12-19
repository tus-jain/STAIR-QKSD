# STAIR for quantum Krylov subspace diagonalization

STAIR (Statistically Tested Adaptive Increase in Rank) chooses how many overlap eigenvectors to retain in a noisy QKSD calculation. It tests energy contrasts and drops against noise estimated from the same measurements. You get a ground-state energy, the selected rank, Krylov coefficients and a fixed-rank jackknife standard error. You do not need an exact energy, a noise model or a preset eigenvalue cutoff.

[Paper](https://arxiv.org/abs/2612.12031) · [Input conventions and API](docs/api.md) · [Paper examples and checks](docs/validation.md) · [Reproduce the figures and tables](REPRODUCE.md)

## Install

From a checkout containing `pyproject.toml`, use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The package depends on NumPy and SciPy. You can also install a built wheel with `python -m pip install path/to/stair_qksd-0.1.0-py3-none-any.whl`. The wheel contains no datasets. The pinned `requirements.txt` is for paper reproduction only.

## Quickstart with ordered shots

Give `solve_shots` one row of ordered ±1 outcomes per measured component. Here it splits each row of 10,000 shots into 25 consecutive batches of 400, builds the full matrices and all 25 leave-one-batch-out pairs, then selects the rank.

The [runnable example](examples/quickstart.py) simulates two levels at −1 and +1 with weights 0.75 and 0.25 and a time step with cos(τ) = 0.6. Replace `c` and `h` with your own shot arrays and set the Hamiltonian scale and shift for your experiment.

```python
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
```

Expected output is `rank 2, energy -1.014690, SE 0.014485`. Here the exact target is −1, so the signed error is about −0.014690. The standard error estimates sampling variation at rank 2. It cannot account for a systematic bias common to all batches or variation in the selected rank. STAIR offers no variational guarantee.

## What to save during an experiment

**Save the grouping before pooling counts.** For the signed-outcome workflow, keep either of the following.

- For `solve_shots`, save the ±1 outcomes in acquisition order for each component. Use consecutive batches only when their boundaries respect the experimental groups.
- For `solve_counts`, save a separate `[n_plus, n_minus]` pair for **each batch and each component**. Use the same batch IDs for overlap and Hamiltonian measurements. A pooled histogram loses the information needed to omit a batch.

Record each component's lag, real or imaginary part, outcome sign convention, `h_scale`, `h_shift` and energy units. If your analysis refits a nonlinear model, retain the grouped data and calibration inputs needed to repeat that fit, or save the full and omitted matrix pairs. See the [measurement checklist and array layouts](docs/api.md#what-to-save).

## Choose an input

| What you have | Function | What STAIR computes |
|---|---|---|
| Ordered ±1 shots per measured component | `solve_shots` | Equal consecutive batches, matrices and omissions |
| (+1, −1) counts per batch and component | `solve_counts` | Means, matrices and omissions |
| Paired complex first rows of S and H per batch | `solve_lags` | Hermitian Toeplitz matrices and omissions |
| Independent, equally weighted H and S estimates | `solve_batches` | Full and leave-one-batch-out means |
| Full H and S plus paired leave-one-batch-out estimates | `solve` | Rank selection directly on supplied matrices |

All five functions return the same `StairResult`.

### Already have the full and leave-one-batch-out matrices?

Pass your full estimates and paired refits directly. Bootstrap draws cannot replace the omitted pairs.

```python
from stair_qksd import solve

result = solve(H, S, H_loo=H_loo, S_loo=S_loo)
print(result.rank, result.energy, result.standard_error)
print(result.diagnostics.marked_ranks, result.diagnostics.moves)
```

## Paper and citation

Please cite Tushar Kumar Jain and Nicholas J. Mayhall, *As low as possible, but no lower: reliable ground-state energies from noisy quantum Krylov subspace diagonalization* (2026), [arXiv:2612.12031](https://arxiv.org/abs/2612.12031). GitHub citation metadata are in [CITATION.cff](CITATION.cff).

```bibtex
@misc{jain2026stair,
  author = {Jain, Tushar Kumar and Mayhall, Nicholas J.},
  title = {As low as possible, but no lower: reliable ground-state energies from noisy quantum {Krylov} subspace diagonalization},
  year = {2026},
  eprint = {2612.12031},
  archivePrefix = {arXiv},
  primaryClass = {quant-ph},
  doi = {10.48550/arXiv.2612.12031},
  url = {https://arxiv.org/abs/2612.12031}
}
```

The package and paper scripts share [one solver](src/stair_qksd/stair.py). The [original paper revision](https://github.com/tus-jain/STAIR-QKSD/tree/3146b5ea88f4bb08d7f8c35f3290ca4272fd0e67) preserves all code, data and figures. See [REPRODUCE.md](REPRODUCE.md) for the separate paper environment and hardware attribution.

[MIT License](LICENSE) for the software. The [derived IBM data](data/hardware/NOTICE.md) have a separate [Apache 2.0 license](data/hardware/LICENSE).
