# Verifying the package against the paper

The reference is [arXiv:2612.12031v1](https://arxiv.org/abs/2612.12031v1) and the [public revision of 8 December 2026](https://github.com/tus-jain/STAIR-QKSD/tree/3146b5ea88f4bb08d7f8c35f3290ca4272fd0e67). See [REPRODUCE.md](../REPRODUCE.md) for a separate checkout at that revision.

## Running the checks

From the package checkout, install the test dependencies and run the fast suite.

```bash
python -m pip install ".[test]"
python -m pytest -q
```

The next two checks need the checkout's data and research modules. Run from the package checkout with the paper's pinned environment for closest numerical agreement. Both scripts read the data without writing figures or replacing stored results.

```bash
PYTHONPATH=src:. python examples/paper_h4.py
PYTHONPATH=src:. python examples/paper_ibm.py
```

| Paper case | Rank | Full energy in input frame | Fixed-rank jackknife SE |
|---|---:|---:|---:|
| Figure 1, H₄ relative to the reference | 3 | −0.052271180123 Ha | 0.002200766007 Ha |
| Section IV B, 57-qubit IBM, consecutive twirls | 5 | 45.425968993165 | 2.724886305296 |

These are point estimates. The IBM paper statistics also use 100 random partitions and 960 bootstrap draws. They answer a different question from the standard error of the consecutive partition.

### Local comparison for version 0.1.0

All 24 tests passed on Python 3.10.22 with NumPy 1.23.0 and SciPy 1.9.0, and on Python 3.14.2 with NumPy 2.5.5 and SciPy 1.18.1. Clean installs from the checkout and the built wheel both contained only the six intended Python modules. The README example ran outside the checkout.

The installed wheel matched the untouched snapshot in rank, energy and fixed-rank standard error (absolute tolerance 10⁻¹⁰) for the two cases above and slot 0 of each common molecule. For each molecule, the energy also matches the archived `x_STAIR` converted back to the reference frame. The rows below are individual draws, before any benchmark filtering.

| System | Rank | Energy relative to E_ref (Ha) |
|---|---:|---:|
| H₂O (1.5) | 14 | −0.149315509938 |
| CO (1.5) | 15 | −0.271942612136 |
| CH₄ (1.5) | 13 | −0.212265106812 |
| N₂ (1.5) | 17 | −0.382103043043 |
| NH₃ (1.0) | 4 | −0.065100158808 |
| LiH (1.0) | 2 | −0.019635526661 |

Running `./reproduce.sh` with the pinned paper packages in separate copies of the snapshot and the updated source produced identical printed statistics and identical 120 dpi renders of all 17 regenerated PDFs. Regenerating the Figure 1 data also reproduced `example.json`. This check uses the stored benchmarks and corrected twirls. It does not repeat the full simulation campaign, import the upstream raw counts, refit all 100 random partitions or run the external optimizer.

## What the examples check

**Molecules.** [The benchmark](../src/stair_qksd/benchmark.py) and [six common systems](../scripts/data/run_common_molecules.py) use stored energy levels and reference weights for exact time evolution. [The measurement model](../src/stair_qksd/measurement.py) simulates independent signed shots for each real and imaginary component via binomial draws. The H₄ [example](../examples/paper_h4.py) replays key 313, slot 14 and extra seed 7, with M = 7, B = 25, 894,425 overlap shots and 5,254,007 Hamiltonian shots per component per batch. It recovers the simulator's integer counts, runs `solve_counts` and compares the result with both the paper code path and [archived figure data](../data/overview/example.json).

The measured identity-free signal is rescaled and combined with the overlap in each full and omitted sample. The first rows give the two Hermitian Toeplitz matrices. The run marks ranks 2 and 3, takes a quiet step to 2 and a resolved step to 3. Adding E_ref gives −2.256093422267 Ha. Its signed error versus the exact target is −0.000139703766 Ha. The stored `x` divides that signed error by 0.0016 Ha, while `x_err` divides the jackknife SE by the same unit.

**Hardware.** [The importer](../scripts/systems/hardware_inputs.py) uses the circuit metadata, flip bits, Pauli supports and readout calibration to transform counts into corrected expectation values per twirl. [The IBM example](../examples/paper_ibm.py) starts at those stored expectations. It retains 300 twirls in measured order and omits the same 12 at a time across all observables, lags and noise levels. [The refitter](../src/stair_qksd/hardware.py) recomputes means, weights and linear or exponential zero-noise fits, then combines observables with coefficients and phases to form H and S. This is repeated for each omission.

As in [the original analysis](../scripts/data/run_hardware.py), the point matrices are `H_point` and `S_point` from the experiment. The full refit is a cross-check. Its largest absolute difference here was 8.14 × 10⁻⁸. SciPy reported an unestimated covariance for some exponential fits. The original fit selection was retained. The example compares the selected rank to [partitions.json](../data/hardware/partitions.json) and the energy to the independent hardware prefix calculation. [The figure script](../scripts/figures/hardware.py) evaluates the bootstrap matrices at previously selected ranks. It does not select ranks from those draws. See the [hardware attribution](../data/hardware/NOTICE.md).

**Shared solver.** [Algorithm 1](https://arxiv.org/pdf/2612.12031#page=6) is implemented by the original [stair.py](../src/stair_qksd/stair.py). `context` diagonalizes S separately for the point and each omission. `run` computes the contrasts, marks, prefix energies and descent. `state` returns the projected root and original-basis coefficients. `jackknife_sd` uses the selected column of fold energies. The benchmark also computes fidelities, exact errors, comparator rules and filtering statistics. None of these enter the public solver.

## Scientific conventions worth checking

- Section II A describes independent measurement streams. Appendix E and the code also add (αᵢ − E_ref) times the **measured** overlap to the identity-free Hamiltonian. The final shifted H and S therefore share noise even when the two raw streams are independent. The adapters preserve this dependence. The hardware streams can already be correlated at measurement.
- A positive full-data overlap direction can have a nonpositive eigenvalue in an omission. The code can still compute that direction's contrast using the previous rank, but skips a move with an undefined fold energy. This explains, for example, the infinite rank-7 error bar in the H₄ archive. No positive-eigenvalue tolerance or additional test was introduced.
- Appendix E counts 20 molecules with lower, weakly populated states. A strict comparison of stored energies gives 21. Twenty gaps exceed 10⁻⁸ Ha, the scale used for ground-state grouping in [molecules.py](../src/stair_qksd/molecules.py). The extra case is LiF₂, key 4790, with a gap of about 7.65 × 10⁻⁹ Ha. This is a plausible explanation for the count and merits author confirmation. **All 5,000 archived targets** match the lowest stored energy with weight above 10⁻¹⁰. No targets or benchmark data were changed.

To check the last point from the repository root, run

```python
import numpy as np

with np.load("data/molecules/levels.npz") as data:
    starts = data["offsets"][:-1]
    values = data["values"]
    reachable = np.where(data["weights"] > 1e-10, values, np.inf)
    np.testing.assert_array_equal(data["E0"], np.minimum.reduceat(reachable, starts))
    gap = data["E0"] - np.minimum.reduceat(values, starts)
    print(sum(gap > 0), sum(gap > 1e-8), data["key"][(gap > 0) & (gap <= 1e-8)])
```

## Packaging decisions

A single repository keeps the public entry points and the paper scripts on one numerical implementation. The tradeoff is a larger Git checkout for contributors. Both the source distribution and wheel exclude research modules, datasets and figures. Build them with `python -m pip install build` and `python -m build`. Use the wheel in an isolated environment for the smallest installation.

The [Qiskit SQD quickstart](https://qiskit.github.io/qiskit-sqd/guides/quickstart.html) and [fermion API](https://quantum.cloud.ibm.com/docs/en/api/qiskit-addon-sqd/fermion) motivated a seeded measurement example and a named result. SQD bitstrings do not by themselves identify QKSD lags. Like [PySCF's introductory workflows](https://pyscf.org/quickstart) and [FCI kernels](https://pyscf.org/pyscf_api_docs/pyscf.fci.html), STAIR allows upstream arrays to enter directly. [OpenFermion's example](https://quantumai.google/openfermion) and [ground-state interface](https://quantumai.google/reference/python/openfermion/linalg/get_ground_state) illustrate why the energy and coefficients should be accessible together. No quantum SDK is required at runtime.

The [group software page](https://nmayhall-vt.github.io/group_website/software.html) pairs a repository with the scientific use case and publication. [FermiCG](https://github.com/nmayhall-vt/FermiCG), [ADAPT-VQE](https://github.com/mayhallgroup/adapt-vqe) and [CtrlQ](https://github.com/mayhallgroup/ctrlq) informed the separate examples, source installation and [suggested listing](software-page.md).
