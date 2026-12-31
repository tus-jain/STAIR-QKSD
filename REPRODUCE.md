# Reproduce the STAIR paper

The [software quickstart](README.md) uses a separate, smaller environment. This guide covers the following paper.

> T. K. Jain and N. J. Mayhall, *As low as possible, but no lower: reliable ground-state energies from noisy quantum Krylov subspace diagonalization*, [arXiv:2612.12031](https://arxiv.org/abs/2612.12031) (2026).

Statistically Tested Adaptive Increase in Rank (STAIR) chooses the thresholding rank in quantum Krylov subspace diagonalization (QKSD). It tests the energy of each overlap eigenvector and each drop in the energy against their own noise, estimated with a jackknife over the measurement batches. This repository contains the code and stored data for the figures, tables and reported statistics.

## Exact arXiv v1 snapshot

The original public revision is [3146b5ea88f4bb08d7f8c35f3290ca4272fd0e67](https://github.com/tus-jain/STAIR-QKSD/tree/3146b5ea88f4bb08d7f8c35f3290ca4272fd0e67). The local tag `paper-arxiv-v1` points to that commit. The hash works without the tag. In a clone with that revision, create a separate checkout so regenerated files stay out of your working tree.

```bash
git worktree add --detach ../STAIR-arxiv-v1 3146b5ea88f4bb08d7f8c35f3290ca4272fd0e67
cd ../STAIR-arxiv-v1
```

The snapshot predates the package. For the [public API comparisons](docs/validation.md), use the package checkout instead. Both checkouts support the workflow below.

## Installation

The paper used Python 3.14.2. Run these commands from the paper checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduction

```bash
./reproduce.sh
```

This regenerates all figures in `figures/` and prints the tables and reported statistics from the stored data in `data/`. Fig. 1 is rendered from its SVG source with headless Chrome or Chromium, which is found automatically or set with `CHROME_BIN=/path/to/chrome`.

The external optimizer check needs a separate data repository and is run manually below. To run a single script, set the import path from the repository root.

```bash
export PYTHONPATH=src:.
python scripts/figures/headline.py
```

## Contents

| Paper item | Script | Output |
|---|---|---|
| Fig. 1, overview | `scripts/figures/render_overview.sh` | `figures/fig1_overview2026.pdf` |
| Fig. 2, success and large errors | `scripts/figures/headline.py` | `figures/fig2_headline2026.pdf` |
| Fig. 3, error distributions | `scripts/figures/curves.py molecules` | `figures/fig3_curves2026.pdf` |
| Fig. 4, groups of calculations | `scripts/figures/groups.py` | `figures/fig4_groups2026.pdf` |
| Fig. 5, STAIR against each rule | `scripts/figures/head_to_head.py` | `figures/fig5_headtohead2026.pdf` |
| Fig. 6, Fig. 14 and Table I, common molecules | `scripts/figures/common_molecules.py` | `figures/fig_real2026.pdf`, `figures/figR_real_curves2026.pdf` |
| Figs. 7–9, Figs. 15 and 16 and Table III, hardware data | `scripts/figures/hardware.py` | `figures/figH1_ranks2026.pdf`, `figures/figH2_rules2026.pdf`, `figures/figH3_sign2026.pdf`, `figures/figH_partitions.pdf`, `figures/figH_signed.pdf` |
| Fig. 10, Appendix A, energy descents | `scripts/figures/walks.py` | `figures/fig6_walks2026.pdf` |
| Fig. 11 and Table IV, Appendix B, constants of STAIR, and the Student-t margin of Appendix C | `scripts/figures/constants.py` | `figures/figE_constants.pdf` |
| Fig. 12, Appendix E, benchmark molecules | `scripts/figures/molecules.py` | `figures/figB_molecules.pdf` |
| Fig. 13, paired comparison | `scripts/figures/paired.py` | `figures/fig5_paired2026.pdf` |
| Fig. 17, spin and lattice models | `scripts/figures/curves.py spin_models` | `figures/figS_spin2026.pdf` |
| Tables II, VI and VII, and the numbers of Sec. III and Appendices A, D, E, H and J | `scripts/analysis/benchmark_tables.py` | printed |
| Sec. II E and Appendix C, the margin z<sub>M</sub> | `scripts/analysis/margins.py` | printed |
| Appendix I, unitary QKSD | `scripts/analysis/uqksd.py` | printed |
| Sec. IV B, cutoff of the public optimization routine | `scripts/analysis/hardware_cutoff.py` | printed |

Each figure script also prints the numbers quoted in the text for that figure.

### Revised manuscript

The revised manuscript adds Sec. V and Appendix J, which run STAIR unchanged on quantum Lanczos (QLanczos), quantum subspace expansion (QSE) and a nonorthogonal quantum eigensolver (NOQE), and redraws six figures. Its figure and table numbers are used below. `reproduce.sh` also runs these scripts.

| Revised-manuscript item | Script | Output |
|---|---|---|
| Fig. 3, success and false low energies against the number of shots, the Krylov dimension and the noise scale Q | `scripts/figures/shots_dimension.py` | `figures/figN3_shots_M.pdf` |
| Fig. 4, success and large-error rates of each rule on the six common molecules | `scripts/figures/common_molecules_bars.py` | `figures/figN4_common_molecules.pdf` |
| Fig. 5, energy error at each rank and rank returned by each rule, hardware data | `scripts/figures/hardware_band.py` | `figures/figH1_ranks_merged.pdf` |
| Fig. 6, large errors and sign of the errors, hardware data | `scripts/figures/hardware_bars.py` | `figures/figN5_hardware.pdf` |
| Fig. 7, STAIR against the published rule of each other subspace method | `scripts/figures/subspace_methods.py` | `figures/figN6_family.pdf` |
| Fig. 15, paired comparisons of STAIR with each other rule, hardware data | `scripts/figures/hardware_paired.py` | `figures/figN15_hardware_paired.pdf` |
| Table VI, all 159,936 benchmark calculations | `scripts/analysis/benchmark_tables.py` | printed |
| Table IX and the numbers of Sec. V and Appendix J | `scripts/analysis/subspace_methods.py` | printed |

The bases, the noise, the published rules and one calculation with every rule are in `src/stair_qksd/subspace_methods.py`.

STAIR is implemented in `src/stair_qksd/stair.py` (`context` and `run`). The measurement model is in `src/stair_qksd/measurement.py`, the other rules are in `src/stair_qksd/comparators.py`, and one benchmark calculation, with every rule, is `evaluate` in `src/stair_qksd/benchmark.py`.

## Data

- `data/molecules/`: the 5,000 benchmark molecules, as the energies and reference weights of the reachable eigenstates (`levels.npz`) and their catalog (`catalog.csv`).
- `data/spin_models/`: the 1,981 spin and lattice models, in the same form.
- `data/benchmark/`: every benchmark calculation, with the energy error of each rule.
- `data/common_molecules/`: the six common molecules (`systems.json`) and their 6,000 calculations.
- `data/walks/`: the 3,000 NH<sub>3</sub> calculations and the two energy descents of Fig. 10.
- `data/constants/`: the calculations of Appendices B and C.
- `data/uqksd/`: the unitary QKSD calculations of Appendix I.
- `data/overview/`: the example calculation of Fig. 1.
- `data/hardware/`: the hardware data of Sec. IV. See below.
- `data/subspace_methods/`: the QLanczos, QSE and NOQE calculations of Sec. V of the revised manuscript, with the energy error of each rule in units of chemical accuracy from the noise-free subspace energy. `system` is the molecule key of `data/molecules/` for QLanczos and the molecule for QSE and NOQE, and `setting` is the imaginary time step in Ha<sup>-1</sup> for QLanczos and the stretch factor for QSE and NOQE.

Arrays are stored as NPZ, tables as CSV and metadata as JSON.

These optional commands overwrite derived files and take several hours. Use a disposable copy to regenerate the data from scratch.

```bash
export PYTHONPATH=src:.
python scripts/systems/build_molecules.py          # PySCF, about 12 minutes on 5 cores
python scripts/systems/build_spin_models.py        # about 1 hour on 2 cores
python scripts/systems/build_common_molecules.py   # PySCF and OpenFermion
python scripts/data/run_benchmark.py spin_models
python scripts/data/run_benchmark.py molecules     # about 1.5 hours on 7 cores
python scripts/data/run_common_molecules.py
python scripts/data/run_walks.py
python scripts/data/run_constants.py               # about 45 minutes on 3 cores
python scripts/data/run_uqksd.py
python scripts/data/run_overview_example.py
python scripts/data/run_subspace_methods.py     # PySCF, about 5 minutes on 3 cores
```

## Hardware data

The hardware data of Sec. IV are from the experiment of Yoshioka et al., *Nat. Commun.* **16**, 5014 (2025), published at <https://github.com/wmkirby1/krylov-experiment-data-processing> (DOI 10.5281/zenodo.15199521) under the Apache License 2.0, a copy of which is in `data/hardware/LICENSE`. The following files in `data/hardware/` come from experiment `k1_57q_expt_11172023_130221` in that repository.

- `inputs.json` contains the Pauli terms of the Hamiltonian and of the measured observables, read from the notebook `bootstrap_postprocessing.ipynb`.
- `matrices.npz` contains the measured matrices (`H_point`, `S_point`) and the 960 bootstrap resamples (`H_boot`, `S_boot`).
- `twirls.npz` contains the readout-corrected expectation values of every observable, for each twirl, lag and noise level, computed from the raw counts.
- `sector.json` lists the lowest and highest energies in the sector with one flipped spin.
- `partitions.json` lists the ranks of the rules on the measured matrices and of STAIR on the consecutive and the 100 random divisions of the twirls into batches.

To rebuild them, use a fresh clone of the data repository at commit `2d858bf48e65ebaf28e802fa41109d922dd88c2c` as recorded in [NOTICE.md](data/hardware/NOTICE.md). The importer checks out files in that external clone. Run the following from the paper checkout.

```bash
export PYTHONPATH=src:.
python scripts/systems/hardware_inputs.py /path/to/krylov-experiment-data-processing
python scripts/systems/hardware_sector.py
python scripts/data/run_hardware.py                # about 1.5 hours on 4 cores
```

`hardware_inputs.py` reads the notebook as text and does not run it. The pickled raw counts are read with an unpickler that accepts only built-in, NumPy and Qiskit `Counts` types, and the readout calibrations are parsed without unpickling.

`python scripts/analysis/hardware_cutoff.py /path/to/krylov-experiment-data-processing` imports `utils.py` of that repository and runs its `optimize_threshold` on the measured matrices.

## Runtime

`reproduce.sh` takes about two minutes on a laptop. The first run of Matplotlib on macOS builds its font cache, which can take much longer.

## License and citation

MIT License, except for the hardware data in `data/hardware/` (Apache License 2.0). Please cite the paper above. Citation metadata are in `CITATION.cff`.
