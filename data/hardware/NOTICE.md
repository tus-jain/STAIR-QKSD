(C) Copyright 2024 IBM

Any modifications or derivative works of this code must retain this
copyright notice, and modified files need to carry a notice indicating
that they have been altered from the originals.

This code is associated to the paper "Diagonalization of large many-body Hamiltonians on a quantum processor" [https://arxiv.org/abs/2407.14431](https://arxiv.org/abs/2407.14431).

---

The files in this folder were extracted from the repository https://github.com/wmkirby1/krylov-experiment-data-processing at commit 2d858bf48e65ebaf28e802fa41109d922dd88c2c (folder k1_57q_expt_11172023_130221) by scripts/systems/hardware_inputs.py. inputs.json and matrices.npz are rearranged copies of the published Hamiltonian terms, Krylov matrices and bootstrap matrices. twirls.npz holds the readout-corrected expectation value of each twirl, computed from the published raw counts and readout calibrations as in the original processing. The zero-noise extrapolation in src/stair_qksd/hardware.py follows cell 12 of bootstrap_postprocessing.ipynb in that repository. sector.json and partitions.json were computed by this repository.
