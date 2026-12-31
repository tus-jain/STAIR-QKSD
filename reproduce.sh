#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"
export PYTHONPATH="$root/src:$root"
export MPLBACKEND=Agg
export VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"

bash scripts/figures/render_overview.sh
"$py" scripts/figures/headline.py
"$py" scripts/figures/curves.py molecules
"$py" scripts/figures/groups.py
"$py" scripts/figures/head_to_head.py
"$py" scripts/figures/common_molecules.py
"$py" scripts/figures/hardware.py
"$py" scripts/figures/walks.py
"$py" scripts/figures/constants.py
"$py" scripts/figures/molecules.py
"$py" scripts/figures/paired.py
"$py" scripts/figures/curves.py spin_models
"$py" scripts/analysis/benchmark_tables.py
"$py" scripts/analysis/margins.py
"$py" scripts/analysis/uqksd.py
"$py" scripts/figures/shots_dimension.py
"$py" scripts/figures/common_molecules_bars.py
"$py" scripts/figures/hardware_band.py
"$py" scripts/figures/hardware_bars.py
"$py" scripts/figures/hardware_paired.py
"$py" scripts/figures/subspace_methods.py
"$py" scripts/analysis/subspace_methods.py
