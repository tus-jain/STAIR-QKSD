import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np

from stair_qksd.hardware import M
from stair_qksd.linalg import hermitize
from stair_qksd.store import DATA


def main(repo):
    spec = importlib.util.spec_from_file_location("krylov_utils", Path(repo) / "utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    if not hasattr(utils.np, "infty"):
        utils.np.infty = utils.np.inf
    with np.load(DATA / "hardware" / "matrices.npz", allow_pickle=False) as z:
        H, S = z["H_point"], z["S_point"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        threshold, _, _ = utils.optimize_threshold(M, H, S, 0, fit_tol=0.5, init_threshold=1e-8, skip_D=0,
                                                   dimn_scaling=1)
    kept = int(np.count_nonzero(np.linalg.eigvalsh(hermitize(S)) > M * threshold))
    print(f"cutoff of the public optimization routine keeps {kept} overlap eigenvectors")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.environ["KRYLOV_REPO"])
