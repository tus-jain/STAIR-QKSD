import json
import sys
from multiprocessing import Pool

import numpy as np

from stair_qksd import hardware as hw
from stair_qksd.store import DATA

_INPUTS = {}


def inputs():
    if not _INPUTS:
        _INPUTS["item"], _INPUTS["raw"], _INPUTS["matrices"] = hw.load_inputs()
    return _INPUTS["item"], _INPUTS["raw"]


def run(draw):
    item, raw = inputs()
    m = _INPUTS["matrices"]
    H, S, H_f, S_f = hw.folds(item, raw, hw.partition(draw))
    # Every rule receives the published matrices; STAIR adds the refitted leave-one-out matrices.
    rank, _ = hw.stair_rank(m["H_point"], m["S_point"], H_f, S_f)
    out = {"rank": int(rank)}
    if draw is None:
        out["max_difference_from_published"] = float(max(np.max(np.abs(H - m["H_point"])),
                                                          np.max(np.abs(S - m["S_point"]))))
    return out


def main(workers=7):
    item, _ = inputs()
    sector = json.loads((DATA / "hardware" / "sector.json").read_text())
    m = _INPUTS["matrices"]
    lam_pauli = float(np.sum(np.abs(item["pauli_coeffs"])))
    ranks = hw.rule_ranks(m["H_point"], m["S_point"], lam_pauli, sector["norm_H"])
    with Pool(workers) as pool:
        results = pool.map(run, [None] + list(range(hw.PARTITIONS)))
    out = {"rule_ranks": ranks, "contiguous": results[0], "random": results[1:]}
    (DATA / "hardware" / "partitions.json").write_text(json.dumps(out, indent=1))
    print("ranks on the measured matrices:", ranks, "STAIR, consecutive batches:", results[0]["rank"], flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
