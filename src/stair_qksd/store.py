from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

SCALARS = ("e_ref", "alpha_i", "lam", "norm_H", "E0", "p0")


def save_levels(path, records):
    keys = sorted(records)
    values = [np.asarray(records[k]["values"], float) for k in keys]
    weights = [np.asarray(records[k]["weights"], float) for k in keys]
    arrays = {"key": np.asarray(keys, dtype=np.int64),
              "offsets": np.concatenate([[0], np.cumsum([len(v) for v in values])]).astype(np.int64),
              "values": np.concatenate(values), "weights": np.concatenate(weights)}
    for name in SCALARS:
        if name in records[keys[0]]:
            arrays[name] = np.asarray([float(records[k][name]) for k in keys])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_levels(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in z.files}
    off = arrays["offsets"]
    out = {}
    for i, k in enumerate(arrays["key"]):
        rec = {"values": arrays["values"][off[i]:off[i + 1]].copy(),
               "weights": arrays["weights"][off[i]:off[i + 1]].copy()}
        for name in SCALARS:
            if name in arrays:
                rec[name] = float(arrays[name][i])
        out[int(k)] = rec
    return out
