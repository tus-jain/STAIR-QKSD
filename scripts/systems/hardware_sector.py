import json

import numpy as np

from stair_qksd.hardware import load_inputs
from stair_qksd.store import DATA


def sector_matrix(labels, coeffs):
    active = [i for i in range(len(labels[0])) if any(label[-1 - i] != "I" for label in labels)]
    compact = {old: new for new, old in enumerate(active)}
    edges = {}
    for label, coeff in zip(labels, coeffs):
        support = [i for i, ch in enumerate(reversed(label)) if ch != "I"]
        chars = [label[-1 - i] for i in support]
        if len(support) != 2 or chars[0] != chars[1] or chars[0] not in "XYZ":
            raise ValueError(label)
        edge = tuple(sorted(compact[i] for i in support))
        edges.setdefault(edge, {"X": 0j, "Y": 0j, "Z": 0j})[chars[0]] += coeff
    n = len(active)
    H = np.zeros((n, n))
    for (a, b), t in edges.items():
        for site in range(n):
            H[site, site] += np.real(t["Z"]) * (-1.0 if site in (a, b) else 1.0)
        H[a, b] += np.real(t["X"] + t["Y"])
        H[b, a] += np.real(t["X"] + t["Y"])
    return H


def main():
    item, _, _ = load_inputs()
    H = sector_matrix(item["pauli_labels"], item["pauli_coeffs"])
    values = np.linalg.eigvalsh(H)
    out = {"states": len(H), "E0": float(values[0]), "E_max": float(values[-1]),
           "norm_H": float(max(abs(values[0]), abs(values[-1])))}
    (DATA / "hardware" / "sector.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
