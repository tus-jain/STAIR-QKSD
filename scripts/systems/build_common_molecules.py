import json

import numpy as np

from stair_qksd.common_molecules import FROZEN, SYSTEMS, build, geometry
from stair_qksd.store import DATA


def main():
    out = {}
    for key, spec in SYSTEMS.items():
        r = build(geometry(spec["molecule"], spec["stretch"]), FROZEN[spec["molecule"]])
        out[key] = {**spec, "values": r["values"].tolist(), "weights": r["weights"].tolist(), "e_ref": r["e_ref"],
                    "alpha_i": r["alpha_i"], "lam": r["lam"], "qubits": r["qubits"]}
        print(f"{key}: {r['qubits']} qubits, p0 {r['weights'][np.argmin(r['values'])]:.2f}", flush=True)
    (DATA / "common_molecules").mkdir(parents=True, exist_ok=True)
    (DATA / "common_molecules" / "systems.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
