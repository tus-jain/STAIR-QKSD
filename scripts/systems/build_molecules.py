import concurrent.futures as cf
import sys

import pandas as pd

from stair_qksd import molecules as mol
from stair_qksd.store import DATA, save_levels

N_TARGET = 5000
N_TRY = 14000
P0_MIN = 0.01
NREACH_MIN = 30
CATALOG = ("formula", "topgroup", "qubits", "p0", "lam")


def one(i):
    spec = mol.draw_spec(i)
    try:
        r = mol.build(spec)
    except Exception as exc:
        r = {"reject": f"error:{type(exc).__name__}"}
    if "reject" not in r:
        if r["p0"] < P0_MIN:
            r["reject"] = "p0<1%"
        elif r["n_reachable"] < NREACH_MIN:
            r["reject"] = "n_reachable<30"
    return i, spec, r


def main(n_try=N_TRY, workers=6):
    records, catalog = {}, []
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, spec, r in ex.map(one, range(n_try), chunksize=8):
            row = {"key": i, "template": spec["template"], "stretch": spec["stretch"], "basis": spec["basis"],
                   "distort": spec["distort"], "status": r.get("reject", "accepted")}
            row.update({name: r[name] for name in CATALOG if name in r})
            catalog.append(row)
            if row["status"] == "accepted":
                records[i] = r
    keep = sorted(records)[:N_TARGET]
    catalog = pd.DataFrame(catalog).sort_values("key")
    catalog = catalog[catalog.key.isin(keep)][["key", "template", "stretch", "basis", *CATALOG]].copy()
    (DATA / "molecules").mkdir(parents=True, exist_ok=True)
    catalog.to_csv(DATA / "molecules" / "catalog.csv", index=False, float_format="%.10g")
    save_levels(DATA / "molecules" / "levels.npz",
                {i: {**records[i], "norm_H": records[i]["block_norm"]} for i in keep})
    print(f"{len(keep)} molecules", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
