import sys
from multiprocessing import Pool

import pandas as pd

from stair_qksd import subspace_methods as sm
from stair_qksd.store import DATA


def job(args):
    return sm.evaluate(*args)


def main(method, workers=3):
    systems = sm.systems(method)
    jobs = [(method, s, n, r) for s in systems for n in sm.SHOTS[method] for r in range(sm.REPEATS[method])]
    with Pool(int(workers)) as pool:
        rows = list(pool.imap(job, jobs, chunksize=16))
    (DATA / "subspace_methods").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DATA / "subspace_methods" / f"{method}.csv.gz", index=False, float_format="%.10g")
    print(f"{method}: {len(systems)} systems, {len(rows)} calculations", flush=True)


if __name__ == "__main__":
    for method in (sys.argv[1:] or sm.METHODS):
        main(method)
