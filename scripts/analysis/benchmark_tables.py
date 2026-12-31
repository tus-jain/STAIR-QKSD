import numpy as np
import pandas as pd

from scripts.figures.common import absx, benchmark, infid
from stair_qksd.store import DATA

RULES = [("STAIR", "STAIR"), ("overlap_bound", "Overlap-bound cutoff"), ("joint_exact", "Joint-bound cutoff (exact ||H||)"),
         ("joint_lambda", "Joint-bound cutoff (lambda)"), ("trace", "Trace criterion"), ("auto_tot3", "AutoThresholding"),
         ("best", "Best achievable rank")]
AUTO = [f"auto_{frame}{r}" for frame in ("tot", "ref") for r in (1, 3, 5)]
HEURISTICS = ["norm_largest", "norm_top5", "norm_above", "reference_largest", "reference_top5", "reference_above"]


def shortfall(x, p):
    x = np.sort(x)
    return float(x[int(np.floor(p / 100 * len(x))):].mean())


def row(d, m):
    a = absx(d, m)
    fin = np.where(np.isfinite(a), a, 1e12)
    x = d[f"x_{m}"].to_numpy(float)
    I = infid(d, m)
    return {"median": np.median(fin), "success": 100 * np.mean(a <= 1), "gt100": int(np.sum(a > 100)),
            "below": int(np.sum(x < -1)), "p90": np.percentile(fin, 90), "ES90": shortfall(fin, 90),
            "I_median": np.median(I), "I_le10": 100 * np.mean(I <= 10), "I_gt90": int(np.sum(I > 90)),
            "I_p90": np.percentile(I, 90)}


def table(d, title):
    print(title)
    print("rule: median |x|, success (%), |x|>100, x<-1, p90, ES90 | median I, I<=10% (%), I>90%, p90 I")
    for m, name in RULES:
        r = row(d, m)
        print(f"{name}: {r['median']:.3g}, {r['success']:.1f}, {r['gt100']:,}, {r['below']:,}, {r['p90']:.3g}, "
              f"{r['ES90']:.3g} | {r['I_median']:.3g}, {r['I_le10']:.1f}, {r['I_gt90']:,}, {r['I_p90']:.3g}")


def q_table(mol, spin):
    print("Table: success / |x|>10 (%) by the noise scale Q")
    for name, d, edges, labels in (
            ("Molecules", mol, [0.5, 1, 2, 4, 8, np.inf], ["0.5-1", "1-2", "2-4", "4-8", ">8"]),
            ("Spin and lattice", spin, [0, 0.5, 1, 2], ["<0.5", "0.5-1", "1-2"])):
        q = d.Q
        print(f"{name}: median Q {np.median(q):.2f}, range {q.min():.2f}-{q.max():.2f}")
        for lab, lo, hi in zip(labels, edges[:-1], edges[1:]):
            g = d[(q > lo) & (q <= hi)]
            parts = [f"{100*np.mean(absx(g, m) <= 1):.1f} / {100*np.mean(absx(g, m) > 10):.1f}"
                     for m in ("STAIR", "overlap_bound")]
            print(f"  Q {lab}: {len(g):,} calculations, STAIR {parts[0]}, overlap-bound cutoff {parts[1]}")


def appendix_numbers(mol):
    print("AutoThresholding settings")
    for m in AUTO:
        a = absx(mol, m)
        print(f"  {m}: success {100*np.mean(a <= 1):.1f}%, |x|>10 {int(np.sum(a > 10)):,}, "
              f"x<-1 {int(np.sum(mol[f'x_{m}'] < -1)):,}")
    best = max(AUTO, key=lambda m: np.mean(absx(mol, m) <= 1))
    print(f"  best by success: {best}")
    print("Eigenvector heuristics")
    for m in HEURISTICS:
        a = absx(mol, m)
        print(f"  {m}: success {100*np.mean(a <= 1):.1f}%, |x|>10 {int(np.sum(a > 10)):,}")
    low = mol.lowest_loading
    print(f"Diagonal loading, lowest eigenvalue of the loaded GEVP: success {100*np.mean(np.abs(low) <= 1):.1f}%, "
          f"x<-1 {int(np.sum(low < -1)):,}, smallest x {np.nanmin(low):.2f}")
    print(f"Diagonal loading, energy of its state with the measured matrices: success "
          f"{100*np.mean(absx(mol, 'loading') <= 1):.1f}%, x<-1 {int(np.sum(mol.x_loading < -1)):,}")
    print(f"Overlap-only loading: lowest root below E0 by more than the target in "
          f"{100*np.mean(mol.lowest_loading_S < -1):.1f}%, state success {100*np.mean(absx(mol, 'loading_S') <= 1):.1f}%")


def text_numbers(mol, spin):
    full = pd.read_csv(DATA / "benchmark" / "molecules.csv.gz", usecols=["key", "slot", "n_c", "n_h"])
    levels = np.load(DATA / "molecules" / "levels.npz")["key"]
    print(f"molecules: {len(levels)}, with calculations {full.key.nunique()}, calculations {len(full):,}, "
          f"kept {len(mol):,} from {mol.key.nunique():,} molecules")
    ratio = full.groupby("key").apply(lambda g: (g.n_h / g.n_c).iloc[0], include_groups=False)
    print(f"n_h/n_c: {ratio.min():.1f}-{ratio.max():.0f}, median {np.median(ratio):.1f}")
    print(f"spin models: kept calculations {len(spin):,} from {spin.key.nunique():,} models")
    print(f"|x|>100, AutoThresholding over STAIR: {np.sum(absx(mol, 'auto_tot3') > 100) / np.sum(absx(mol, 'STAIR') > 100):.0f}x")
    for name, d in (("molecules", mol), ("spin models", spin)):
        for m in ("first_gap", "deepest_mark", "lowest_bound", "STAIR"):
            a = absx(d, m)
            print(f"  {name}, {m}: success {100*np.mean(a <= 1):.1f}%, |x|>10 {int(np.sum(a > 10))}, "
                  f"|x|>100 {int(np.sum(a > 100))}, x<-1 {int(np.sum(d[f'x_{m}'] < -1))}")
    a = absx(spin, "STAIR")
    print(f"spin models: median |x| of the STAIR misses {np.median(a[a > 1]):.1f}")
    xs = absx(mol, "STAIR")
    for m in ("auto_tot3", "joint_exact", "joint_lambda", "overlap_bound", "trace"):
        with np.errstate(invalid="ignore"):
            diff = absx(mol, m) - xs
        print(f"  STAIR vs {m}: better by >100 in {100*np.mean(diff > 100):.1f}%, worse by >100 in "
              f"{100*np.mean(diff < -100):.3f}%")


def main():
    mol = benchmark("molecules")
    spin = benchmark("spin_models")
    cat = pd.read_csv(DATA / "molecules" / "catalog.csv")[["key", "lam"]].rename(columns={"lam": "lam_cat"})
    mol = mol.merge(cat, on="key")
    mol["Q"] = mol.lam_cat * 1e-3 / 1.6e-3 * np.sqrt(mol.n_c / mol.n_h)
    scat = pd.read_csv(DATA / "spin_models" / "catalog.csv")[["key", "lam", "W"]]
    spin = spin.merge(scat, on="key")
    spin["Q"] = spin.lam / spin.W * np.sqrt(spin.n_c / spin.n_h)
    table(mol, f"Table: benchmark molecules, {len(mol):,} calculations")
    table(spin, f"Table: spin and lattice models, {len(spin):,} calculations")
    full = pd.read_csv(DATA / "benchmark" / "molecules.csv.gz", low_memory=False)
    table(full, f"Table: all benchmark molecules, {len(full):,} calculations")
    q_table(mol, spin)
    appendix_numbers(mol)
    text_numbers(mol, spin)


if __name__ == "__main__":
    main()
