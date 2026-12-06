import math

import numpy as np

KEY_MOLECULES = 202611049101

COV = {"H": 0.31, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
       "F": 0.57, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05,
       "Cl": 1.02}
Z = {"H": 1, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Na": 11, "Mg": 12,
     "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17}
ROW1 = ["Li", "Be", "B", "C", "N", "O", "F"]
ROW2 = ["Na", "Mg", "Al", "Si", "P", "S", "Cl"]
TEMPLATES = ["diatomic", "hydride", "ab2", "a2h2", "a2h4", "h_chain", "h_ring", "h_cluster"]
TEMPLATE_P = [0.20, 0.20, 0.12, 0.08, 0.08, 0.12, 0.08, 0.12]

MAX_DIM_FULL = 4900
MAX_DIM_SYM = 2000
N_ACT = (4, 10)
WEIGHT_KEEP = 1e-14
WEIGHT_TARGET = 1e-10


def _core(el):
    z = Z[el]
    return 0 if z <= 2 else (1 if z <= 10 else 5)


def _heavy(rng, p_row1=0.65):
    return str(rng.choice(ROW1)) if rng.random() < p_row1 else str(rng.choice(ROW2))


def draw_spec(index: int) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([KEY_MOLECULES, int(index)]))
    t = str(rng.choice(TEMPLATES, p=TEMPLATE_P))
    stretch = float(rng.uniform(0.85, 1.3) if rng.random() < 0.5 else rng.uniform(1.3, 2.6))
    spec = {"index": int(index), "template": t, "stretch": stretch}
    if t == "diatomic":
        a = _heavy(rng)
        b = "H" if rng.random() < 0.3 else (a if rng.random() < 0.25 else _heavy(rng))
        spec["elements"] = [a, b]
    elif t == "hydride":
        spec["elements"] = [_heavy(rng)]
        spec["k"] = int(rng.choice([2, 3, 4]))
        spec["angle"] = float(rng.uniform(95, 180) if spec["k"] == 2 else rng.uniform(95, 120))
        spec["square"] = bool(spec["k"] == 4 and rng.random() < 0.2)
    elif t == "ab2":
        spec["elements"] = [_heavy(rng), _heavy(rng)]
        spec["angle"] = float(180.0 if rng.random() < 0.4 else rng.uniform(100, 175))
    elif t == "a2h2":
        spec["elements"] = [_heavy(rng, 0.8)]
        spec["trans_bend"] = float(0.0 if rng.random() < 0.6 else rng.uniform(10, 60))
    elif t == "a2h4":
        spec["elements"] = [_heavy(rng, 0.8)]
        spec["angle"] = float(rng.uniform(108, 125))
    else:
        spec["n_h"] = int(rng.choice([4, 6, 8, 10]))
        spec["dimer"] = float(rng.uniform(0.0, 0.3)) if t == "h_chain" else 0.0
    spec["distort"] = float(rng.uniform(0.03, 0.25)) if (t != "h_cluster" and rng.random() < 0.3) else 0.0
    only_h = t.startswith("h_")
    spec["basis"] = str(rng.choice(["sto-3g", "6-31g"], p=[0.5, 0.5] if only_h else [0.8, 0.2]))
    spec["charge_sign"] = int(rng.choice([-1, 1]))
    spec["window_u"] = [float(u) for u in rng.random(2)]
    spec["geom_seed"] = int(rng.integers(2**31))
    return spec


def geometry(spec: dict):
    t, s = spec["template"], spec["stretch"]
    rng = np.random.default_rng(spec["geom_seed"])
    atoms = []
    if t == "diatomic":
        a, b = spec["elements"]
        atoms = [(a, (0, 0, 0)), (b, (0, 0, (COV[a] + COV[b]) * s))]
    elif t == "hydride":
        a, k = spec["elements"][0], spec["k"]
        r = (COV[a] + COV["H"]) * s
        atoms = [(a, (0, 0, 0))]
        if k == 2:
            th = np.radians(spec["angle"]) / 2
            atoms += [("H", (r*np.sin(th), 0, r*np.cos(th))), ("H", (-r*np.sin(th), 0, r*np.cos(th)))]
        elif k == 3:
            g = np.radians(spec["angle"])
            sin_t = min(1.0, np.sqrt((1 - np.cos(g)) * 2 / 3))
            cos_t = np.sqrt(max(0.0, 1 - sin_t**2))
            for ph in (0, 2*np.pi/3, 4*np.pi/3):
                atoms.append(("H", (r*sin_t*np.cos(ph), r*sin_t*np.sin(ph), r*cos_t)))
        elif spec["square"]:
            for ph in (0, np.pi/2, np.pi, 3*np.pi/2):
                atoms.append(("H", (r*np.cos(ph), r*np.sin(ph), 0)))
        else:
            for v in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)):
                atoms.append(("H", tuple(r*np.array(v)/np.sqrt(3))))
    elif t == "ab2":
        a, b = spec["elements"]
        r = (COV[a] + COV[b]) * s
        th = np.radians(spec["angle"]) / 2
        atoms = [(a, (0, 0, 0)), (b, (r*np.sin(th), 0, r*np.cos(th))), (b, (-r*np.sin(th), 0, r*np.cos(th)))]
    elif t == "a2h2":
        a = spec["elements"][0]
        raa, rah = 2*COV[a]*s, (COV[a] + COV["H"])*s
        b = np.radians(spec["trans_bend"])
        atoms = [(a, (0, 0, raa/2)), (a, (0, 0, -raa/2)),
                 ("H", (rah*np.sin(b), 0, raa/2 + rah*np.cos(b))),
                 ("H", (-rah*np.sin(b), 0, -raa/2 - rah*np.cos(b)))]
    elif t == "a2h4":
        a = spec["elements"][0]
        raa, rah = 2*COV[a]*s, (COV[a] + COV["H"])*s
        th = np.radians(spec["angle"]) / 2
        x, z = rah*np.sin(th), raa/2 + rah*np.cos(th)
        atoms = [(a, (0, 0, raa/2)), (a, (0, 0, -raa/2)), ("H", (x, 0, z)), ("H", (-x, 0, z)),
                 ("H", (x, 0, -z)), ("H", (-x, 0, -z))]
    elif t == "h_chain":
        n, d, dl = spec["n_h"], 0.74*s, spec["dimer"]
        z = 0.0
        for i in range(n):
            atoms.append(("H", (0, 0, z)))
            z += d*(1 + dl) if i % 2 else d*(1 - dl)
    elif t == "h_ring":
        n, d = spec["n_h"], 0.74*s
        R = d / (2*np.sin(np.pi/n))
        atoms = [("H", (R*np.cos(2*np.pi*i/n), R*np.sin(2*np.pi*i/n), 0)) for i in range(n)]
    elif t == "h_cluster":
        n, d = spec["n_h"], 0.74*s
        pts = [np.zeros(3)]
        while len(pts) < n:
            base = pts[rng.integers(len(pts))]
            v = rng.normal(size=3); v /= np.linalg.norm(v)
            p = base + v*d*rng.uniform(1.0, 1.4)
            if min(np.linalg.norm(p - q) for q in pts) >= 0.95*d:
                pts.append(p)
        atoms = [("H", tuple(p)) for p in pts]
    if spec["distort"] > 0:
        atoms = [(e, tuple(np.array(x, float) + rng.normal(scale=spec["distort"], size=3))) for e, x in atoms]
    return [(e, tuple(float(c) for c in x)) for e, x in atoms]


def atom_string(atoms):
    return "; ".join(f"{e} {x:.10f} {y:.10f} {z:.10f}" for e, (x, y, z) in atoms)


def pauli_constants(h1, eri, e_core):
    J = np.einsum("pqrr->pq", eri)
    K = np.einsum("prrq->pq", eri)
    h_t = h1 + J - 0.5*K
    lam_t = float(np.sum(np.abs(h_t)))
    n = h1.shape[0]
    lam_v = 0.25*float(np.sum(np.abs(eri)))
    anti = eri - eri.transpose(0, 3, 2, 1)
    p, q, r, s = np.indices((n, n, n, n), sparse=True)
    mask = (p > r) & (s > q)
    lam_v += 0.5*float(np.sum(np.abs(anti)[np.broadcast_to(mask, anti.shape)]))
    alpha = (e_core + float(np.trace(h1)) + 0.5*float(np.einsum("pprr->", eri))
             - 0.25*float(np.einsum("prrp->", eri)))
    return alpha, lam_t + lam_v


def _mol(atoms, basis, charge):
    from pyscf import gto
    mol = gto.M(atom=atom_string(atoms), basis=basis, charge=charge, spin=0, symmetry=True,
                unit="Angstrom", verbose=0)
    if mol.groupname in ("Dooh", "Coov"):
        mol = gto.M(atom=atom_string(atoms), basis=basis, charge=charge, spin=0, symmetry=True,
                    symmetry_subgroup={"Dooh": "D2h", "Coov": "C2v"}[mol.groupname],
                    unit="Angstrom", verbose=0)
    return mol


def _scf(mol):
    from pyscf import scf
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.max_cycle = 300
    mf.kernel()
    if not mf.converged:
        mf = scf.RHF(mol).newton()
        mf.conv_tol = 1e-10
        mf.kernel()
    if not mf.converged:
        return None, "scf_not_converged"
    stable = True
    for _ in range(2):
        mo, _, st, _ = mf.stability(internal=True, external=False, return_status=True)
        if st:
            break
        dm = mf.make_rdm1(mo, mf.mo_occ)
        mf.kernel(dm0=dm)
        if not mf.converged:
            return None, "scf_not_converged"
    else:
        stable = False
    if not stable:
        return None, "rhf_unstable"
    return mf, "ok"


def _string_irreps(n, k, orbsym):
    from pyscf.fci import cistring
    strs = np.asarray(cistring.make_strings(range(n), k), dtype=np.int64)
    ir = np.zeros(len(strs), dtype=np.int64)
    for i, s in enumerate(strs):
        g = 0
        for p in range(n):
            if s >> p & 1:
                g ^= int(orbsym[p])
        ir[i] = g
    return ir


def _windows(mo_e, orbsym, n_frozen_core, n_occ):
    nmo = len(mo_e)
    out = []
    for k_occ in range(1, n_occ - n_frozen_core + 1):
        for k_vir in range(1, nmo - n_occ + 1):
            n = k_occ + k_vir
            if not N_ACT[0] <= n <= N_ACT[1]:
                continue
            lo, hi = n_occ - k_occ, n_occ + k_vir
            if lo > 0 and abs(mo_e[lo] - mo_e[lo-1]) < 1e-5:
                continue
            if hi < nmo and abs(mo_e[hi] - mo_e[hi-1]) < 1e-5:
                continue
            na = math.comb(n, k_occ)
            if na*na > MAX_DIM_FULL:
                continue
            ir = _string_irreps(n, k_occ, orbsym[lo:hi])
            dim_sym = int(np.sum(ir[:, None] ^ ir[None, :] == 0))
            if dim_sym > MAX_DIM_SYM:
                continue
            out.append((k_occ, k_vir, dim_sym))
    return out


def build(spec: dict) -> dict:
    from pyscf import ao2mo
    from pyscf.fci import direct_spin1
    from pyscf.scf import hf_symm

    atoms = geometry(spec)
    nuc = sum(Z[e] for e, _ in atoms)
    charge = 0 if nuc % 2 == 0 else spec["charge_sign"]
    try:
        mol = _mol(atoms, spec["basis"], charge)
    except Exception as exc:
        return {"reject": f"mol_error:{type(exc).__name__}"}
    if mol.nelectron < 4:
        return {"reject": "too_few_electrons"}
    mf, why = _scf(mol)
    if mf is None:
        return {"reject": why}
    mo_e = np.asarray(mf.mo_energy, float)
    C = mf.mo_coeff
    orbsym = np.asarray(hf_symm.get_orbsym(mol, C), dtype=np.int64)
    n_occ = mol.nelectron // 2
    n_core = sum(_core(e) for e, _ in atoms)
    wins = _windows(mo_e, orbsym, n_core, n_occ)
    if not wins:
        return {"reject": "no_active_window"}
    sizes = sorted({a + b for a, b, _ in wins})
    u1, u2 = spec["window_u"]
    n_act = sizes[min(int(u1*len(sizes)), len(sizes)-1)]
    opts = [w for w in wins if w[0] + w[1] == n_act]
    k_occ, _, _ = opts[min(int(u2*len(opts)), len(opts)-1)]
    n_fr = n_occ - k_occ
    occ, act = list(range(n_fr)), list(range(n_fr, n_fr + n_act))
    hcore = mf.get_hcore()
    h1 = C[:, act].T @ hcore @ C[:, act]
    if occ:
        dm_core = 2.0*C[:, occ] @ C[:, occ].T
        vj, vk = mf.get_jk(mol, dm_core)
        h1 = h1 + C[:, act].T @ (vj - 0.5*vk) @ C[:, act]
        e_core = mol.energy_nuc() + float(np.einsum("ij,ji", dm_core, hcore + 0.5*(vj - 0.5*vk)))
    else:
        e_core = float(mol.energy_nuc())
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C[:, act]), n_act)
    sym = orbsym[n_fr:n_fr + n_act]

    nel = (k_occ, k_occ)
    na = math.comb(n_act, k_occ)
    addr, h0 = direct_spin1.pspace(h1, eri, n_act, nel, np=na*na)
    addr = np.asarray(addr)
    ir = _string_irreps(n_act, k_occ, sym)
    det_ir = (ir[:, None] ^ ir[None, :]).ravel()
    keep_pos = np.flatnonzero(det_ir[addr] == 0)
    hb = np.asarray(h0)[np.ix_(keep_pos, keep_pos)]
    hb = 0.5*(hb + hb.T) + e_core*np.eye(len(keep_pos))
    hf_pos = int(np.flatnonzero(addr[keep_pos] == 0)[0])
    vals, vecs = np.linalg.eigh(hb)
    w = vecs[hf_pos, :]**2
    e_ref = float(hb[hf_pos, hf_pos])
    if abs(e_ref - mf.e_tot) > 1e-6:
        return {"reject": "e_ref_mismatch"}
    reach = w > WEIGHT_TARGET
    e0 = float(vals[reach].min())
    ground = reach & (np.abs(vals - e0) < 1e-8)
    keep = w > WEIGHT_KEEP
    alpha_i, lam = pauli_constants(h1, eri, e_core)
    homo, lumo = mo_e[n_occ-1], mo_e[n_occ] if n_occ < len(mo_e) else np.nan
    return {
        "spec": spec, "atoms": atoms, "charge": int(charge), "n_atoms": len(atoms),
        "formula": formula(atoms), "basis": spec["basis"],
        "topgroup": mol.topgroup, "groupname": mol.groupname,
        "n_elec_total": int(mol.nelectron), "n_mo": int(len(mo_e)),
        "n_frozen": int(n_fr), "n_active": int(n_act), "n_elec_active": int(2*k_occ),
        "qubits": int(2*n_act), "dim_full": int(na*na), "dim_sym": int(len(keep_pos)),
        "e_rhf": float(mf.e_tot), "homo_lumo_gap": float(lumo - homo),
        "values": vals[keep].astype(float), "weights": w[keep].astype(float),
        "e_ref": e_ref, "E0": e0, "p0": float(w[ground].sum()),
        "block_min": float(vals[0]), "block_norm": float(np.max(np.abs(vals))),
        "n_reachable": int(reach.sum()),
        "alpha_i": float(alpha_i), "lam": float(lam), "e_core": float(e_core),
    }


def formula(atoms):
    from collections import Counter
    c = Counter(e for e, _ in atoms)
    order = sorted(c, key=lambda e: (e == "H", Z[e]))
    return "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in order)
