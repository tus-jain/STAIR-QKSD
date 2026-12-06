import math

import numpy as np

FROZEN = {"H2O": 1, "NH3": 1, "CH4": 1, "N2": 2, "CO": 2, "LiH": 1}
SYSTEMS = {
    "H2O_1.5": {"molecule": "H2O", "stretch": 1.5, "M": 32, "n_c": 10**6, "seed": 1},
    "CO_1.5": {"molecule": "CO", "stretch": 1.5, "M": 64, "n_c": 10**6, "seed": 41},
    "CH4_1.5": {"molecule": "CH4", "stretch": 1.5, "M": 48, "n_c": 10**5, "seed": 21},
    "N2_1.5": {"molecule": "N2", "stretch": 1.5, "M": 64, "n_c": 10**5, "seed": 31},
    "NH3_1.0": {"molecule": "NH3", "stretch": 1.0, "M": 16, "n_c": 10**5, "seed": 10},
    "LiH_1.0": {"molecule": "LiH", "stretch": 1.0, "M": 16, "n_c": 10**4, "seed": 60},
}


def _hydrides(center, r, dirs):
    return "; ".join([center] + [f"H {r*a:.10f} {r*b:.10f} {r*c:.10f}" for a, b, c in dirs])


def geometry(name, s):
    if name == "H2O":
        r, th = 0.958 * s, math.radians(104.5)
        return f"O 0 0 0; H {r:.10f} 0 0; H {r*math.cos(th):.10f} {r*math.sin(th):.10f} 0"
    if name == "NH3":
        r, c = 1.012 * s, math.cos(math.radians(106.7))
        z = math.sqrt((1 + 2 * c) / 3)
        rho = math.sqrt(1 - z * z)
        dirs = [(rho * math.cos(2 * math.pi * k / 3), rho * math.sin(2 * math.pi * k / 3), -z) for k in range(3)]
        return _hydrides("N 0 0 0", r, dirs)
    if name == "CH4":
        dirs = [np.asarray(v, float) / np.linalg.norm(v) for v in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
        return _hydrides("C 0 0 0", 1.087 * s, dirs)
    if name == "N2":
        return f"N 0 0 0; N 0 0 {1.098*s:.10f}"
    if name == "CO":
        return f"C 0 0 0; O 0 0 {1.128*s:.10f}"
    if name == "LiH":
        return f"Li 0 0 0; H 0 0 {1.595*s:.10f}"
    raise KeyError(name)


def build(atom, n_frozen):
    import openfermion as of
    from openfermion.chem.molecular_data import spinorb_from_spatial
    from openfermion.ops.representations import get_active_space_integrals
    from pyscf import ao2mo, fci, gto, scf
    from pyscf.fci import cistring

    mol = gto.M(atom=atom, basis="sto-3g", unit="Angstrom", spin=0, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.max_cycle = 500
    e_rhf = mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    C = mf.mo_coeff
    norb = C.shape[1]
    h1 = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), norb)
    eri = np.asarray(eri.transpose(0, 2, 3, 1), order="C")
    n_active = norb - n_frozen
    occ = list(range(n_frozen))
    act = list(range(n_frozen, norb))
    core, h1a, eria = get_active_space_integrals(h1, eri, occ, act)
    one, two = spinorb_from_spatial(h1a, eria)
    qop = of.jordan_wigner(of.InteractionOperator(mol.energy_nuc() + core, one, 0.5 * two))
    qop.compress(1e-12)
    alpha_i = float(np.real(qop.terms.get((), 0.0)))
    lam = float(sum(abs(c) for t, c in qop.terms.items() if t != ()))
    n_elec = mol.nelectron - 2 * n_frozen
    h1_act = C[:, act].T @ mf.get_hcore() @ C[:, act]
    if occ:
        dm_core = 2.0 * C[:, occ] @ C[:, occ].T
        vj, vk = mf.get_jk(mol, dm_core)
        h1_act = h1_act + C[:, act].T @ (vj - 0.5 * vk) @ C[:, act]
        e_core = mol.energy_nuc() + float(np.einsum("ij,ji", dm_core, mf.get_hcore() + 0.5 * (vj - 0.5 * vk)))
    else:
        e_core = mol.energy_nuc()
    eri_act = ao2mo.restore(1, ao2mo.kernel(mol, C[:, act]), n_active)
    nel = (n_elec // 2, n_elec // 2)
    na = cistring.num_strings(n_active, nel[0])
    dim = na * na
    h2e = fci.direct_spin1.absorb_h1e(h1_act, eri_act, n_active, nel, 0.5)
    h_sec = np.empty((dim, dim))
    for k in range(dim):
        e_k = np.zeros(dim)
        e_k[k] = 1.0
        h_sec[:, k] = fci.direct_spin1.contract_2e(h2e, e_k.reshape(na, na), n_active, nel).ravel()
    h_sec = (h_sec + h_sec.T) / 2 + e_core * np.eye(dim)
    if abs(float(h_sec[0, 0]) - e_rhf) > 1e-8:
        raise RuntimeError("reference energy differs from RHF")
    values, vectors = np.linalg.eigh(h_sec)
    return {"values": values, "weights": np.abs(vectors[0, :]) ** 2, "alpha_i": alpha_i, "lam": lam, "e_ref": e_rhf,
            "qubits": 2 * n_active, "sector_dim": dim}
