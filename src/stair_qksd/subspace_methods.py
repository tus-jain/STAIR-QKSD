import math
from itertools import combinations

import numpy as np

from . import api
from .comparators import AUTO_START, autothresholding_rank
from .linalg import hermitize
from .molecules import pauli_constants
from .store import DATA, load_levels

B = 25
SALT = 20261230
CHEM = 1.6e-3
METHODS = ("qlanczos", "qse", "noqe")
SHOTS = {"qlanczos": (1e4, 1e6, 1e8), "qse": (1e3, 1e4, 1e5, 1e6), "noqe": (1e4, 1e6, 1e8)}
REPEATS = {"qlanczos": 3, "qse": 25, "noqe": 20}
RULES = ("published", "trace", "overlap_bound", "auto", "STAIR")

QLANCZOS_M = 10
QLANCZOS_STEPS = (1.0, 4.0)
QLANCZOS_OVERLAP = 0.75
QLANCZOS_CUTOFF = 1e-2

QSE_KINDS = ("H4chain", "H4square", "H6chain", "LiH", "BeH2", "H2O", "N2", "HF")
QSE_STRETCH = (0.9, 1.0, 1.25, 1.5, 2.0, 2.5)
QSE_ACTIVE = {"H4chain": (4, 4), "H4square": (4, 4), "H6chain": (6, 5), "LiH": (4, 5), "BeH2": (4, 5),
              "H2O": (6, 5), "N2": (6, 5), "HF": (6, 4)}
QSE_SHIFT = 0.5

NOQE_SYSTEMS = ([("H4chain", 4, "chain", s) for s in (1.0, 1.5, 2.0, 2.5, 3.0)]
                + [("H4ring", 4, "ring", s) for s in (1.0, 1.5, 2.0, 2.5)]
                + [("H6chain", 6, "chain", s) for s in (1.0, 1.5, 2.0, 2.5, 3.0)]
                + [("H6ring", 6, "ring", s) for s in (1.0, 1.5, 2.0, 2.5)])
NOQE_CUTOFF = 1e-4
HH = 0.74


def qlanczos_indices():
    n = 5000
    first = np.random.default_rng(7).choice(n, 600, replace=False)
    used = set(first.tolist())
    rest = np.array([i for i in range(n) if i not in used])
    second = np.random.default_rng(11).choice(rest, 600, replace=False)
    return sorted(used | set(second.tolist()))


def qlanczos_matrices(e, p, dbeta, M=QLANCZOS_M):
    beta = dbeta * np.arange(M)
    bb = beta[:, None] + beta[None, :]
    shift = e.min()
    c = lambda b: np.sum(p * np.exp(-np.multiply.outer(b, e - shift)), axis=-1)
    d = lambda b: np.sum(p * e * np.exp(-np.multiply.outer(b, e - shift)), axis=-1)
    nrm = np.sqrt(c(2 * beta))
    return d(bb) / np.outer(nrm, nrm), c(bb) / np.outer(nrm, nrm)


def qlanczos_systems():
    levels = load_levels(DATA / "molecules" / "levels.npz")
    keys = sorted(levels)
    out = []
    for i in qlanczos_indices():
        key = keys[i]
        rec = levels[key]
        e = rec["values"] - rec["e_ref"]
        p = rec["weights"] / rec["weights"].sum()
        h = rec["lam"] + abs(rec["alpha_i"] - rec["e_ref"])
        for dbeta in QLANCZOS_STEPS:
            H, S = qlanczos_matrices(e, p, dbeta)
            out.append(dict(system=str(key), setting=dbeta, seed=(key, int(dbeta)), H=H, S=S, h=h,
                            exact_diag=False, centre=0.0, shift=rec["e_ref"]))
    return out


def qse_geometry(kind, s):
    if kind == "H4chain":
        return [("H", (0, 0, HH * s * i)) for i in range(4)]
    if kind == "H4square":
        a = HH * s
        return [("H", (0, 0, 0)), ("H", (a, 0, 0)), ("H", (0, a, 0)), ("H", (a, a, 0))]
    if kind == "H6chain":
        return [("H", (0, 0, HH * s * i)) for i in range(6)]
    if kind == "LiH":
        return [("Li", (0, 0, 0)), ("H", (0, 0, 1.6 * s))]
    if kind == "BeH2":
        return [("Be", (0, 0, 0)), ("H", (0, 0, 1.33 * s)), ("H", (0, 0, -1.33 * s))]
    if kind == "H2O":
        r, th = 0.96 * s, np.radians(104.5)
        return [("O", (0, 0, 0)), ("H", (r, 0, 0)), ("H", (r * np.cos(th), r * np.sin(th), 0))]
    if kind == "N2":
        return [("N", (0, 0, 0)), ("N", (0, 0, 1.10 * s))]
    if kind == "HF":
        return [("F", (0, 0, 0)), ("H", (0, 0, 0.92 * s))]
    raise ValueError(kind)


def qse_active_space(kind, s):
    from pyscf import ao2mo, gto, mcscf, scf
    mol = gto.M(atom=qse_geometry(kind, s), basis="sto-3g", verbose=0, unit="Angstrom")
    mf = scf.RHF(mol).run()
    ne, no = QSE_ACTIVE[kind]
    mc = mcscf.CASCI(mf, no, ne)
    h1, ecore = mc.get_h1eff()
    mo = mc.mo_coeff[:, mc.ncore:mc.ncore + no]
    h2 = ao2mo.restore(1, ao2mo.full(mol, mo), no)
    return h1, h2, ecore, no, (ne // 2, ne // 2)


def excitation(v, no, nel, p, q):
    from pyscf.fci import addons
    t = addons.des_a(v, no, nel, q)
    out = addons.cre_a(t, no, (nel[0] - 1, nel[1]), p)
    t = addons.des_b(v, no, nel, q)
    return out + addons.cre_b(t, no, (nel[0], nel[1] - 1), p)


def qse_reference(h1, h2, no, nel):
    from pyscf import fci
    na = fci.cistring.num_strings(no, nel[0])
    nb = fci.cistring.num_strings(no, nel[1])
    hf = np.zeros((na, nb))
    hf[0, 0] = 1.0
    h2e = fci.direct_spin1.absorb_h1e(h1, h2, no, nel, 0.5)
    v = fci.direct_spin1.contract_2e(h2e, hf, no, nel)
    hdiag = fci.direct_spin1.make_hdiag(h1, h2, no, nel).reshape(na, nb)
    c = np.zeros_like(hf)
    mask = np.ones_like(hf, bool)
    mask[0, 0] = False
    c[mask] = v[mask] / (hdiag[0, 0] - hdiag[mask] - QSE_SHIFT)
    psi = hf + c
    return psi / np.linalg.norm(psi), h2e


def qse_matrices(kind, s):
    from pyscf import fci
    h1, h2, ecore, no, nel = qse_active_space(kind, s)
    psi, h2e = qse_reference(h1, h2, no, nel)
    e_ref = float(np.vdot(psi, fci.direct_spin1.contract_2e(h2e, psi, no, nel) + ecore * psi).real)
    V = [psi] + [excitation(psi, no, nel, p, q) for p in range(no) for q in range(no)]
    V = [v / np.linalg.norm(v) for v in V if np.linalg.norm(v) > 1e-12]
    HV = [fci.direct_spin1.contract_2e(h2e, v, no, nel) + ecore * v for v in V]
    M = len(V)
    S = np.array([[np.vdot(V[i], V[j]) for j in range(M)] for i in range(M)])
    H = np.array([[np.vdot(V[i], HV[j]) for j in range(M)] for i in range(M)])
    origin = H[0, 0]
    hfull = fci.direct_spin1.pspace(h1, h2, no, nel, np=400)[1]
    h = float(np.max(np.abs(np.linalg.eigvalsh(hfull) + ecore - origin)))
    return H - origin * S, S, h, e_ref


def qse_systems():
    out = []
    for kind in QSE_KINDS:
        for s in QSE_STRETCH:
            H, S, h, e_ref = qse_matrices(kind, s)
            out.append(dict(system=kind, setting=s, seed=(QSE_KINDS.index(kind) * 100 + int(s * 100), int(s * 100)),
                            H=H, S=S, h=h, exact_diag=False, centre=0.0, shift=e_ref))
    return out


def hydrogen(n, shape, s):
    if shape == "chain":
        return [("H", (0, 0, HH * s * i)) for i in range(n)]
    r = HH * s / (2 * np.sin(np.pi / n))
    return [("H", (r * np.cos(2 * np.pi * i / n), r * np.sin(2 * np.pi * i / n), 0)) for i in range(n)]


def ci_molecule(atoms):
    from pyscf import ao2mo, fci, gto, mcscf, scf
    mol = gto.M(atom=atoms, basis="sto-3g", verbose=0, unit="Angstrom")
    mf = scf.RHF(mol).run()
    no, ne = mf.mo_coeff.shape[1], mol.nelectron
    mc = mcscf.CASCI(mf, no, ne)
    h1, ecore = mc.get_h1eff()
    mo = mc.mo_coeff[:, mc.ncore:mc.ncore + no]
    h2 = ao2mo.restore(1, ao2mo.full(mol, mo), no)
    nel = (ne // 2, ne // 2)
    lam = pauli_constants(h1, h2, ecore)[1]
    na = fci.cistring.num_strings(no, nel[0])
    nb = fci.cistring.num_strings(no, nel[1])
    h2e = fci.direct_spin1.absorb_h1e(h1, h2, no, nel, 0.5)
    dim = na * nb
    H = np.zeros((dim, dim))
    for k in range(dim):
        e = np.zeros(dim)
        e[k] = 1.0
        H[:, k] = (fci.direct_spin1.contract_2e(h2e, e.reshape(na, nb), no, nel) + ecore * e.reshape(na, nb)).ravel()
    return dict(mol=mol, mf=mf, no=no, nel=nel, H=(H + H.T) / 2, lam=lam)


def determinant(m, Ca, Cb):
    from pyscf import fci
    no, (na, nb) = m["no"], m["nel"]
    da = np.array([np.linalg.det(Ca[list(o), :]) for o in fci.cistring.gen_occslst(range(no), na)])
    db = np.array([np.linalg.det(Cb[list(o), :]) for o in fci.cistring.gen_occslst(range(no), nb)])
    return np.outer(da, db).ravel()


def noqe_basis(m):
    from pyscf import scf
    mol, C = m["mol"], m["mf"].mo_coeff
    Sao = mol.intor("int1e_ovlp")
    w, U = np.linalg.eigh(Sao)
    L = U @ np.diag(w ** -0.5) @ U.T
    na, nb = m["nel"]
    hf = np.zeros(m["H"].shape[0])
    hf[0] = 1.0
    dets = [hf]
    for A in combinations(range(L.shape[1]), na):
        Bs = [x for x in range(L.shape[1]) if x not in A][:nb]
        dma, dmb = L[:, list(A)] @ L[:, list(A)].T, L[:, Bs] @ L[:, Bs].T
        u = scf.UHF(mol)
        u.verbose = 0
        u.max_cycle = 300
        u.kernel(dm0=(dma, dmb))
        if not u.converged:
            u = u.newton().run(mo_coeff=u.mo_coeff, mo_occ=u.mo_occ)
        if not u.converged:
            raise RuntimeError(f"UHF did not converge for alpha sites {A}")
        Ca = C.T @ Sao @ u.mo_coeff[0][:, u.mo_occ[0] > 0]
        Cb = C.T @ Sao @ u.mo_coeff[1][:, u.mo_occ[1] > 0]
        v = determinant(m, Ca, Cb)
        dets.append(v / np.linalg.norm(v))
    return np.array(dets).T


def projected(Hci, V):
    V = V / np.linalg.norm(V, axis=0)[None, :]
    S = V.conj().T @ V
    H = V.conj().T @ Hci @ V
    return (H + H.conj().T) / 2, (S + S.conj().T) / 2


def noqe_systems():
    out = []
    for sid, (name, n, shape, s) in enumerate(NOQE_SYSTEMS):
        m = ci_molecule(hydrogen(n, shape, s))
        H, S = projected(m["H"], noqe_basis(m))
        out.append(dict(system=name, setting=s, seed=(sid, 0), H=H, S=S, h=m["lam"], exact_diag=True,
                        centre=float(np.trace(m["H"]).real / m["H"].shape[0]), shift=0.0))
    return out


def systems(method):
    return {"qlanczos": qlanczos_systems, "qse": qse_systems, "noqe": noqe_systems}[method]()


def noisy(A, sd, rng, exact_diag=False):
    M = A.shape[0]
    out = np.empty((B, M, M))
    for b in range(B):
        X = rng.normal(0, sd * np.sqrt(B), (M, M))
        N = np.triu(X) + np.triu(X, 1).T
        if exact_diag:
            N[np.diag_indices(M)] = 0.0
        out[b] = A + N
    return out


def prefix(H, S):
    lam, U = np.linalg.eigh(hermitize(S))
    lam, U = lam[::-1], U[:, ::-1]
    E = np.full(len(lam), np.nan)
    for r in range(1, len(lam) + 1):
        if lam[r - 1] <= 0:
            break
        W = U[:, :r] / np.sqrt(lam[:r])
        E[r - 1] = np.linalg.eigvalsh(hermitize(W.conj().T @ H @ W))[0]
    return E, lam


def at_cut(E, lam, eps):
    r = int(np.sum(lam > eps))
    return E[r - 1] if r >= 1 else np.nan


def target_state(H, S):
    lam, U = np.linalg.eigh(hermitize(S))
    k = lam > 1e-10 * lam.max()
    W = U[:, k] / np.sqrt(lam[k])
    _, Y = np.linalg.eigh(hermitize(W.conj().T @ H @ W))
    return W @ Y[:, 0]


def fidelities(Hm, Sm, S, v0):
    lam, U = np.linalg.eigh(hermitize(Sm))
    lam, U = lam[::-1], U[:, ::-1]
    F = np.full(len(lam), np.nan)
    nv = float(np.real(v0.conj() @ S @ v0))
    for r in range(1, len(lam) + 1):
        if lam[r - 1] <= 0:
            break
        W = U[:, :r] / np.sqrt(lam[:r])
        _, Y = np.linalg.eigh(hermitize(W.conj().T @ Hm @ W))
        c = W @ Y[:, 0]
        den = float(np.real(c.conj() @ S @ c)) * nv
        F[r - 1] = min(1.0, abs(c.conj() @ S @ v0) ** 2 / den) if den > 0 else 0.0
    return F


def trace_rank(lam, M):
    pos = lam[lam > 0]
    if pos.size == 0:
        return 1
    return int(np.argmin(np.abs(np.cumsum(pos) - M))) + 1


def overlap_bound_epsilon(M, n):
    return 2 * M * math.sqrt(2 * math.log(2 * M)) * (1 / math.sqrt(n)) / math.sqrt(2 * (M - 1))


def qlanczos_keep(S):
    keep = [0]
    for l in range(1, S.shape[0]):
        if abs(S[keep[-1], l]) <= QLANCZOS_OVERLAP:
            keep.append(l)
    return keep


def energy_cut(H, S, eps, keep):
    idx = np.asarray(keep)
    Hs, Ss = H[np.ix_(idx, idx)], S[np.ix_(idx, idx)]
    lam, U = np.linalg.eigh((Ss + Ss.T) / 2)
    k = lam > eps
    if not k.any():
        return np.nan
    W = U[:, k] / np.sqrt(lam[k])
    return float(np.linalg.eigvalsh((W.T @ Hs @ W + (W.T @ Hs @ W).T) / 2)[0])


def published(method, Hm, Sm, E, lam):
    if method == "qlanczos":
        return energy_cut(Hm, Sm, QLANCZOS_CUTOFF, qlanczos_keep(Sm))
    if method == "qse":
        return E[trace_rank(lam, Sm.shape[0]) - 1]
    return at_cut(E, lam, NOQE_CUTOFF)


def evaluate(method, s, n, rep):
    rng = np.random.default_rng([SALT, METHODS.index(method), s["seed"][0], s["seed"][1], int(round(np.log10(n))), rep])
    H, S = s["H"], s["S"]
    sd = 1 / math.sqrt(n)
    Sb = noisy(S, 1 / np.sqrt(n), rng, s["exact_diag"])
    Hb = noisy(H - s["centre"] * S, s["h"] / np.sqrt(n), rng) + s["centre"] * Sb
    Hm, Sm = Hb.mean(0), Sb.mean(0)
    M = H.shape[0]
    E, lam = prefix(Hm, Sm)
    Et, lamt = prefix(H, S)
    target = at_cut(Et, lamt, 1e-10 * lamt[0])
    energy = {"published": published(method, Hm, Sm, E, lam), "trace": E[trace_rank(lam, M) - 1],
              "overlap_bound": at_cut(E, lam, overlap_bound_epsilon(M, n))}
    ka = autothresholding_rank(E, lam, int(np.sum(lam > AUTO_START * sd * lam[0])), M, s["shift"], 3)
    energy["auto"] = E[ka - 1] if ka >= 1 else np.nan
    try:
        energy["STAIR"] = api.solve_batches(Hb, Sb).energy
    except Exception:
        energy["STAIR"] = np.nan
    F = fidelities(Hm, Sm, S, target_state(H, S))
    ok = np.flatnonzero(np.isfinite(F) & np.isfinite(E))
    best = E[ok[np.argmax(F[ok])]] if ok.size else np.nan
    row = {"system": s["system"], "setting": s["setting"], "n": int(n), "rep": rep, "M": M,
           "x_best": (best - target) / CHEM}
    row.update({f"x_{r}": (energy[r] - target) / CHEM for r in RULES})
    return row
