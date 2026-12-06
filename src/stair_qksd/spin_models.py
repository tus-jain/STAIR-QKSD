import numpy as np
import scipy.sparse as sps

KEY = 202611100010
FAMILIES = ("xxz", "j1j2", "disheis", "tfim", "mfim", "hubbard")
P0_MIN, REACH_MIN, W_FLOOR = 0.01, 30, 1e-10
ATTEMPTS = 25


def lattice(kind, n):
    if kind in ("chain", "ring"):
        nn = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if kind == "ring" else [])
        nnn = [(i, i + 2) for i in range(n - 2)] + ([(n - 2, 0), (n - 1, 1)] if kind == "ring" else [])
        return nn, nnn, [i % 2 for i in range(n)]
    rows, cols = {"ladder": (2, n // 2), "grid3x3": (3, 3), "grid3x4": (3, 4)}[kind]
    nn = [(r*cols + c, r*cols + c + 1) for r in range(rows) for c in range(cols - 1)]
    nn += [(r*cols + c, (r + 1)*cols + c) for r in range(rows - 1) for c in range(cols)]
    return nn, [], [(r + c) % 2 for r in range(rows) for c in range(cols)]


def _popcount(x):
    return np.bitwise_count(np.asarray(x, dtype=np.int64)).astype(np.int64)


def add(terms, coef, ops):
    key = tuple(sorted(ops.items()))
    terms[key] = terms.get(key, 0.0) + coef


def build(n, terms):
    dim = 1 << n
    b = np.arange(dim, dtype=np.int64)
    rows, cols, vals = [], [], []
    for key, coef in terms.items():
        if coef == 0.0:
            continue
        flip = zy = ny = 0
        for site, P in key:
            if P in "XY":
                flip |= 1 << site
            if P in "ZY":
                zy |= 1 << site
            ny += P == "Y"
        sign = 1 - 2*(_popcount(b & zy) & 1)
        rows.append(b ^ flip)
        cols.append(b)
        vals.append(coef*(1j**ny)*sign)
    H = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim))
    if H.nnz == 0 or np.max(np.abs(H.imag.data)) < 1e-14:
        H = H.real.tocsr()
    return H


def lam_alpha(terms):
    alpha = sum(c for k, c in terms.items() if len(k) == 0)
    lam = sum(abs(c) for k, c in terms.items() if len(k) > 0)
    return float(np.real(alpha)), float(lam)


def heis_bond(terms, i, j, J, D):
    add(terms, J, {i: "X", j: "X"})
    add(terms, J, {i: "Y", j: "Y"})
    add(terms, J*D, {i: "Z", j: "Z"})


def draw_model(fam, rng):
    t = {}
    if fam in ("xxz", "j1j2", "disheis"):
        kinds = {"xxz": ["chain", "ring", "ladder", "grid3x4"], "j1j2": ["chain", "ring"],
                 "disheis": ["chain", "ring", "ladder"]}[fam]
        kind = str(rng.choice(kinds))
        n = 12 if kind == "grid3x4" else int(rng.choice([8, 10, 12, 14], p=[0.25, 0.35, 0.3, 0.1]))
        nn, nnn, color = lattice(kind, n)
        if fam == "xxz":
            D = float(rng.uniform(0.2, 2.0))
            for i, j in nn:
                heis_bond(t, i, j, 1.0, D)
            par = {"Delta": D}
        elif fam == "j1j2":
            J2 = float(rng.uniform(0.0, 1.0))
            for i, j in nn:
                heis_bond(t, i, j, 1.0, 1.0)
            for i, j in nnn:
                heis_bond(t, i, j, J2, 1.0)
            par = {"J2": J2}
        else:
            D, h = float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.0, 2.0))
            for i, j in nn:
                heis_bond(t, i, j, float(rng.uniform(0.5, 1.5)), D)
            for i in range(n):
                add(t, float(rng.uniform(-h, h)), {i: "Z"})
            par = {"Delta": D, "h_dis": h}
        ref = str(rng.choice(["neel", "domain", "random", "dimer"]))
        return dict(fam=fam, kind=kind, n=n, par=par, terms=t, color=color, nn=nn, ref=ref, sector="sz0")
    if fam in ("tfim", "mfim"):
        kind = str(rng.choice(["chain", "ring", "ladder", "grid3x3"]))
        n = 9 if kind == "grid3x3" else int(rng.choice([8, 10]))
        nn, _, color = lattice(kind, n)
        if fam == "tfim":
            h = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
            for i, j in nn:
                add(t, -1.0, {i: "Z", j: "Z"})
            for i in range(n):
                add(t, -h, {i: "X"})
            par = {"h": h}
        else:
            J = float(rng.choice([-1.0, 1.0]))
            hx, hz = float(rng.uniform(0.3, 1.5)), float(rng.uniform(0.05, 1.0))
            for i, j in nn:
                add(t, J, {i: "Z", j: "Z"})
            for i in range(n):
                add(t, hx, {i: "X"})
                add(t, hz, {i: "Z"})
            par = {"J": J, "hx": hx, "hz": hz}
        ref = str(rng.choice(["up", "plus", "neel", "random"]))
        return dict(fam=fam, kind=kind, n=n, par=par, terms=t, color=color, nn=nn, ref=ref, sector="full")
    kind = str(rng.choice(["chain", "ring", "ladder"]))
    L = 6 if kind == "ladder" else int(rng.choice([5, 6, 7]))
    nn, _, color = lattice(kind, L)
    U = float(rng.uniform(1.0, 8.0))
    for off in (0, L):
        for i, j in nn:
            p, q = sorted((i + off, j + off))
            zs = {k: "Z" for k in range(p + 1, q)}
            add(t, -0.5, {p: "X", **zs, q: "X"})
            add(t, -0.5, {p: "Y", **zs, q: "Y"})
    for i in range(L):
        add(t, U/4, {})
        add(t, -U/4, {i: "Z"})
        add(t, -U/4, {L + i: "Z"})
        add(t, U/4, {i: "Z", L + i: "Z"})
    ref = str(rng.choice(["neel", "random"]))
    return dict(fam="hubbard", kind=kind, n=2*L, L=L, par={"U": U}, terms=t, color=color, nn=nn, ref=ref,
                sector="hub")


def sector_states(m):
    n = m["n"]
    b = np.arange(1 << n, dtype=np.int64)
    if m["sector"] == "sz0":
        return b[_popcount(b) == n // 2]
    if m["sector"] == "hub":
        L = m["L"]
        up, dn = b & ((1 << L) - 1), b >> L
        return b[(_popcount(up) == (L + 1)//2) & (_popcount(dn) == L//2)]
    return b


def reference(m, states, rng):
    n, pos = m["n"], {int(s): i for i, s in enumerate(states)}
    v = np.zeros(len(states), dtype=complex)
    ref = m["ref"]
    if ref == "plus":
        return np.full(len(states), 1/np.sqrt(len(states)), dtype=complex)
    if ref == "dimer":
        pairs = [(i, i + 1) for i in range(0, n - 1, 2)] if m["kind"] in ("chain", "ring") else \
            [(i, j) for i, j in m["nn"] if m["color"][i] == 0 and abs(i - j) == n // 2] or \
            [(i, i + 1) for i in range(0, n - 1, 2)]
        if 2*len(pairs) != n or len({k for p in pairs for k in p}) != n:
            pairs = [(i, i + 1) for i in range(0, n - 1, 2)]
        for mask in range(1 << len(pairs)):
            bits, sign = 0, 1.0
            for k, (i, j) in enumerate(pairs):
                if mask >> k & 1:
                    bits |= 1 << i
                    sign = -sign
                else:
                    bits |= 1 << j
            v[pos[bits]] += sign
        return v/np.linalg.norm(v)
    if m["sector"] == "hub":
        L = m["L"]
        nup, ndn = (L + 1)//2, L//2
        if ref == "neel":
            up = [i for i in range(L) if i % 2 == 0][:nup]
            dn = [i for i in range(L) if i % 2 == 1][:ndn]
        else:
            up = list(rng.choice(L, nup, replace=False))
            dn = list(rng.choice(L, ndn, replace=False))
        bits = sum(1 << int(i) for i in up) + sum(1 << (L + int(i)) for i in dn)
    elif ref == "up":
        bits = 0
    elif ref == "neel":
        bits = sum(1 << i for i in range(n) if m["color"][i] == 1)
    elif ref == "domain":
        bits = sum(1 << i for i in range(n // 2, n))
    else:
        bits = int(rng.choice(states))
    if bits not in pos:
        return None
    v[pos[bits]] = 1.0
    return v


def diagonalize(m, rng):
    H = build(m["n"], m["terms"])
    states = sector_states(m)
    ref = reference(m, states, rng)
    if ref is None:
        return None
    Hs = H[states][:, states].toarray()
    vals, vecs = np.linalg.eigh(Hs)
    amp = vecs.conj().T @ ref
    w = np.abs(amp)**2
    e_ref = float(np.real(ref.conj() @ (Hs @ ref)))
    scale = max(1.0, float(np.max(np.abs(vals))))
    E, Wt = [], []
    for e, x in zip(vals, w):
        if E and abs(e - E[-1]) < 1e-9*scale:
            Wt[-1] += x
        else:
            E.append(float(e))
            Wt.append(float(x))
    E, Wt = np.array(E), np.array(Wt)
    keep = Wt > W_FLOOR
    E, Wt = E[keep], Wt[keep]/Wt[keep].sum()
    if len(E) < REACH_MIN or Wt[0] < P0_MIN:
        return None
    alpha, lam = lam_alpha(m["terms"])
    # Operator norm of the Hamiltonian in the conserved sector of the reference, as for the molecules.
    sector_norm = float(max(abs(vals[0]), abs(vals[-1])))
    if abs(alpha - e_ref) < 1e-9*lam:
        return None
    return {"values": E, "weights": Wt, "e_ref": e_ref, "alpha_i": alpha, "lam": lam, "sector_norm": sector_norm,
            "p0": float(Wt[0]), "n_reach": int(len(E)), "sector_dim": int(len(states))}


def make(index):
    fam = FAMILIES[index % len(FAMILIES)]
    for attempt in range(ATTEMPTS):
        rng = np.random.default_rng(np.random.SeedSequence([KEY, index, attempt]))
        m = draw_model(fam, rng)
        out = diagonalize(m, rng)
        if out is not None:
            info = {"key": index, "family": fam, "geometry": m["kind"], "n_qubits": m["n"], "reference": m["ref"],
                    "attempt": attempt, **{f"par_{k}": v for k, v in m["par"].items()}}
            return info, out
    return None
