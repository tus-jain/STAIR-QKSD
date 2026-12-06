import ast
import builtins
import collections
import functools
import json
import os
import pickle
import pickletools
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from stair_qksd.hardware import LAGS, NOISE, SHOTS_PER_TWIRL, TWIRLS, toeplitz_from_first_row
from stair_qksd.store import DATA

EXPERIMENT = "k1_57q_expt_11172023_130221"
H00 = 53.0
DT = 0.5
INTEGER_OPS = {"BININT", "BININT1", "BININT2", "LONG1", "LONG4", "INT", "LONG"}
BYTES_OPS = {"SHORT_BINBYTES", "BINBYTES", "BINBYTES8"}


class Unpickler(pickle.Unpickler):
    BUILTINS = {"bool", "bytearray", "bytes", "complex", "dict", "float", "frozenset", "int", "list", "set", "slice",
                "str", "tuple"}

    def find_class(self, module, name):
        if module == "builtins" and name in self.BUILTINS:
            return getattr(builtins, name)
        if module == "collections" and name in {"OrderedDict", "defaultdict", "deque"}:
            return getattr(collections, name)
        if module in ("numpy", "numpy.core.multiarray", "numpy._core.multiarray") and name in (
                "dtype", "ndarray", "scalar", "_reconstruct"):
            return getattr(np._core.multiarray, name) if name in ("_reconstruct", "scalar") else getattr(np, name)
        if (module, name) == ("qiskit.result.counts", "Counts"):
            from qiskit.result.counts import Counts
            return Counts
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_pickle(path):
    with Path(path).open("rb") as handle:
        return Unpickler(handle).load()


def notebook_code(path):
    cells = json.loads(Path(path).read_text())["cells"]
    return ["".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"]


def literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "array" and node.args:
        node = node.args[0]
    return ast.literal_eval(node)


def assignments(cells, names):
    out = {name: [] for name in names}
    for source in cells:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id in out:
                try:
                    arr = np.asarray(literal(node.value), dtype=complex).reshape(-1)
                except (ValueError, TypeError, SyntaxError):
                    continue
                if arr.size >= 10:
                    out[node.targets[0].id].append(arr[:10])
    return out


def operator_terms(cells, variable):
    for source in cells:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id == variable and isinstance(node.value, ast.Call) and node.value.args:
                labels = list(ast.literal_eval(node.value.args[0]))
                kws = {kw.arg: kw.value for kw in node.value.keywords}
                return labels, np.asarray(list(ast.literal_eval(kws["coeffs"])), dtype=complex)
    raise RuntimeError(f"{variable} not found")


def records(repo):
    prefix = f"{EXPERIMENT}/data"
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", "HEAD", "--", prefix], cwd=repo, check=True,
                           capture_output=True, text=True).stdout.splitlines()
    out = {}
    for name in names:
        match = re.search(r"noise_scale_([0-9.]+)_counts_([0-9]+)\.pickle$", name)
        if not match:
            continue
        noise, lag = float(match.group(1)), int(match.group(2))
        if lag not in LAGS or noise not in NOISE:
            continue
        stem = name.rsplit("_counts_", 1)
        out[(lag, noise)] = {"counts": name, "metadata": stem[0] + "_metadata_" + stem[1],
                             "mitigator": stem[0] + "_mitigator_" + stem[1]}
    if set(out) != {(lag, noise) for lag in LAGS for noise in NOISE}:
        raise RuntimeError("missing raw records")
    return out


def readout_calibration(path):
    with Path(path).open("rb") as handle:
        ops = list(pickletools.genops(handle))
    calibration, qubits = {}, []
    in_cal = in_qubits = False
    current = raw = None
    plain = None
    for op, arg, _ in ops:
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and arg == "_calibration_counts":
            in_cal = True
            continue
        if in_cal and op.name in ("SHORT_BINUNICODE", "BINUNICODE") and arg == "_local_model":
            in_cal = False
            current = raw = None
        if in_cal:
            if op.name == "SETITEMS":
                continue
            if current is None and op.name in INTEGER_OPS:
                current, raw = int(arg), None
            elif current is not None and plain is None and op.name in INTEGER_OPS:
                plain = True
                calibration[current] = int(arg)
                current = raw = None
            elif current is not None and plain is None and op.name in (
                    "SHORT_BINUNICODE", "BINUNICODE", "GLOBAL", "STACK_GLOBAL"):
                plain = False
            elif current is not None and plain and op.name in INTEGER_OPS:
                calibration[current] = int(arg)
                current = raw = None
            elif current is not None and op.name in BYTES_OPS:
                raw = bytes(arg)
            elif current is not None and raw is not None and op.name == "REDUCE":
                calibration[current] = int.from_bytes(raw, "little", signed=True)
                current = raw = None
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and arg == "_qubits":
            in_qubits = True
            continue
        if in_qubits:
            if op.name in INTEGER_OPS:
                qubits.append(int(arg))
            elif op.name == "TUPLE":
                in_qubits = False
    if not calibration or not qubits:
        raise RuntimeError(f"no readout calibration in {path}")
    return calibration, tuple(qubits)


def twirl_expectations(counts, metadata, calibration, calibration_qubits, labels):
    n_obs = len(labels)
    groups = len(counts) // TWIRLS
    values = np.zeros((TWIRLS, n_obs))
    seen = np.zeros((TWIRLS, n_obs), dtype=np.int8)
    total = sum(calibration.values())
    index = {label: i for i, label in enumerate(labels)}
    position = {q: len(calibration_qubits) - 1 - i for i, q in enumerate(calibration_qubits)}

    @functools.lru_cache(maxsize=None)
    def correction(support):
        mask = sum(1 << position[q] for q in support)
        return sum(n * (-1 if (outcome & mask).bit_count() % 2 else 1) for outcome, n in calibration.items()) / total

    for k, (count, meta) in enumerate(zip(counts, metadata)):
        twirl = k // groups
        bits = np.array([[int(ch) for ch in key] for key in count], dtype=np.int8)
        weights = np.fromiter(count.values(), dtype=float)
        bits = bits ^ np.asarray(meta["flip_bits"][::-1], dtype=np.int8)
        for basis, coeffs, groups_of in zip(meta["ev_bases"], meta["ev_bases_coeffs"], meta["ev_bases_indices"]):
            support = np.flatnonzero(np.fromiter((ch != "I" for ch in basis), bool))
            parity = np.sum(bits[:, support], axis=1) % 2
            value = float(np.dot(weights, 1 - 2 * parity) / np.sum(weights))
            value /= correction(tuple(sorted(meta["ev_qubits"][j] for j in support)))
            if len(groups_of) == 1 and tuple(groups_of[0]) == ():
                values[twirl, index[basis]] += value
                seen[twirl, index[basis]] += 1
            else:
                for coefficient, indices in zip(coeffs, groups_of):
                    for i in indices:
                        values[twirl, i] += coefficient * value
                        seen[twirl, i] += 1
    if np.min(seen) != 1 or np.max(seen) != 1:
        raise RuntimeError("every observable must be measured once per twirl")
    return values


def main(repo):
    repo = Path(repo).resolve()
    cells = notebook_code(repo / EXPERIMENT / "bootstrap_postprocessing.ipynb")
    rows = assignments(cells, ("H_D_orig_first_row", "S_D_orig_first_row"))
    h_row = [x for x in rows["H_D_orig_first_row"] if np.isclose(x[0], H00)][-2]
    s_row = [x for x in rows["S_D_orig_first_row"] if np.isclose(x[0], 1.0)][-2]
    labels, coeffs = operator_terms(cells, "H")
    h_labels, h_coeffs = operator_terms(cells, "H_meas")
    s_labels, s_coeffs = operator_terms(cells, "S_meas")
    item = {"H00": H00, "dt": DT, "twirls": TWIRLS, "shots_per_twirl": SHOTS_PER_TWIRL,
            "pauli_labels": labels, "pauli_coeffs": [coeffs.real.tolist(), coeffs.imag.tolist()],
            "z_coefficient_sum": float(np.real(sum(c for l, c in zip(labels, coeffs) if "Z" in l))),
            "H_meas_labels": h_labels, "H_meas_coeffs": [h_coeffs.real.tolist(), h_coeffs.imag.tolist()],
            "S_meas_labels": s_labels, "S_meas_coeffs": [s_coeffs.real.tolist(), s_coeffs.imag.tolist()]}
    boot = {x: np.load(repo / EXPERIMENT / "data" / f"bootstrap_samples_{x}_paper.npy", allow_pickle=False) for x in "SH"}
    found = records(repo)
    paths = sorted({p for r in found.values() for p in r.values()})
    subprocess.run(["git", "checkout", "--ignore-skip-worktree-bits", "HEAD", "--", *paths], cwd=repo, check=True)
    raw = {}
    for (lag, noise), r in sorted(found.items()):
        calibration, qubits = readout_calibration(repo / r["mitigator"])
        raw[f"lag{lag}_noise{noise:g}".replace(".", "p")] = twirl_expectations(
            load_pickle(repo / r["counts"]), load_pickle(repo / r["metadata"]), calibration, qubits,
            h_labels + s_labels)
    out = DATA / "hardware"
    out.mkdir(parents=True, exist_ok=True)
    (out / "inputs.json").write_text(json.dumps(item))
    np.savez_compressed(out / "matrices.npz", S_point=toeplitz_from_first_row(s_row),
                        H_point=toeplitz_from_first_row(h_row), S_boot=boot["S"], H_boot=boot["H"])
    np.savez_compressed(out / "twirls.npz", **raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.environ["KRYLOV_REPO"])
