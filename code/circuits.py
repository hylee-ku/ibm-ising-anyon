"""Circuits for preparing |Psi_4> and fusing two fluxes, and a state-vector simulation."""
import re

import numpy as np

from state import N, Q

# Path of alternating z and x bonds. After ENCODE, the first qubit of each z bond carries
# a fermion mode and the second qubits carry the values of W_p, W_x and W_y.
PATH = [Q[i] for i in (12, 1, 2, 7, 8, 9, 10, 3, 4, 5, 6, 11)]
MODES, FLUX = PATH[::2], PATH[1::2]

FLUX_STATE = """h 2;h 6;h 4;h 8;h 0;h 10;cz 2,4;cz 2,8;cz 6,4;cz 6,0;sxdg 6;s 4;s 0;sxdg 4;s 2;s 6;s 0;
sxdg 0;s 2;s 4;sxdg 6;s 2;s 4;sxdg 6;s 2;s 4;sxdg 6;s 2;s 4;sxdg 0;s 2;s 4;sxdg 0;s 2;s 4;h 2;h 10"""
FLUX_PAULIS = {(1, 2): (("x", 6), ("x", 4), ("z", 8)),
               (1, 3): (("x", 2), ("x", 6), ("z", 8), ("x", 10)),
               (3, 4): (("z", 8),)}
OUTCOMES = {"1": 168, "psi": 648}

INVERSE = {"s": "sdg", "sdg": "s", "sx": "sxdg", "sxdg": "sx"}


def gate(name, *qubits, angle=None):
    return name, angle, qubits


def inverse(gates):
    return [(INVERSE.get(n, n), None if a is None else -a, q) for n, a, q in reversed(gates)]


def parse(text):
    gates = []
    for item in re.split(r";\s*", text.strip()):
        name, qubits = item.split()
        gates.append(gate(name, *map(int, qubits.split(","))))
    return gates


def encode():
    gates = []
    for d, g in zip(MODES, FLUX):
        gates += [gate("cx", g, d), gate("h", g)]
    gates += [gate("cx", a, b) for a, b in zip(FLUX, FLUX[1:])]
    gates += [gate("cz", g, d) for g, d in zip(FLUX, MODES[1:])]
    return gates


def turn(m, i, j, angle):
    c, s = np.cos(angle), np.sin(angle)
    m[[i, j]] = np.array([[c, -s], [s, c]]) @ m[[i, j]]


def orientation(u, i, j):
    return u[i, j] if (i, j) in u else -u[j, i]


def factorize(rotation, u):
    """Givens rotations along PATH whose product is the given rotation."""
    m, steps = rotation.copy(), []
    for column, target in enumerate(PATH[:-1]):
        for i, j in reversed(list(zip(PATH[column:], PATH[column + 1:]))):
            if abs(m[j, target]) < 1e-13 and m[i, target] >= 0:
                continue
            angle = np.arctan2(-m[j, target], m[i, target])
            turn(m, i, j, angle)
            steps.append((i, j, -angle * orientation(u, i, j)))
    assert np.allclose(m, np.eye(N))
    return steps[::-1]


def reduce_correlations(gamma, u):
    """Givens rotations that generate gamma from occupations of the z bonds, and the occupations."""
    g, steps = gamma.copy(), []
    for t in range(0, N - 2, 2):
        a = PATH[t]
        for i, j in reversed(list(zip(PATH[t + 1:], PATH[t + 2:]))):
            if abs(g[j, a]) < 1e-13:
                continue
            angle = np.arctan2(-g[j, a], g[i, a])
            angle = (angle + np.pi/2) % np.pi - np.pi/2
            turn(g, i, j, angle)
            g = g.T.copy()
            turn(g, i, j, angle)
            g = g.T.copy()
            steps.append((i, j, -angle * orientation(u, i, j)))
    values = [g[a, b] * orientation(u, a, b) for a, b in zip(MODES, FLUX)]
    assert np.allclose(np.abs(values), 1)
    return steps[::-1], [v > 0 for v in values]


def bond_gates(steps):
    """Rotations exp(-i angle B/2) with the products B of two Pauli operators on the bonds."""
    out = []
    for i, j, angle in steps:
        name = "rzz" if PATH.index(i) % 2 == 0 else "rxx"
        out.append(gate(name, *sorted((i, j), key=lambda v: v % 2), angle=angle))
    return out


def mode_gates(steps):
    """The same rotations after ENCODE."""
    out = []
    for i, j, angle in steps:
        k = PATH.index(i)
        if k % 2 == 0:
            out.append(gate("rz", i, angle=angle))
        else:
            out.append(gate("rxx", PATH[k - 1], PATH[k + 1], angle=angle))
    return out


def prepare(gamma, u):
    steps, occupied = reduce_correlations(gamma, u)
    gates = [gate("x", q) for q, n in zip(MODES, occupied) if n]
    return gates + parse(FLUX_STATE) + mode_gates(steps) + inverse(encode())


def rotate(rotation, u):
    return bond_gates(factorize(rotation, u))


def readout(k, u, pair):
    """Measure the six modes of the couplings k together with W_p, W_x and W_y."""
    _, v = np.linalg.eigh(1j * k)
    v = np.sqrt(2) * v[:, N//2:]
    rotation = np.zeros((N, N))
    rotation[MODES], rotation[FLUX] = v.real.T, -v.imag.T
    if np.linalg.det(rotation) < 0:
        rotation[PATH[-1]] *= -1
    paulis = [gate(*p) for p in FLUX_PAULIS[pair]]
    return encode() + mode_gates(factorize(rotation, u)) + paulis[::-1] + inverse(parse(FLUX_STATE))


def fusion_circuit(model, pair):
    f = model.fusion[pair]
    fuse = rotate(f["rotation"], model.u) + [gate(f["axis"], f["v"])]
    return [prepare(model.gamma4, model.u), fuse, readout(f["k"], f["u"], pair)]


H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
MATRIX = {"h": H, "x": X, "y": Y, "z": Z, "s": np.diag([1, 1j]), "sdg": np.diag([1, -1j]),
          "sx": SX, "sxdg": SX.conj().T, "cz": np.diag([1, 1, 1, -1]),
          "cx": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])}
ROTATION = {"rz": Z, "rxx": np.kron(X, X), "rzz": np.kron(Z, Z)}


def apply(gates, state=None):
    """Apply gates to a state vector, with qubit 0 as the least significant bit."""
    if state is None:
        state = np.eye(1, 2**N, dtype=complex)[0]
    psi = state.reshape((2,) * N)
    for name, angle, qubits in gates:
        if name in ROTATION:
            p = ROTATION[name]
            m = np.cos(angle/2) * np.eye(len(p)) - 1j * np.sin(angle/2) * p
        else:
            m = MATRIX[name]
        k, axes = len(qubits), [N - 1 - q for q in qubits]
        psi = np.tensordot(m.reshape((2,) * 2*k), psi, (range(k, 2*k), axes))
        psi = np.moveaxis(psi, range(k), axes)
    return psi.reshape(-1)


def read_qasm(path):
    """Blocks of gates between the barriers of an OpenQASM file."""
    blocks = [[]]
    for line in path.read_text().splitlines():
        found = re.match(r"([a-z]+)(?:\((.*)\))? (q\[.*);", line)
        if not found or found[1] in ("measure", "creg", "qreg"):
            continue
        if found[1] == "barrier":
            blocks.append([])
            continue
        angle = found[2]
        if angle is not None:
            sign = -1 if angle.startswith("-") else 1
            value = angle.lstrip("-")
            angle = sign * {"pi": np.pi, "pi/2": np.pi/2}[value] if "pi" in value else float(angle)
        blocks[-1].append((found[1], angle, tuple(map(int, re.findall(r"\d+", found[3])))))
    return blocks
