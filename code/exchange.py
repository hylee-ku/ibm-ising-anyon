"""Gates that exchange two fluxes, and circuits for exchanges followed by the fusion of (1,2)."""
import numpy as np

from circuits import apply, gate, inverse, prepare, readout, rotate
from state import N, Q

# Moves (p, q) of a flux from plaquette p to q.
PATHS = {"A": [(2, 5), (5, 6), (1, 5), (5, 2), (6, 5), (5, 1)],
         "B": [(3, 6), (2, 3), (6, 2)],
         "B~": [(3, 6), (2, 3), (6, 5), (5, 2)]}

SEQUENCES = {"BB": ["B", "B"], "BB-1": ["B", "B-1"],
             "AABB": ["A", "A", "B", "B"], "BAAB": ["B", "A", "A", "B"],
             "AAB~B~": ["A", "A", "B~", "B~"], "B~AAB~": ["B~", "A", "A", "B~"]}

# Pauli products P_pq that reverse W_p and W_q.
FLIPS = {(2, 5): "X5", (5, 6): "X5 Y7", (1, 5): "X10", (3, 6): "X8", (2, 3): "X1 X4 Z3", (2, 6): "Y7"}

# Parity operators J of the two modes at the plaquettes without flux.
PARITIES = {(5, 6): "X7 X8", (2, 6): "X1 Y2 Z7", (2, 5): "X1 Y2 Y7 X8", (1, 2): "X1 X2",
            (1, 5): "-Z2 Y7 X8", (1, 6): "Z2 Z7", (3, 5): "-X2 Y3 Y7 X8"}

CHAIN = [Q[i] for i in (3, 1, 2, 7, 8)]


def pauli(text):
    """Phase exponent k and factors of i^k times a Pauli product."""
    factors = {Q[int(item[1:])]: item[0] for item in text.lstrip("-").split()}
    return 2 * text.startswith("-"), factors


def multiply(a, b):
    phase, out = a[0] + b[0], dict(a[1])
    for q, s in b[1].items():
        r = out.pop(q, None)
        if r is None:
            out[q] = s
        elif r != s:
            out[q] = ({"X", "Y", "Z"} - {r, s}).pop()
            phase += 1 if r + s in ("XY", "YZ", "ZX") else 3
    return phase % 4, out


def pauli_gates(p):
    return [gate(s.lower(), q) for q, s in p[1].items()]


def quarter_turn(g):
    """exp(pi G/4) for G = +i or -i times a Pauli product, with CX gates along CHAIN."""
    phase, factors = g
    sites = [q for q in CHAIN if q in factors]
    assert phase % 2 == 1 and len(sites) == len(factors)
    strip = CHAIN[CHAIN.index(sites[0]):CHAIN.index(sites[-1]) + 1]
    basis = []
    for q in sites:
        basis += [gate("sdg", q)] if factors[q] == "Y" else []
        basis += [gate("h", q)] if factors[q] != "Z" else []
    links = list(zip(strip, strip[1:]))
    basis += [gate("cx", b, a) for a, b in links if b not in factors]
    basis += [gate("cx", a, b) for a, b in links]
    angle = np.pi/2 if phase == 3 else -np.pi/2
    return basis + [gate("rz", strip[-1], angle=angle)] + inverse(basis)


def move(p, q, empty):
    """U = (P + J' P J)/sqrt(2) for moving a flux from p to q, and the plaquettes left empty."""
    after = empty - {q} | {p}
    flip = pauli(FLIPS[tuple(sorted((p, q)))])
    j, j_new = (pauli(PARITIES[tuple(sorted(pair))]) for pair in (empty, after))
    g = multiply(multiply(multiply(j_new, flip), j), flip)
    return pauli_gates(flip) + quarter_turn(g), after


def exchange_gates(sequence):
    """One block of gates per move of a flux."""
    blocks, empty = [], {5, 6}
    for name in SEQUENCES[sequence]:
        path = PATHS[name.removesuffix("-1")]
        if name.endswith("-1"):
            path = [(q, p) for p, q in reversed(path)]
        for p, q in path:
            gates, empty = move(p, q, empty)
            blocks.append(gates)
    assert empty == {5, 6}
    return blocks


def exchange_circuit(model, sequence):
    f = model.fusion[1, 2]
    first = rotate(model.r @ model.t, model.u)
    last = rotate(f["rotation"] @ model.t.T @ model.r.T, model.u) + [gate(f["axis"], f["v"])]
    return [prepare(model.gamma4, model.u), first, *exchange_gates(sequence), last,
            readout(f["k"], f["u"], (1, 2))]


def fusion_matrix(model, name):
    """Matrix of A, B or B~ in the basis |0>_f = R T |Psi_4>, |1>_f = B_23 |0>_f."""
    zero = apply(prepare(model.gamma4, model.u) + rotate(model.r @ model.t, model.u))
    basis = [zero, apply([gate("y", Q[2]), gate("y", Q[3])], zero)]
    gates, empty = [], {5, 6}
    for p, q in PATHS[name]:
        step, empty = move(p, q, empty)
        gates += step
    m = np.array([[np.vdot(a, apply(gates, b)) for b in basis] for a in basis])
    return m * np.exp(-1j * np.angle(m[0, 0]))
