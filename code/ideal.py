"""Results without noise for the state |Psi_4>, the fusion and the exchanges."""
from pathlib import Path

import numpy as np

from circuits import OUTCOMES, apply, fusion_circuit, gate, prepare, read_qasm, rotate
from exchange import PATHS, SEQUENCES, exchange_circuit, fusion_matrix
from state import PAIRS, Q, Model, loops

IDEAL = Path(__file__).resolve().parents[1] / "circuits" / "ideal"


def product_state():
    theta = np.arccos(1 / np.sqrt(3))
    one = np.array([np.cos(theta/2), np.exp(1j * np.pi/4) * np.sin(theta/2)])
    state = np.ones(1)
    for _ in range(12):
        state = np.kron(state, one)
    return state


def project(state, negative=()):
    """Project onto W = -1 for the given plaquettes and W = +1 for all other loops."""
    for name, loop in loops().items():
        w = apply([gate(*factor) for factor in loop], state)
        state = state - w if name in negative else state + w
    return state / np.linalg.norm(state)


def compare(blocks, path):
    """Compare the states at the barriers with the circuit in the file and return the probabilities."""
    a = b = None
    overlaps = []
    for new, old in zip(blocks, read_qasm(path), strict=True):
        a, b = apply(new, a), apply(old, b)
        overlaps.append(abs(np.vdot(a, b)))
    p, q = abs(a)**2, abs(b)**2
    assert np.allclose(p, q) and min(overlaps[:-1]) > 1 - 1e-9
    return p


def main():
    model = Model()
    psi = project(product_state())
    psi4 = apply(prepare(model.gamma4, model.u))
    created = apply(rotate(model.r0, model.u0) + [gate("x", Q[1]), gate("x", Q[3])]
                    + rotate(model.t.T, model.u), psi)
    print(f"Overlap of the prepared state with U_4|Psi>: {abs(np.vdot(created, psi4)):.10f}")
    other = project(product_state(), {1, 2, 3, 4})
    print(f"Overlap squared with the projection onto W_p=-1 for p=1,...,4: {abs(np.vdot(other, psi4))**2:.3f}")
    values = {n: np.vdot(psi4, apply([gate(*f) for f in loop], psi4)).real for n, loop in loops().items()}
    print("W:", ", ".join(f"{n}: {v:+.6f}" for n, v in values.items()))

    np.set_printoptions(precision=4, suppress=True)
    for name in PATHS:
        print(f"M_{name} =\n{fusion_matrix(model, name) + 0}")

    print("\nCircuit   P(1)      P(psi)")
    for pair in PAIRS:
        name = "{}{}".format(*pair)
        p = compare(fusion_circuit(model, pair), IDEAL / f"fusion_{name}.qasm")
        print(f"{name:8}", *(f"{p[k]:.6f}" for k in OUTCOMES.values()))
    for name in SEQUENCES:
        file = name.replace("-1", "inv").replace("B~", "Bt")
        p = compare(exchange_circuit(model, name), IDEAL / f"exchange_{file}.qasm")
        print(f"{name:8}", *(f"{p[k]:.6f}" for k in OUTCOMES.values()))


if __name__ == "__main__":
    main()
