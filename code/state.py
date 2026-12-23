"""Correlation matrices of the N=2 state on the torus of twelve qubits, with and without fluxes."""
import itertools

import numpy as np

LX, LY, N = 2, 3, 12

# Qubits 1-12 and plaquettes 1-6 of the article. Arrays and bit strings are ordered by the index in Q.
Q = dict(zip(range(1, 13), (2, 9, 8, 3, 0, 7, 6, 1, 4, 11, 10, 5)))
PLAQUETTES = {1: (0, 1), 2: (0, 0), 3: (1, 0), 4: (1, 1), 5: (0, 2), 6: (1, 2)}

LEGS = {"x": (1, 0), "y": (0, 0), "z": (0, 1)}
HEXAGON = ((0, 0, 0), (1, 0, 1), (1, 0, 0), (1, 1, 1), (0, 1, 0), (0, 1, 1))
NORMAL = np.ones(3) / np.sqrt(3)
# Position of the fluxes inside the plaquettes, away from lines between sites.
OFFSET = np.array((1/3 + 0.0141, 1/3 + 0.0217))


def site(x, y, s):
    return 2 * ((x % LX) * LY + y % LY) + s


def bonds():
    """Bonds (i, j, axis, boundary sign), directed from sublattice A to B."""
    for x, y in itertools.product(range(LX), range(LY)):
        for axis, (dx, dy) in LEGS.items():
            sign = (-1) ** ((x + dx) // LX + (y + dy) // LY)
            yield site(x, y, 0), site(x + dx, y + dy, 1), axis, sign


def loops():
    """Pauli operators W_p, W_x and W_y as lists of (axis, site)."""
    out = {}
    for p, (x, y) in PLAQUETTES.items():
        out[p] = [(a, site(x + dx, y + dy, s)) for a, (dx, dy, s) in zip("yzxyzx", HEXAGON)]
    out["x"] = [("z", Q[i]) for i in (5, 6, 7, 8)]
    out["y"] = [("x", Q[i]) for i in (1, 4, 5, 8, 9, 12)]
    return out


def link_variables(signs):
    return {(i, j): int(b * signs[i, j]) for i, j, _, b in bonds()}


def fluxes(u):
    """Plaquettes with W_p = -1."""
    out = set()
    for p, (x, y) in PLAQUETTES.items():
        ring = [site(x + dx, y + dy, s) for dx, dy, s in HEXAGON]
        links = [u.get((i, j), u.get((j, i))) for i, j in zip(ring, ring[1:] + ring[:1])]
        if np.prod(links) < 0:
            out.add(p)
    return out


def correlation(u):
    """Gamma = F M^{-1} F^T for the product state along (1,1,1) and given bond variables."""
    a, b, c = NORMAL
    m = np.kron(np.eye(N), [[0, -c, b], [c, 0, -a], [-b, a, 0]])
    for i, j, axis, _ in bonds():
        k = "xyz".index(axis)
        m[3*i + k, 3*j + k] = u[i, j]
        m[3*j + k, 3*i + k] = -u[i, j]
    f = -np.kron(np.eye(N), NORMAL)
    return f @ np.linalg.solve(m, f.T)


def crossings(p, q):
    """Sign of each coupling K_ij: -1 per crossing of the cut from plaquette p to q."""
    cross = lambda v, w: v[0] * w[1] - v[1] * w[0]
    r = np.array([(x - s/3, y - s/3) for x, y, s in itertools.product(range(LX), range(LY), range(2))])
    p, q = np.array(PLAQUETTES[p]), np.array(PLAQUETTES[q])
    signs = np.ones((N, N))
    for i, j in itertools.combinations(range(N), 2):
        images = [r[j] - r[i] + (LX*a, LY*b) for a, b in itertools.product((0, -1, 1), repeat=2)]
        lengths = [round(d @ d + d[0]*d[1], 9) for d in images]
        segment = images[int(np.argmin(lengths))]
        det = cross(segment, q - p)
        if abs(det) < 1e-12:
            continue
        for a, b in itertools.product(range(-2, 3), repeat=2):
            start = p + OFFSET + (LX*a, LY*b) - r[i]
            if 0 < cross(start, q - p) / det < 1 and 0 < cross(start, segment) / det < 1:
                signs[i, j] *= -1
        signs[j, i] = signs[i, j]
    return signs


def parallel_transport(k0, k1, middle, steps=1024):
    """Rotation of the Majorana fermions along the line from k0 to k1.

    The `middle` levels closest to zero energy are transported together.
    """
    n = len(k0)

    def projectors(k):
        _, v = np.linalg.eigh(1j * k)
        low, high = v[:, (n - middle)//2:(n + middle)//2], v[:, (n + middle)//2:]
        return (low @ low.conj().T).real, high @ high.conj().T

    total, old = np.eye(n), projectors(k0)
    for t in np.arange(1, steps + 1) / steps:
        new = projectors((1 - t) * k0 + t * k1)
        u, _, vt = np.linalg.svd(new[0] @ old[0] + 2 * (new[1] @ old[1]).real)
        total, old = u @ vt @ total, new
    return total


def isolate(k, group):
    """Remove the couplings between the sites in the group and all other sites."""
    inside = np.isin(np.arange(N), group)
    return np.where(inside[:, None] == inside, k, 0)


def flip(*sites):
    """Action of Pauli operators at the given sites on the fermions c_v."""
    d = np.ones(N)
    d[list(sites)] = -1
    return np.diag(d)


PAIRS = {(1, 2): ("x", 1, 2), (3, 4): ("x", 3, 4), (1, 3): ("y", 3, 2)}


class Model:
    """Four fluxes on plaquettes 1-4 and the rotations R_0, T and V_ij of the SM."""

    def __init__(self):
        q = [Q[i] for i in (1, 2, 3, 4)]
        pairs = [(q[0], q[1]), (q[2], q[3])]
        free = link_variables(np.ones((N, N)))
        k = -correlation(free)
        signs = crossings(2, 3) * crossings(1, 4)
        self.u = link_variables(signs)
        assert fluxes(self.u) == {1, 2, 3, 4}

        k4 = k * signs
        separate = k4.copy()
        separate[q, :] = separate[:, q] = 0
        self.t = parallel_transport(k4, separate, 4)

        self.u0 = {b: -s if b in pairs else s for b, s in self.u.items()}
        assert not fluxes(self.u0)
        gauge = np.eye(N)[0]
        while not gauge.all():
            for (i, j), s in self.u0.items():
                gauge[j] = gauge[j] or gauge[i] * s * free[i, j]
                gauge[i] = gauge[i] or gauge[j] * s * free[i, j]
        assert all(gauge[i] * gauge[j] * free[i, j] == s for (i, j), s in self.u0.items())
        k0 = k * np.outer(gauge, gauge)
        paired = separate.copy()
        for i, j in pairs:
            paired[i, j], paired[j, i] = k0[i, j], k0[j, i]
        self.gamma = -k0
        self.r0 = parallel_transport(k0, paired, 0)
        r4 = self.t.T @ flip(q[0], q[2]) @ self.r0
        self.gamma4 = r4 @ self.gamma @ r4.T

        self.fusion = {}
        for pair, (axis, v, w) in PAIRS.items():
            v, w = Q[v], Q[w]
            signs_ij = signs * crossings(*pair)
            u = link_variables(signs_ij)
            assert fluxes(u) == {1, 2, 3, 4} - set(pair)
            k_ij = isolate(k * signs_ij, (v, w))
            rotation = parallel_transport(separate, flip(v) @ k_ij @ flip(v), 4) @ self.t
            self.fusion[pair] = dict(axis=axis, v=v, w=w, u=u, k=k_ij, rotation=rotation)

        rest = [i for i in range(N) if i not in q]
        old = self.t @ self.gamma4 @ self.t.T
        new = np.zeros((N, N))
        for i, j, axis, _ in bonds():
            if axis == "x":
                new[i, j], new[j, i] = -self.u[i, j], self.u[i, j]
        block = np.ix_(rest, rest)
        self.r = np.eye(N)
        self.r[block] = parallel_transport(-old[block], -new[block], 0, 256)
