"""Fusion probabilities, confidence intervals and differences from the measured counts."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

DATA = Path(__file__).resolve().parents[1] / "data"
SHOTS = 1024
VACUUM, PSI = 168, 648

# Bits whose parity gives W_p, W_x, W_y and products of these operators, and the parity to select.
SELECT = ((68, 0), (4030, 1), (1088, 0), (4075, 1), (1, 0), (324, 0), (1297, 0))

COMPARE = (("BB", "BB-1"), ("AABB", "BAAB"), ("AAB~B~", "B~AAB~"))


def load(name):
    rows = json.loads((DATA / name).read_text())
    for row in rows:
        row["counts"] = {int(k, 2): v for k, v in row["counts"].items()}
        assert sum(row["counts"].values()) == SHOTS
    return rows


def total(rows, condition):
    return np.array([sum(v for k, v in r["counts"].items() if condition(k)) for r in rows])


def occupied(k):
    return k >> 9 & 1


def selected(k):
    return all((k & mask).bit_count() % 2 == parity for mask, parity in SELECT)


def fusion():
    rows = load("fusion.json")
    fraction = {}
    print("Fusion\n(i,j)  shots     M     m     1   psi  psi(%)  95% interval    range(%)     retained(%)")
    for pair in ([1, 2], [3, 4], [1, 3]):
        group = [r for r in rows if r["pair"] == pair]
        m = total(group, selected)
        m1 = total(group, lambda k: selected(k) and occupied(k))
        one, psi = total(group, VACUUM.__eq__), total(group, PSI.__eq__)
        n = one + psi
        q = psi.sum() / n.sum()
        c = len(group)
        error = np.sqrt(c / (c - 1) * ((psi - q*n)**2).sum()) / n.sum()
        low, high = q + np.array([-1, 1]) * t.ppf(0.975, c - 1) * error
        fraction[tuple(pair)] = {r["pauli_set"]: f for r, f in zip(group, psi / n)}
        print(f"({pair[0]},{pair[1]})  {c*SHOTS:5d} {m.sum():5d} {m1.sum():5d} {one.sum():5d} {psi.sum():5d}"
              f"  {100*q:5.2f}  [{100*low:5.2f},{100*high:5.2f}]  {100*min(psi/n):5.2f}-{100*max(psi/n):5.2f}"
              f"  {100*n.sum()/(c*SHOTS):5.1f}")
    gaps = [fraction[1, 3][s] - max(f, fraction[3, 4][s]) for s, f in fraction[1, 2].items()]
    print(f"Smallest difference between (1,3) and the other pairs at the same preparation: {100*min(gaps):.2f}\n")


def resample(d, seed, samples):
    draws = np.random.default_rng(seed).integers(0, len(d), (samples, len(d)))
    low, high = np.quantile(d[draws].mean(axis=1), (0.025, 0.975))
    return f"{100*d.mean():5.2f} [{100*low:5.2f},{100*high:5.2f}]"


def exchange():
    rows = sorted(load("exchange.json"), key=lambda r: r["block"])
    score, bit = {}, {}
    print("Exchange\nOrder    b9=1  N168  N648  psi, all shots(%)  psi, postselection(%)")
    for name in dict.fromkeys(s for pair in COMPARE for s in pair):
        group = [r for r in rows if r["sequence"] == name]
        b9, one, psi = total(group, occupied), total(group, VACUUM.__eq__), total(group, PSI.__eq__)
        score[name], bit[name] = (psi - one) / SHOTS, b9 / SHOTS
        print(f"{name:7} {b9.sum():5d} {one.sum():5d} {psi.sum():5d}  {100*bit[name].mean():16.2f}"
              f"  {100*psi.sum()/(one + psi).sum():20.2f}")
    print("\nDifferences in percentage points\nOrders            Delta s              Delta P")
    for a, b in COMPARE:
        ds, dp = score[a] - score[b], bit[a] - bit[b]
        assert (ds > 0).all()
        print(f"{a + ',' + b:16}", resample(ds, 22122026, 20000), "", resample(dp, 20261220, 50000))


if __name__ == "__main__":
    fusion()
    exchange()
