# Fusion and braiding of Ising anyons on twelve qubits

Data and code for the IBM Quantum experiments in "Constructing Critical States with Chiral Entanglement Spectra from Local Constraints" by Hyun-Yong Lee and Naoki Kawashima.

| Folder | Contents |
| --- | --- |
| `data/` | Measured counts before postselection, 1,024 shots per circuit |
| `circuits/ideal/` | Circuits in OpenQASM 2.0 before compilation |
| `circuits/executed/` | Circuits executed on the processor, in the QPY format of Qiskit 2.6.1 |
| `code/` | Construction of the state, fusion and exchange of fluxes, and statistics |

## Data

- `data/fusion.json`: 64 circuits (65,536 shots), with 8 circuits each for the flux pairs (1,2) and (3,4) and 48 circuits for (1,3). Circuits with the same `pauli_set` have the same Pauli products in the preparation.
- `data/exchange.json`: 48 circuits (49,152 shots), with one circuit per sequence in each of 8 blocks. The run on the processor also contained 12 conditions that are not discussed in the article.

The entry `circuit` is the name of the file in `circuits/executed/`. In the sequences, `B-1` is the inverse of `B` and `B~` is the exchange with a detour. File names have `Binv` and `Bt` instead.

A key in `counts` is the string of bits 11 to 0 from left to right. Bit 9 gives the outcome of fusion. After postselection the outcomes 1 and ψ correspond to 168 and 648 in decimal notation. The qubits of the article have the following indices in the circuit files.

| Qubit | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Index | 2 | 9 | 8 | 3 | 0 | 7 | 6 | 1 | 4 | 11 | 10 | 5 |

## Code

Python 3.10 or later with NumPy and SciPy is required.

```sh
pip install -r requirements.txt
python code/analysis.py
python code/ideal.py
```

- `analysis.py` calculates the fusion probabilities, confidence intervals and differences between sequences from the measured counts.
- `ideal.py` constructs all circuits from the PEPS, simulates the circuits without noise and compares the states with `circuits/ideal/`.
- `state.py` contains the correlation matrices and the rotations of the Majorana fermions.
- `circuits.py` contains the Givens rotations, the preparation, the fusion and the readout.
- `exchange.py` contains the gates for moving the fluxes.
