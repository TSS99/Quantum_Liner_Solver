from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy import linalg as LA
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import HamiltonianGate, Initialize, RYGate, SwapGate
from qiskit.synthesis.qft import synth_qft_full
from qiskit.visualization import plot_histogram
from qiskit_aer import Aer


def in_virtual_env() -> bool:
    return bool(getattr(sys, "real_prefix", None)) or (sys.prefix != sys.base_prefix)


def check_hermitian(mat: np.ndarray) -> bool:
    is_hermitian = np.allclose(mat, mat.T.conjugate(), rtol=1e-05, atol=1e-08)
    if is_hermitian:
        print("Please set the parameters!")
    else:
        print("Sorry! The input matrix should be Hermitian.")
    return is_hermitian


def run_quantum_circuit(
    A: np.ndarray,
    b: np.ndarray,
    c_num: int,
    b_num: int,
    r: int,
    t: float,
    shots: int,
) -> tuple[dict[str, int], QuantumCircuit]:
    ancilla_qbit = QuantumRegister(1, "ancilla")
    c_qreg = QuantumRegister(c_num, name="regC")
    b_qreg = QuantumRegister(b_num, name="regb")

    ancilla_cbit = ClassicalRegister(1, name="ancilla_c")
    b_creg = ClassicalRegister(b_num, name="regb_c")

    circ = QuantumCircuit(ancilla_qbit, c_qreg, b_qreg, ancilla_cbit, b_creg)

    init = Initialize(list(b))
    circ.append(init, b_qreg)

    circ.h(c_qreg)

    for i in range(c_num):
        time = t / (2 ** (c_num - i))
        gate = HamiltonianGate(A, time).control(1)
        qubits = [i + 1] + [c_num + j + 1 for j in range(b_num)]
        circ.append(gate, qubits)

    iqft = synth_qft_full(
        c_num,
        do_swaps=True,
        approximation_degree=0,
        inverse=True,
        name="IQFT",
    )
    circ.append(iqft, c_qreg)

    swap_gate = SwapGate()
    circ.append(swap_gate, [c_qreg[1], c_qreg[c_num - 1]])

    for i in range(c_num):
        theta = (2 ** (c_num - r - i)) * np.pi
        circ.append(RYGate(theta).control(1), [i + 1, 0])

    circ.append(swap_gate, [c_qreg[1], c_qreg[c_num - 1]])

    qft = synth_qft_full(
        c_num,
        do_swaps=True,
        approximation_degree=0,
        inverse=False,
        name="QFT",
    )
    circ.append(qft, c_qreg)

    for i in range(c_num - 1, -1, -1):
        time = t / (2 ** (c_num - i))
        gate = HamiltonianGate(-A, time).control(1)
        qubits = [i + 1] + [c_num + j + 1 for j in range(b_num)]
        circ.append(gate, qubits)

    circ.h(c_qreg)

    circ.measure(ancilla_qbit, ancilla_cbit)
    circ.measure(b_qreg, b_creg)

    backend = Aer.get_backend("aer_simulator")
    compiled = transpile(circ, backend)
    result = backend.run(compiled, shots=shots).result()

    return result.get_counts(), circ


def approximate_quantum_sol(sol: dict[str, int], b_num: int) -> np.ndarray:
    total = 0
    app_sol = np.zeros(2**b_num)

    for key, value in sol.items():
        if key[-1] == "1":
            total += value
            coord = int(key[:b_num], base=2)
            app_sol[coord] = value

    if total == 0:
        return app_sol
    return app_sol / total


def write_outputs(
    output_dir: Path,
    result: dict[str, int],
    circ: QuantumCircuit,
    csol: np.ndarray,
    qsol: np.ndarray,
    diff: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    histogram_path = output_dir / "histogram.png"
    circuit_path = output_dir / "circuit.txt"
    results_path = output_dir / "results.txt"

    fig = plot_histogram(result, figsize=(8, 6), bar_labels=True)
    fig.savefig(histogram_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The encoding cp1252 has a limited charset\..*",
            category=RuntimeWarning,
        )
        circuit_text = str(circ.draw(output="text"))
    circuit_path.write_text(circuit_text, encoding="utf-8")

    lines = [
        "============================== Final results ==============================",
        f"Exact solution = {csol}",
        f"Quantum solver solution = {qsol}",
        f"Norm of difference = {diff}",
        "",
        "Counts:",
    ]
    for key in sorted(result.keys()):
        lines.append(f"{key}: {result[key]}")
    results_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved histogram: {histogram_path}")
    print(f"Saved circuit text: {circuit_path}")
    print(f"Saved results: {results_path}")


def main() -> int:
    if not in_virtual_env():
        print(
            "Warning: virtual environment not detected. "
            "Use the project venv to avoid affecting global Python packages."
        )

    print("Please define the problem.")

    A = np.array(
        [[0, 1, 1, 0], [1, -1, 0, 0], [1, 0, -0.5, 0], [0, 0, 0, 1]],
        dtype=float,
    )
    b = np.array([0, 0, -0.5, 0], dtype=float)

    norm_b = LA.norm(b)
    A = A / norm_b
    b = b / norm_b

    csol = LA.solve(A, b)
    if not check_hermitian(A):
        return 1

    c_num = 4
    b_num = int(np.log2(len(b)))
    t = 2 * np.pi
    r = 5
    shots = 30000
    _ = (r, t)  # notebook defaults retained; experiment call uses explicit values below

    print("Running quantum circuit...")
    result, circ = run_quantum_circuit(A=A, b=b, c_num=c_num, b_num=b_num, r=6, t=3 * np.pi, shots=shots)
    qsol = approximate_quantum_sol(result, b_num)
    diff = LA.norm(qsol - csol)

    print("============================== Final results ==============================")
    print(f"Exact solution = {csol}")
    print(f"Quantum solver solution = {qsol}")
    print(f"Norm of difference = {diff}")

    output_dir = Path(__file__).resolve().parent / "output"
    write_outputs(output_dir, result, circ, csol, qsol, diff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
