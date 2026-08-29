"""Quantum circuit construction and simulation for Shor's Algorithm.

This module provides the quantum components needed for:
    - Modular exponentiation gate implementation
    - Quantum Fourier Transform operations
    - Complete Shor's circuit construction
    - Circuit simulation

NOTE on scalability:
    The ModularExponentiationGate is implemented as an explicit permutation
    matrix of dimension 2^n_target × 2^n_target. This is fine for small
    integers (N <= 255 with 8-bit target register) but does not scale to
    cryptographically-sized integers, which would require decomposing the
    modular multiplication into elementary reversible gates. For the scope
    of this assignment, the explicit-matrix approach is correct and clear.
"""

from collections.abc import Sequence

import cirq
import numpy as np

from src.classical_math import modular_exponentiation


class ModularExponentiationGate(cirq.Gate):
    """
    Quantum gate that performs modular multiplication:
        |y⟩ → |y * power mod N⟩       (only on states y < N)

    For the controlled version used in QPE, each control qubit j
    applies a multiplication by a^(2^j) mod N on the target register.

    This gate is implemented as a classical permutation matrix
    (valid for small N used in this assignment).
    """

    def __init__(
        self,
        base: int,
        power: int,
        modulus: int,
        target_size: int,
    ) -> None:
        super().__init__()
        self._base = base
        self._power = power  # a^(2^j) mod N
        self._modulus = modulus
        self._target_size = target_size

    def _num_qubits_(self) -> int:
        return self._target_size

    def num_qubits(self) -> int:
        """Return the number of target qubits touched by the gate."""
        return self._target_size

    def _qid_shape_(self) -> tuple[int, ...]:
        """Expose the gate's qubit shape to Cirq."""
        return (2,) * self._target_size

    def _unitary_(self) -> np.ndarray:
        """Build the permutation unitary for multiplication by
        `power` mod N.
        """
        dim = 1 << self._target_size
        U = np.zeros((dim, dim), dtype=complex)
        for y in range(dim):
            if y < self._modulus:
                # Multiply y by power mod N
                y_new = (y * self._power) % self._modulus
            else:
                # States >= N map to themselves (these states are never
                # reached because the target register starts in |1⟩ and stays
                # < N).
                y_new = y
            U[y_new, y] = 1.0
        return U

    def __str__(self) -> str:
        return f"×{self._power} mod {self._modulus}"

    def __repr__(self) -> str:
        return f"ModExp(base={self._base}, power={self._power}, mod={self._modulus})"


def build_inverse_qft(qubits: Sequence[cirq.Qid]) -> list[cirq.Operation]:
    """Build Inverse Quantum Fourier Transform circuit.

    The IQFT extracts phase information encoded in the amplitudes of the control
    register after phase kickback.
    """
    ops: list[cirq.Operation] = []
    n = len(qubits)
    for i in range(n):
        # Controlled phase rotations from previous qubits
        for j in range(i):
            exponent = -1.0 / (1 << (i - j))
            ops.append(cirq.CZPowGate(exponent=exponent)(qubits[j], qubits[i]))
        # Hadamard
        ops.append(cirq.H(qubits[i]))
    # Reverse qubit order via SWAPs
    for i in range(n >> 1):
        ops.append(cirq.SWAP(qubits[i], qubits[n - 1 - i]))
    return ops


def build_shor_circuit(
    N: int,
    a: int,
) -> tuple[cirq.Circuit, Sequence[cirq.Qid], int]:
    """
    Build Shor's quantum circuit for period finding.

    Architecture:
        Control register (n_count qubits): |0⟩ → H → controlled-U →
        IQFT → Measure
        Target register (n_target qubits): |1⟩ → receives modular
        multiplications

    Sizing:
        n_target = ceil(log2(N))  # enough qubits to hold values 0..N-1
        n_count = 2 * n_target    # standard QPE precision (Shor 1994)

    Args:
        N: integer to factor
        a: random base coprime to N

    Returns:
        circuit: the Cirq Circuit object
        control_qubits: list of control qubits (those that will be measured)
        n_count: number of control qubits (used by post-processing)
    """
    n_target = N.bit_length()  # qubits needed to represent values < N
    n_count = 2 * n_target  # standard 2n precision for QPE

    control_qubits = cirq.LineQubit.range(0, n_count)
    target_qubits = cirq.LineQubit.range(n_count, n_count + n_target)

    circuit = cirq.Circuit()

    # Step 1: Initialise target register to |1⟩
    circuit.append(cirq.X(target_qubits[0]))

    # Step 2: Hadamard on all control qubits
    circuit.append(cirq.H.on_each(*control_qubits))

    # Step 3: Controlled modular exponentiation
    # Control qubit j applies: U^(2^j) = multiplication
    # by a^(2^j) mod N
    for j, ctrl in enumerate(control_qubits):
        power = modular_exponentiation(a, 1 << j, N)
        gate = ModularExponentiationGate(a, power, N, n_target)
        circuit.append(gate.on(*target_qubits).controlled_by(ctrl))

    # Step 4: Inverse QFT on control register
    circuit.append(build_inverse_qft(control_qubits.copy()))

    # Step 5: Measure control register
    circuit.append(cirq.measure(*control_qubits, key="phase"))

    return circuit, control_qubits.copy(), n_count


def run_circuit(circuit: cirq.Circuit, repetitions: int = 2048) -> list[int]:
    """Simulate the quantum circuit and return measurement results.

    Args:
        circuit: Cirq Circuit
        repetitions: number of shots

    Returns:
        List of measured integer values from the control register.
    """
    result = cirq.Simulator().run(circuit, repetitions=repetitions)

    # Convert bitstring measurements to integers (little-endian)
    measurements = result.measurements["phase"]
    values: list[int] = []
    for bitstring in measurements:
        val = 0
        for i, bit in enumerate(bitstring):
            val += int(bit) << i
        values.append(val)
    return values
