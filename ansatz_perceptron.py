"""
Perceptron Readout U_p(θ) para SASQuaTCh.

Implementa el bloque de lectura que transfiere información de los qubits
de datos al qubit ancilla.

Por cada qubit de datos q_i:
  1. CRX(θ₁, control=q_i, target=ancilla)  — RX controlada
  2. RX(θ₂, wires=ancilla)                  — RX sin controlar (bias)
  3. CRZ(θ₃, control=q_i, target=ancilla)  — RZ controlada
  4. RZ(θ₄, wires=ancilla)                  — RZ sin controlar (bias)

Total: 4 parámetros por qubit de datos = 4 * N.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml


class PerceptronAnsatz:
    """Bloque U_p(θ): perceptron readout con ancilla.

    Args:
        num_data_qubits: Número de qubits de datos (N).
        ancilla_wire: Índice del wire ancilla (por defecto N).
    """

    def __init__(self, num_data_qubits: int, ancilla_wire: int | None = None) -> None:
        self.num_data_qubits = num_data_qubits
        self.ancilla_wire = ancilla_wire if ancilla_wire is not None else num_data_qubits

    @property
    def num_params(self) -> int:
        """Número total de parámetros: 4 * N."""
        return 4 * self.num_data_qubits

    def forward(self, params: np.ndarray) -> None:
        """Aplica el perceptron readout.

        Por cada qubit de datos q_i (i = 0, ..., N-1):
          CRX(θ[4i],   q_i → ancilla)
          RX(θ[4i+1],  ancilla)
          CRZ(θ[4i+2], q_i → ancilla)
          RZ(θ[4i+3],  ancilla)

        Args:
            params: Array 1-D de longitud ``4 * num_data_qubits``.
        """
        for i in range(self.num_data_qubits):
            base = 4 * i
            qml.CRX(params[base + 0], wires=[i, self.ancilla_wire])
            qml.RX(params[base + 1], wires=self.ancilla_wire)
            qml.CRZ(params[base + 2], wires=[i, self.ancilla_wire])
            qml.RZ(params[base + 3], wires=self.ancilla_wire)

    def __repr__(self) -> str:
        return (
            f"PerceptronAnsatz(num_data_qubits={self.num_data_qubits}, "
            f"ancilla_wire={self.ancilla_wire}, "
            f"num_params={self.num_params})"
        )
