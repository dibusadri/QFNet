"""
Kernel Ansatz U_kernel(θ) para SASQuaTCh.

Implementa el bloque variacional que actúa como kernel en el dominio de Fourier.
Usa ``qml.StronglyEntanglingLayers`` con 3 rotaciones por qubit por capa
(RY, RZ, RY) + CNOT entangling, aplicado SOLO a los qubits de datos.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml


class KernelAnsatz:
    """Bloque U_kernel(θ) = StronglyEntanglingLayers sobre qubits de datos.

    Args:
        num_qubits: Número de qubits de datos (sin incluir ancilla).
        num_layers: Número de capas del kernel ansatz.
    """

    def __init__(self, num_qubits: int, num_layers: int = 3) -> None:
        self.num_qubits = num_qubits
        self.num_layers = num_layers

    @property
    def num_params(self) -> int:
        """Número total de parámetros: L * 3 * N."""
        return self.num_layers * 3 * self.num_qubits

    def forward(self, params: np.ndarray) -> None:
        """Aplica el kernel ansatz.

        Args:
            params: Array de forma ``(num_layers, num_qubits, 3)`` con los
                    parámetros de las rotaciones.
        """
        # Reshape a (L, N, 3) si viene plano
        params_reshaped = params.reshape(self.num_layers, self.num_qubits, 3)
        qml.StronglyEntanglingLayers(
            params_reshaped,
            wires=range(self.num_qubits),
        )

    def __repr__(self) -> str:
        return (
            f"KernelAnsatz(num_qubits={self.num_qubits}, "
            f"num_layers={self.num_layers}, "
            f"num_params={self.num_params})"
        )
