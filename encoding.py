"""
Amplitude Encoding wrapper.

Convierte un vector clásico normalizado en un estado cuántico
mediante ``qml.AmplitudeEmbedding``.
"""

from __future__ import annotations

import pennylane as qml


class AmplitudeEncoding:
    """Capa de amplitude encoding para un conjunto de qubits.

    Args:
        num_qubits: Número de qubits a codificar.
        wires: Lista de wires (opcional; por defecto ``range(num_qubits)``).
    """

    def __init__(self, num_qubits: int, wires: Optional[list] = None) -> None:
        self.num_qubits = num_qubits
        self.wires = wires or list(range(num_qubits))

    def forward(self, features: list[float]) -> None:
        """Aplica la codificación por amplitudes.

        Args:
            features: Vector de longitud ``2^num_qubits`` normalizado.
        """
        qml.AmplitudeEmbedding(
            features=features,
            wires=self.wires,
            normalize=True,  # asegura normalización aunque ya lo esté
        )

    def __repr__(self) -> str:
        return f"AmplitudeEncoding(num_qubits={self.num_qubits})"
