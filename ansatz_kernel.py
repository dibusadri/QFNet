"""
Kernel Ansatz U_kernel(θ) para SASQuaTCh.

Implementa el bloque variacional que actúa como kernel en el dominio de Fourier.
Soporta dos tipos de ansatz:

- ``'strongly_entangling'`` (default): qml.StronglyEntanglingLayers,
  3 rotaciones (RY,RZ,RY) + CNOT por capa, params shape (L, N, 3).
- ``'basic_entangling'``: qml.BasicEntanglerLayers,
  1 rotación (RX) + CNOT por capa, params shape (L, N).
"""

from __future__ import annotations

import numpy as np
import pennylane as qml

_KERNEL_TEMPLATES = {
    "strongly_entangling": {
        "template": qml.StronglyEntanglingLayers,
        "params_per_qubit_per_layer": 3,
        "shape_suffix": (3,),
    },
    "basic_entangling": {
        "template": qml.BasicEntanglerLayers,
        "params_per_qubit_per_layer": 1,
        "shape_suffix": (),
    },
}


class KernelAnsatz:
    """Bloque U_kernel(θ) sobre qubits de datos.

    Args:
        num_qubits: Número de qubits de datos (sin incluir ancilla).
        num_layers: Número de capas del kernel ansatz.
        kernel_type: Tipo de kernel ansatz.
            ``'strongly_entangling'`` (default): RY,RZ,RY + CNOT por capa.
            ``'basic_entangling'``: RX + CNOT por capa (menos parámetros).
    """

    def __init__(
        self,
        num_qubits: int,
        num_layers: int = 3,
        kernel_type: str = "strongly_entangling",
    ) -> None:
        if kernel_type not in _KERNEL_TEMPLATES:
            raise ValueError(
                f"kernel_type desconocido: '{kernel_type}'. "
                f"Opciones: {list(_KERNEL_TEMPLATES)}"
            )
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.kernel_type = kernel_type
        self._ppqpl = _KERNEL_TEMPLATES[kernel_type]["params_per_qubit_per_layer"]
        self._template = _KERNEL_TEMPLATES[kernel_type]["template"]
        self._shape_suffix = _KERNEL_TEMPLATES[kernel_type]["shape_suffix"]

    @property
    def num_params(self) -> int:
        """Número total de parámetros: L * ppqpl * N."""
        return self.num_layers * self._ppqpl * self.num_qubits

    def forward(self, params: np.ndarray) -> None:
        """Aplica el kernel ansatz.

        Args:
            params: Array de forma ``(num_layers, num_qubits, ppqpl)``
                    (o ``(num_layers, num_qubits)`` para basic_entangling)
                    con los parámetros de las rotaciones.
        """
        target_shape = (self.num_layers, self.num_qubits) + self._shape_suffix
        params_reshaped = params.reshape(target_shape)
        self._template(
            params_reshaped,
            wires=range(self.num_qubits),
        )

    def __repr__(self) -> str:
        return (
            f"KernelAnsatz(num_qubits={self.num_qubits}, "
            f"num_layers={self.num_layers}, "
            f"kernel_type={self.kernel_type}, "
            f"num_params={self.num_params})"
        )
