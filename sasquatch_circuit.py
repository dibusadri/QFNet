"""
Circuito SASQuaTCh completo.

Arquitectura (según Figuras 1-3 del paper arXiv:2403.14753):

  |ψ⟩ → QFT⊗N → U_kernel(θ) → IQFT⊗N → H[ancilla] → U_p(θ) → medición ancilla

Donde:
  - |ψ⟩: estado inicial tras AmplitudeEmbedding en N qubits de datos
  - QFT⊗N / IQFT⊗N: transformada de Fourier cuántica por bloque
  - U_kernel(θ): StronglyEntanglingLayers (solo data qubits, 3 params/qubit/layer)
  - H: Hadamard en ancilla
  - U_p(θ): perceptron readout (CRX,RX,CRZ,RZ por data qubit)
  - Medición: qml.probs(wires=[ancilla]) → [P(0), P(1)]
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
import torch


class SASQuaTChCircuit:
    """Circuito SASQuaTCh completo.

    Args:
        n_data_qubits: Número de qubits de datos (N).
        l_kernel: Número de capas del kernel ansatz.
        diff_method: Método de diferenciación ('backprop' o 'parameter-shift').
    """

    def __init__(
        self,
        n_data_qubits: int,
        l_kernel: int = 3,
        diff_method: str = "backprop",
    ) -> None:
        self.n_data = n_data_qubits
        self.n_total = n_data_qubits + 1  # +1 ancilla
        self.l_kernel = l_kernel
        self.diff_method = diff_method

        self.ancilla_wire = n_data_qubits  # el último wire

        # Parámetros derivados
        self.params_kernel = l_kernel * 3 * n_data_qubits
        self.params_perceptron = 4 * n_data_qubits
        self.total_params = self.params_kernel + self.params_perceptron

        # Crear el dispositivo y el QNode
        self._dev = qml.device("default.qubit", wires=self.n_total)
        self._qnode = qml.QNode(
            self._circuit,
            self._dev,
            diff_method=self.diff_method,
            interface="torch",
        )

    def _circuit(
        self,
        inputs: torch.Tensor,
        kernel_params: torch.Tensor,
        perceptron_params: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Circuito PennyLane interno.

        Args:
            inputs: Vector amplitude-encoded de longitud 2^N (debe llamarse
                    ``inputs`` para compatibilidad con TorchLayer).
            kernel_params: Parámetros del kernel, shape (L, N, 3).
            perceptron_params: Parámetros del perceptron, shape (4*N,).

        Returns:
            ``[P(0), P(1)]`` del qubit ancilla.
        """
        # 1. Amplitude Encoding en data qubits
        #    NOTA: features ya vienen pre-normalizadas desde encode_review(),
        #    por lo que normalize=False. Si se cambia la generación de features,
        #    cambiar a normalize=True.
        qml.AmplitudeEmbedding(
            features=inputs,
            wires=range(self.n_data),
            normalize=False,
        )

        # 2. QFT⊗N
        qml.QFT(wires=range(self.n_data))

        # 3. U_kernel(θ) — SOLO data qubits
        qml.StronglyEntanglingLayers(
            kernel_params,
            wires=range(self.n_data),
        )

        # 4. IQFT⊗N (QFT inverso)
        qml.adjoint(qml.QFT)(wires=range(self.n_data))

        # 5. Hadamard en ancilla
        qml.Hadamard(wires=[self.ancilla_wire])

        # 6. U_p(θ) — Perceptron readout
        #    Por cada data qubit: CRX, RX, CRZ, RZ
        for i in range(self.n_data):
            base = 4 * i
            qml.CRX(perceptron_params[base + 0], wires=[i, self.ancilla_wire])
            qml.RX(perceptron_params[base + 1], wires=self.ancilla_wire)
            qml.CRZ(perceptron_params[base + 2], wires=[i, self.ancilla_wire])
            qml.RZ(perceptron_params[base + 3], wires=self.ancilla_wire)

        # 7. Medición — probabilidad de medir |1⟩ en el ancilla (clase positiva)
        return qml.probs(wires=[self.ancilla_wire])

    def to_torch_layer(self) -> qml.qnn.TorchLayer:
        """Convierte el circuito en una capa PyTorch (TorchLayer).

        Returns:
            ``qml.qnn.TorchLayer`` listo para integrar en un ``nn.Module``.
        """
        weight_shapes = {
            "kernel_params": (self.l_kernel, self.n_data, 3),
            "perceptron_params": (self.params_perceptron,),
        }
        return qml.qnn.TorchLayer(self._qnode, weight_shapes)

    def __repr__(self) -> str:
        return (
            f"SASQuaTChCircuit(n_data={self.n_data}, "
            f"n_total={self.n_total}, "
            f"l_kernel={self.l_kernel}, "
            f"params_kernel={self.params_kernel}, "
            f"params_perceptron={self.params_perceptron}, "
            f"total_params={self.total_params})"
        )
