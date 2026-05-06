"""
Circuito SASQuaTCh completo.

Arquitectura (según Figuras 1-3 del paper arXiv:2403.14753):

  |ψ⟩ → QFT⊗N → U_kernel(θ) → IQFT⊗N → H[ancilla] → U_p(θ) → medición ancilla

Donde:
  - |ψ⟩: estado inicial tras AmplitudeEmbedding en N qubits de datos
  - QFT⊗N / IQFT⊗N: transformada de Fourier cuántica por bloque
  - U_kernel(θ): kernel ansatz (solo data qubits, tipo configurable)
  - H: Hadamard en ancilla
  - U_p(θ): perceptron readout (CRX,RX,CRZ,RZ por data qubit)
  - Medición: qml.probs(wires=[ancilla]) → [P(0), P(1)]

Tipos de kernel ansatz:
  - ``'strongly_entangling'`` (default): qml.StronglyEntanglingLayers,
    3 rotaciones (RY,RZ,RY) + CNOT por capa, params shape (L, N, 3).
  - ``'basic_entangling'``: qml.BasicEntanglerLayers,
    1 rotación (RX) + CNOT por capa, params shape (L, N).
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pennylane as qml
import torch


def _detect_backend(
    preferred: str = "auto",
    diff_method: str = "backprop",
) -> tuple[str, str, str]:
    """Auto-detecta el mejor backend disponible.

    Prioridad en modo ``'auto'``:
        1. ``lightning.gpu`` si hay CUDA + pennylane-lightning-gpu instalado.
        2. ``default.qubit`` con backprop (~7-20× más rápido que
           lightning.qubit + parameter-shift).
        3. ``lightning.qubit`` solo si se pide explícitamente.

    Args:
        preferred: Backend preferido. 'auto' = prioridad por velocidad.
        diff_method: Método de diferenciación deseado ('backprop' o
            'parameter-shift'). Se ajusta automáticamente si el backend
            no lo soporta.

    Returns:
        (backend_name, info_string, effective_diff_method) donde
        backend_name es el nombre para qml.device(), info_string
        describe qué se seleccionó, y effective_diff_method es el
        diff_method ajustado por compatibilidad.
    """
    effective_dm = diff_method

    # ── GPU (CUDA) ──
    has_gpu = False
    try:
        has_gpu = torch.cuda.is_available()
    except Exception:
        pass

    if has_gpu or preferred == "lightning.gpu":
        try:
            importlib.import_module("pennylane_lightning_gpu")
            return "lightning.gpu", "lightning.gpu (CUDA C++ GPU)", effective_dm
        except ImportError:
            if preferred == "lightning.gpu":
                raise RuntimeError(
                    "lightning.gpu solicitado pero no está instalado. "
                    "Instálalo con: pip install pennylane-lightning-gpu"
                )
            # Si no hay GPU y era 'auto', continuar a CPU

    # ── default.qubit (Python, backprop ~7-20× más rápido que
    #    lightning.qubit + parameter-shift) ──
    #    En modo 'auto', default.qubit + backprop es la opción más rápida.
    if preferred == "default.qubit" or preferred == "auto":
        return "default.qubit", "default.qubit (Python, backprop rápido)", effective_dm

    # ── lightning.qubit (C++ CPU, ~10-100× más rápido que default.qubit
    #    PARA SIMULACIÓN, pero NO soporta backprop con qml.probs()) ──
    #    Solo se usa si el usuario lo pide explícitamente.
    #    Al usar parameter-shift el entrenamiento se vuelve más lento que
    #    default.qubit + backprop.
    if preferred == "lightning.qubit":
        try:
            importlib.import_module("pennylane_lightning")
            if effective_dm == "backprop":
                warnings.warn(
                    "lightning.qubit no soporta backprop con qml.probs() → "
                    "usando parameter-shift. "
                    "default.qubit + backprop es ~7-20x más rápido."
                )
                effective_dm = "parameter-shift"
            return "lightning.qubit", "lightning.qubit (C++ CPU)", effective_dm
        except ImportError:
            raise RuntimeError(
                "lightning.qubit solicitado pero no está instalado. "
                "Instálalo con: pip install pennylane-lightning"
            )

    # ── Fallback (no debería llegar aquí) ──
    return "default.qubit", "default.qubit (Python, backprop rápido)", effective_dm


class SASQuaTChCircuit:
    """Circuito SASQuaTCh completo.

    Args:
        n_data_qubits: Número de qubits de datos (N).
        l_kernel: Número de capas del kernel ansatz.
        kernel_type: Tipo de kernel ansatz.
            ``'strongly_entangling'`` (default): RY,RZ,RY + CNOT por capa.
            ``'basic_entangling'``: RX + CNOT por capa (menos parámetros).
        diff_method: Método de diferenciación ('backprop' o 'parameter-shift').
    """

    KERNEL_REGISTRY = {
        "strongly_entangling": {
            "template": qml.StronglyEntanglingLayers,
            "shape_desc": (None, None, 3),  # (L, N, 3)
            "params_per_qubit_per_layer": 3,
        },
        "basic_entangling": {
            "template": qml.BasicEntanglerLayers,
            "shape_desc": (None, None),      # (L, N)
            "params_per_qubit_per_layer": 1,
        },
    }

    def __init__(
        self,
        n_data_qubits: int,
        l_kernel: int = 3,
        kernel_type: str = "strongly_entangling",
        diff_method: str = "backprop",
        device_backend: str = "auto",
    ) -> None:
        if kernel_type not in self.KERNEL_REGISTRY:
            raise ValueError(
                f"kernel_type desconocido: '{kernel_type}'. "
                f"Opciones: {list(self.KERNEL_REGISTRY)}"
            )
        self.n_data = n_data_qubits
        self.n_total = n_data_qubits + 1  # +1 ancilla
        self.l_kernel = l_kernel
        self.kernel_type = kernel_type
        self.diff_method = diff_method
        self.device_backend = device_backend

        self.ancilla_wire = n_data_qubits  # el último wire

        # Parámetros derivados
        ppqpl = self.KERNEL_REGISTRY[kernel_type]["params_per_qubit_per_layer"]
        self.params_kernel = l_kernel * ppqpl * n_data_qubits
        self.params_perceptron = 4 * n_data_qubits
        self.total_params = self.params_kernel + self.params_perceptron

        # ── Autodetectar backend ──
        backend_name, backend_info, effective_dm = _detect_backend(
            device_backend, self.diff_method
        )
        self._device_name = backend_name
        self.diff_method = effective_dm  # actualizar por si se ajustó
        print(f"  Usando backend: {backend_info}")
        print(f"  diff_method: {self.diff_method}")

        # Crear el dispositivo y el QNode
        self._dev = qml.device(backend_name, wires=self.n_total)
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

        # 3. U_kernel(θ) — SOLO data qubits (tipo configurable)
        kernel_template = self.KERNEL_REGISTRY[self.kernel_type]["template"]
        kernel_template(kernel_params, wires=range(self.n_data))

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

        El shape de ``kernel_params`` depende del tipo de kernel:
        ``strongly_entangling`` → ``(L, N, 3)``, ``basic_entangling`` → ``(L, N)``.

        Returns:
            ``qml.qnn.TorchLayer`` listo para integrar en un ``nn.Module``.
        """
        if self.kernel_type == "strongly_entangling":
            kernel_shape = (self.l_kernel, self.n_data, 3)
        elif self.kernel_type == "basic_entangling":
            kernel_shape = (self.l_kernel, self.n_data)
        else:
            raise ValueError(f"kernel_type no soportado: {self.kernel_type}")

        weight_shapes = {
            "kernel_params": kernel_shape,
            "perceptron_params": (self.params_perceptron,),
        }
        return qml.qnn.TorchLayer(self._qnode, weight_shapes)

    def __repr__(self) -> str:
        return (
            f"SASQuaTChCircuit(n_data={self.n_data}, "
            f"n_total={self.n_total}, "
            f"l_kernel={self.l_kernel}, "
            f"kernel_type={self.kernel_type}, "
            f"device={self._device_name}, "
            f"params_kernel={self.params_kernel}, "
            f"params_perceptron={self.params_perceptron}, "
            f"total_params={self.total_params})"
        )
