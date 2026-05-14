"""
Circuito SASQuaTCh completo.
 
Arquitectura (según Figuras 1-3 del paper arXiv:2403.14753):
 
  |ψ⟩ → QFT⊗N → U_kernel(θ) → IQFT⊗N → H[ancilla] → U_p(θ) → medición ancilla

Con data re-uploading (reupload > 1):
  [AmpEmbed → QFT⊗N → U_kernel(θ_i) → IQFT⊗N] × R → H[ancilla] → U_p(θ) → medición
 
Donde:
  - |ψ⟩: estado inicial tras AmplitudeEmbedding en N qubits de datos
  - QFT⊗N / IQFT⊗N: transformada de Fourier cuántica por bloque
  - U_kernel(θ): kernel ansatz (solo data qubits, tipo configurable)
  - H: Hadamard en ancilla
  - U_p(θ): perceptron readout (CRX,RX,CRZ,RZ por data qubit)
  - Medición: qml.probs(wires=[ancilla]) → [P(0), P(1)]
  - R: reupload, número de codificaciones de datos (1 = sin re-uploading)
 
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


class _SqueezeQNode:
    """Proxy de QNode que procesa el batch muestra a muestra para evitar
    que PennyLane active parameter broadcasting.

    TorchLayer pasa ``inputs`` con shape (batch, 2^N). PennyLane interpreta
    cualquier dimension extra como parameter broadcasting, y AmplitudeEmbedding
    (MottonenStatePreparation internamente) NO soporta broadcasting con
    12+ qubits. Este proxy itera sobre el batch, llamando al QNode real
    con una sola muestra sin dimension batch cada vez, y apila los resultados.
    """

    def __init__(self, qnode: qml.QNode):
        self._qnode = qnode

    def __call__(self, *args, **kwargs):
        # kwargs tiene 'inputs' como key principal (por TorchLayer)
        if "inputs" in kwargs:
            inputs = kwargs["inputs"]
            if inputs.dim() >= 2 and inputs.shape[0] > 0:
                # Procesar cada muestra individualmente para evitar broadcasting
                results = []
                for i in range(inputs.shape[0]):
                    kwargs_i = dict(kwargs)
                    kwargs_i["inputs"] = inputs[i].squeeze(0)  # (2^N,)
                    results.append(self._qnode(*args, **kwargs_i))
                return torch.stack(results, dim=0)  # (batch, 2)
        return self._qnode(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._qnode, name)

class SASQuaTChCircuit:
    """Circuito SASQuaTCh completo.
 
    Args:
        n_data_qubits: Número de qubits de datos (N).
        l_kernel: Número de capas del kernel ansatz.
        kernel_type: Tipo de kernel ansatz.
            ``'strongly_entangling'`` (default): RY,RZ,RY + CNOT por capa.
            ``'basic_entangling'``: RX + CNOT por capa (menos parámetros).
        diff_method: Método de diferenciación ('backprop' o 'parameter-shift').
        reupload: Data re-uploading factor (1 = sin re-uploading, >1 = R
            codificaciones de datos intercaladas con capas de kernel).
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
        reupload: int = 1,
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
        self.reupload = reupload
        self._use_iqft = True  # SASQuaTCh aplica IQFT tras cada kernel
 
        self.ancilla_wire = n_data_qubits  # el último wire
 
        # Parámetros derivados
        ppqpl = self.KERNEL_REGISTRY[kernel_type]["params_per_qubit_per_layer"]
        self.params_kernel = reupload * l_kernel * ppqpl * n_data_qubits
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
        """Circuito PennyLane interno (sin dimension batch).
 
        Arquitectura SASQuaTCh (con data re-uploading):
          [AmpEmbed -> QFT -> U_kernel -> IQFT] × reupload -> H[ancilla] -> U_p -> medicion
 
        Args:
            inputs: Vector amplitude-encoded de longitud 2^N (sin dimension
                    batch; el wrapper _circuit_wrapper ya ha hecho squeeze).
            kernel_params: Parametros del kernel, shape 1D (total_params,) para
                           evitar que PennyLane active broadcasting. Se hace
                           reshape interno a (R, L, N, 3) si reupload>1.
            perceptron_params: Parametros del perceptron, shape (4*N,).
 
        Returns:
            ``[P(0), P(1)]`` del qubit ancilla (sin dimension batch).
        """
        kernel_template = self.KERNEL_REGISTRY[self.kernel_type]["template"]
 
        # Reshape kernel_params para data re-uploading (evita broadcasting de PL)
        if self.reupload > 1:
            kp = kernel_params.reshape(self.reupload, self.l_kernel,
                                       self.n_data, 3)
        else:
            kp = kernel_params  # ya tiene shape (L, N, 3)
 
        # Data re-uploading loop: [AmplitudeEmbedding -> QFT -> U_kernel -> IQFT] × reupload
        #    NOTA: features ya vienen pre-normalizadas desde encode_review(),
        #    por lo que normalize=False. Si se cambia la generacion de features,
        #    cambiar a normalize=True.
        for step in range(self.reupload):
            # Amplitude Encoding en data qubits
            qml.AmplitudeEmbedding(
                features=inputs,
                wires=range(self.n_data),
                normalize=False,
            )
            # QFT⊗N
            qml.QFT(wires=range(self.n_data))
            # U_kernel(θ) — SOLO data qubits (tipo configurable)
            kernel_template(kp[step], wires=range(self.n_data))
            # IQFT⊗N (QFT inverso)
            qml.adjoint(qml.QFT)(wires=range(self.n_data))
 
        # Hadamard en ancilla
        qml.Hadamard(wires=[self.ancilla_wire])
 
        # U_p(θ) — Perceptron readout
        #    Por cada data qubit: CRX, RX, CRZ, RZ
        for i in range(self.n_data):
            base = 4 * i
            qml.CRX(perceptron_params[base + 0], wires=[i, self.ancilla_wire])
            qml.RX(perceptron_params[base + 1], wires=self.ancilla_wire)
            qml.CRZ(perceptron_params[base + 2], wires=[i, self.ancilla_wire])
            qml.RZ(perceptron_params[base + 3], wires=self.ancilla_wire)
 
        # Medicion — probabilidad de medir |1⟩ en el ancilla (clase positiva)
        return qml.probs(wires=[self.ancilla_wire])

    def to_torch_layer(self) -> qml.qnn.TorchLayer:
        """Convierte el circuito en una capa PyTorch (TorchLayer).
 
        El shape de ``kernel_params`` siempre es 1D (total_kernel_params,)
        para evitar que PennyLane active parameter broadcasting con shapes
        multidimensionales. El reshape a (R, L, N, 3) se hace dentro de
        ``_circuit``.
 
        Returns:
            ``qml.qnn.TorchLayer`` listo para integrar en un ``nn.Module``.
        """
        weight_shapes = {
            "kernel_params": (self.params_kernel,),
            "perceptron_params": (self.params_perceptron,),
        }
        return qml.qnn.TorchLayer(
            _SqueezeQNode(self._qnode), weight_shapes
        )
 
    def __repr__(self) -> str:
        return (
            f"SASQuaTChCircuit(n_data={self.n_data}, "
            f"n_total={self.n_total}, "
            f"l_kernel={self.l_kernel}, "
            f"kernel_type={self.kernel_type}, "
            f"reupload={self.reupload}, "
            f"device={self._device_name}, "
            f"params_kernel={self.params_kernel}, "
            f"params_perceptron={self.params_perceptron}, "
            f"total_params={self.total_params})"
        )
