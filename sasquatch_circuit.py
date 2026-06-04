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

.. warning::

    Data re-uploading (reupload > 1) con batch_size > 1 requiere el
    **monkey-patch de MottonenStatePreparation** (``_mottonen_patch.py``).
    PennyLane rechaza broadcasting en ``AmplitudeEmbedding`` cuando los
    qubits no están en |0⟩ (segunda llamada en adelante) mediante un
    guard clause artificial en ``mottonen.py:411-416``. El código
    subyacente YA SOPORTA broadcasting; el patch simplemente elimina
    ese check.

    Los entry points (``run_imdb.py``, ``main.py``) aplican el patch
    automáticamente. Para usar este circuito fuera de ellos:

    .. code-block:: python

        from _mottonen_patch import apply_patch as _apply_mottonen_patch
        _apply_mottonen_patch()
        # AHORA se puede instanciar SASQuaTChCircuit con reupload > 1

.. note::

    **Rendimiento**: El monkey-patch resuelve el error pero no acelera
    la ejecución. Mottonen genera ~4095 puertas por muestra
    independientemente del batch. Con 12 qubits y reupload=2:
    ~8.9h/epoch (batch_size=32). Reducir qubits acelera
    exponencialmente: 8 qubits ≈ 16× más rápido (~30 min/epoch).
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
        2. ``default.qubit`` con backprop, la opción más rápida para nuestro
           circuito (pocos qubits, muchos parámetros).
        3. ``lightning.qubit`` solo si se pide explícitamente.

    Notas sobre métodos de diferenciación alternativos:

    - ``diff_method='adjoint'`` (lightning.qubit): NO compatible con
      ``qml.probs()`` en PennyLane 0.44.1. Lanza
      ``QuantumFunctionError: does not support adjoint``.

    - ``diff_method='parameter-shift'`` (lightning.qubit): Funciona, pero
      con batch=32 (nuestro caso real) solo es ~1.1× más rápido que
      backprop/default.qubit. La ganancia es marginal porque parameter-shift
      requiere 2×P evaluaciones del circuito (P = num. parámetros) por batch,
      mientras que backprop ejecuta 1 forward + 1 backward con costo O(2^N).

    - **Shots** (``qml.probs(wires=..., shots=N)``): Incompatible con
      ``diff_method='backprop'``. Para usar shots habría que cambiar a
      ``parameter-shift``, pero el costo O(P) con P ~ 500 lo haría más
      lento que backprop con N modestos (N <= 12). Shots serían beneficiosos
      solo con circuitos muy anchos (N >> 12) y superficiales (P pequeño).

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

    # ── default.qubit (Python, backprop) ──
    #    Para nuestro circuito (N <= 12, P ~ 500), backprop + default.qubit
    #    es la opción más rápida porque:
    #      - backprop: 1 forward + 1 backward con costo O(2^N)
    #      - parameter-shift: 2*P forwards con costo O(2^N) cada uno
    #      - Con N=10, 2^N=1024; con P=500, 2*P=1000. La diferencia es mínima
    #        y parameter-shift no se beneficia del batching como backprop.
    if preferred == "default.qubit" or preferred == "auto":
        return "default.qubit", "default.qubit (Python, backprop rápido)", effective_dm

    # ── lightning.qubit (C++ CPU) ──
    #    Solo se usa si el usuario lo pide explícitamente.
    #    NO soporta backprop con qml.probs(). Tampoco soporta adjoint.
    #    Con parameter-shift la ganancia es marginal (~1.1× con batch=32).
    if preferred == "lightning.qubit":
        try:
            importlib.import_module("pennylane_lightning")
            if effective_dm == "backprop":
                warnings.warn(
                    "lightning.qubit no soporta backprop con qml.probs() → "
                    "usando parameter-shift. "
                    "Nota: con batch=32 la ganancia es solo ~1.1× frente a "
                    "default.qubit + backprop."
                )
                effective_dm = "parameter-shift"
            elif effective_dm == "adjoint":
                warnings.warn(
                    "lightning.qubit + adjoint no es compatible con qml.probs() "
                    "en PennyLane 0.44.1 → usando parameter-shift."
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
        reupload: Data re-uploading factor (1 = sin re-uploading, >1 = R
            codificaciones de datos intercaladas con capas de kernel).
        use_iqft: Si es True (default), aplica IQFT tras cada kernel.
            Si es False, omite la IQFT (modo Quantum FNet).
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
        use_iqft: bool = True,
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
        self._use_iqft = use_iqft  # SASQuaTCh: True (aplica IQFT); QFNet: False (omite IQFT)
 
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
        """Circuito PennyLane interno.
 
        Arquitectura SASQuaTCh (con data re-uploading):
          [AmpEmbed -> QFT -> U_kernel -> IQFT] × reupload -> H[ancilla] -> U_p -> medicion
 
        El broadcasting funciona gracias al monkey-patch
        ``_mottonen_patch.apply_patch()`` que elimina la restriccion
        artificial de MottonenStatePreparation. ``weight_shapes`` declara
        ``kernel_params`` con shape 4D para que PennyLane no añada
        dimension de batch a los pesos.
 
        Args:
            inputs: Vector amplitude-encoded con shape (batch, 2^N).
            kernel_params: Parametros del kernel con shape
                (reupload, l_kernel, n_data, ppqpl).
            perceptron_params: Parametros del perceptron, shape (4*N,).
 
        Returns:
            ``[P(0), P(1)]`` del qubit ancilla.
        """
        kernel_template = self.KERNEL_REGISTRY[self.kernel_type]["template"]
 
        # kernel_params ya llega con shape (R, L, N, 3) o (R, L, N)
        # desde weight_shapes. No necesita reshape.
        kp = kernel_params
 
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
            # IQFT⊗N (QFT inverso) — solo si use_iqft=True
            if self._use_iqft:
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
 
        ``weight_shapes`` declara ``kernel_params`` con shape 4D (o 3D
        para basic_entangling) para que PennyLane no añada dimension
        de batch a los pesos. El broadcasting de AmplitudeEmbedding
        funciona gracias al monkey-patch ``_mottonen_patch.apply_patch()``
        que DEBE llamarse antes de instanciar cualquier circuito.
 
        Returns:
            ``qml.qnn.TorchLayer`` listo para integrar en un ``nn.Module``.
        """
        ppqpl = self.KERNEL_REGISTRY[self.kernel_type]["params_per_qubit_per_layer"]
        if ppqpl > 1:
            kernel_shape = (self.reupload, self.l_kernel, self.n_data, ppqpl)
        else:
            kernel_shape = (self.reupload, self.l_kernel, self.n_data)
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
            f"reupload={self.reupload}, "
            f"use_iqft={self._use_iqft}, "
            f"device={self._device_name}, "
            f"params_kernel={self.params_kernel}, "
            f"params_perceptron={self.params_perceptron}, "
            f"total_params={self.total_params})"
        )
