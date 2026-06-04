"""
Circuito Quantum FNet (variante SASQuaTCh sin IQFT).

Arquitectura:
  |ψ⟩ → QFT⊗N → U_kernel(θ) → H[ancilla] → U_p(θ) → medicion ancilla

Con data re-uploading (reupload > 1):
  [AmpEmbed → QFT⊗N → U_kernel(θ_i)] × R → H[ancilla] → U_p(θ) → medicion

Comparado con SASQuaTCh, se elimina la IQFT⊗N. Esto sigue la
intuicion del paper FNet (https://arxiv.org/abs/2105.03824):
mezclar en el dominio de frecuencias es suficiente, y la transformada
inversa no es necesaria para que la red aprenda representaciones utiles.

Donde:
  - |ψ⟩: estado inicial tras AmplitudeEmbedding en N qubits de datos
  - QFT⊗N: transformada de Fourier cuantica por bloque
  - U_kernel(θ): kernel ansatz (solo data qubits, tipo configurable)
  - H: Hadamard en ancilla
  - U_p(θ): perceptron readout (CRX,RX,CRZ,RZ por data qubit)
  - Medicion: qml.probs(wires=[ancilla]) → [P(0), P(1)]
  - R: reupload, numero de codificaciones de datos (1 = sin re-uploading)

Tipos de kernel ansatz (heredados de SASQuaTChCircuit):
  - ``'strongly_entangling'`` (default): qml.StronglyEntanglingLayers,
    3 rotaciones (RY,RZ,RY) + CNOT por capa, params shape (L, N, 3).
  - ``'basic_entangling'``: qml.BasicEntanglerLayers,
    1 rotacion (RX) + CNOT por capa, params shape (L, N).

.. warning::

    Data re-uploading (reupload > 1) con batch_size > 1 requiere el
    **monkey-patch de MottonenStatePreparation** (``_mottonen_patch.py``).
    PennyLane rechaza broadcasting en ``AmplitudeEmbedding`` cuando los
    qubits no estan en |0⟩ (segunda llamada en adelante) mediante un
    guard clause artificial en ``mottonen.py:411-416``. El codigo
    subyacente YA SOPORTA broadcasting; el patch simplemente elimina
    ese check.

    Los entry points (``run_imdb.py``, ``main.py``) aplican el patch
    automaticamente. Para usar este circuito fuera de ellos:

    .. code-block:: python

        from _mottonen_patch import apply_patch as _apply_mottonen_patch
        _apply_mottonen_patch()
        # AHORA se puede instanciar QuantumFNetCircuit con reupload > 1
"""

from __future__ import annotations

from sasquatch_circuit import SASQuaTChCircuit


class QuantumFNetCircuit(SASQuaTChCircuit):
    """Circuito Quantum FNet (SASQuaTCh sin IQFT).

    Wrapper sobre ``SASQuaTChCircuit`` que fija ``use_iqft=False``.

    Args:
        n_data_qubits: Numero de qubits de datos (N).
        l_kernel: Numero de capas del kernel ansatz.
        kernel_type: Tipo de kernel ansatz.
            ``'strongly_entangling'`` (default): RY,RZ,RY + CNOT por capa.
            ``'basic_entangling'``: RX + CNOT por capa (menos parametros).
        diff_method: Metodo de diferenciacion ('backprop' o 'parameter-shift').
        reupload: Data re-uploading factor (1 = sin re-uploading, >1 = R
            codificaciones de datos intercaladas con capas de kernel).
    """

    def __init__(
        self,
        n_data_qubits: int,
        l_kernel: int = 3,
        kernel_type: str = "strongly_entangling",
        diff_method: str = "backprop",
        device_backend: str = "auto",
        reupload: int = 1,
    ) -> None:
        super().__init__(
            n_data_qubits=n_data_qubits,
            l_kernel=l_kernel,
            kernel_type=kernel_type,
            diff_method=diff_method,
            device_backend=device_backend,
            reupload=reupload,
            use_iqft=False,
        )
