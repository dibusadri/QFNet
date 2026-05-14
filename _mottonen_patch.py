"""Monkey-patch que elimina la restriccion artificial de broadcasting en MottonenStatePreparation.

El codigo subyacente (compute_theta, _get_alpha_y, _get_alpha_z,
_apply_uniform_rotation_dagger) YA SOPORTA broadcasting con batch.
La unica barrera es un guard clause en compute_decomposition (lineas 411-416
de mottonen.py) que rechaza state_vector con ndim > 1.

Este parche reemplaza compute_decomposition con una version identica
pero sin ese check. Se aplica via apply_patch() ANTES de crear QNodes.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane.templates.state_preparations.mottonen import (
    _get_alpha_y,
    _get_alpha_z,
    _uniform_rotation_dagger_ops,
)


def _patched_compute_decomposition(state_vector, wires):
    """Version sin el guard clause anti-broadcasting.

    Identica a la original (mottonen.py:383-449) excepto que NO rechaza
    state_vector con ndim > 1 (batch). El resto del codigo ya maneja
    broadcasting correctamente.

    Args:
        state_vector: Tensor de amplitudes normalizado.
            Shape (2**N,) sin batch, o (batch, 2**N) con batch.
        wires: Wires donde aplicar la preparacion.

    Returns:
        list[Operator]: Lista de puertas RY, RZ, CNOT, GlobalPhase.
    """
    # ── NOTA: NO rechazamos broadcasting. El codigo subyacente lo soporta. ──
    a = qml.math.abs(state_vector)
    omega = qml.math.angle(state_vector)
    # change ordering of wires, since original code
    # was written for IBM machines
    wires_reverse = wires[::-1]

    op_list = []

    # Apply inverse y rotation cascade to prepare correct absolute values
    for k in range(len(wires_reverse), 0, -1):
        alpha_y_k = _get_alpha_y(a, len(wires_reverse), k)
        control = wires_reverse[k:]
        target = wires_reverse[k - 1]
        op_list.extend(_uniform_rotation_dagger_ops(qml.RY, alpha_y_k, control, target))

    # If necessary, apply inverse z rotation cascade to prepare correct phases
    if (
        qml.math.is_abstract(omega)
        or qml.math.requires_grad(omega)
        or not qml.math.allclose(omega, 0)
    ):
        for k in range(len(wires_reverse), 0, -1):
            alpha_z_k = _get_alpha_z(omega, len(wires_reverse), k)
            control = wires_reverse[k:]
            target = wires_reverse[k - 1]
            if len(alpha_z_k) > 0:
                op_list.extend(
                    _uniform_rotation_dagger_ops(qml.RZ, alpha_z_k, control, target)
                )

        global_phase = qml.math.sum(
            -1 * qml.math.angle(state_vector) / len(state_vector)
        )
        op_list.extend([qml.GlobalPhase(global_phase, wires=wires)])

    return op_list


def apply_patch() -> None:
    """Aplica el monkey-patch a MottonenStatePreparation.compute_decomposition.

    DEBE llamarse ANTES de crear cualquier QNode que use
    AmplitudeEmbedding o StatePrep con data re-uploading y batch > 1.
    """
    qml.MottonenStatePreparation.compute_decomposition = staticmethod(
        _patched_compute_decomposition
    )


def is_patched() -> bool:
    """Verifica si el patch esta activo."""
    return (
        qml.MottonenStatePreparation.compute_decomposition
        is _patched_compute_decomposition
    )
