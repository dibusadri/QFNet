"""
Utilidades: métricas, plotting, logging y guardado de resultados.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch


# ──────────────────────────────────────────────
#  Métricas
# ──────────────────────────────────────────────


def accuracy(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    """Calcula la accuracy binaria.

    Args:
        y_hat: Predicciones del modelo (probabilidad de clase 1), shape (B,).
        y: Etiquetas verdaderas (0 o 1), shape (B,).

    Returns:
        Accuracy como fracción entre 0 y 1.
    """
    preds = (y_hat > 0.5).float()
    return (preds == y).float().mean().item()


def binary_cross_entropy(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Binary Cross-Entropy Loss.

    Args:
        y_hat: Predicciones (probabilidad de clase 1), shape (B,).
        y: Etiquetas (0 o 1), shape (B,).

    Returns:
        Pérdida BCE media.
    """
    # Evitar log(0)
    eps = 1e-8
    y_hat = torch.clamp(y_hat, eps, 1 - eps)
    return -torch.mean(y * torch.log(y_hat) + (1 - y) * torch.log(1 - y_hat))


# ──────────────────────────────────────────────
#  Métricas de circuito (estilo DisCoCirc)
# ──────────────────────────────────────────────


def _expand_strongly_entangling(op: qml.operation.Operation) -> list[qml.operation.Operation]:
    """Descompone una operación StronglyEntanglingLayers en sus puertas elementales.

    PennyLane expande internamente StronglyEntanglingLayers en una secuencia de
    RX, RY, RZ y CNOT. Esta función usa ``qml.tape.QuantumScript`` para obtener
    esa expansión.

    Args:
        op: Operación StronglyEntanglingLayers.

    Returns:
        Lista de operaciones elementales (RX, RY, RZ, CNOT, etc.).
    """
    with qml.queuing.AnnotatedQueue() as q:
        op.queue()
    tape = qml.tape.QuantumScript.from_queue(q)
    # La expansión se obtiene con tape.expand()
    expanded = tape.expand()
    return expanded.operations


def _draw_circuit_ops(qnode: qml.QNode) -> list[qml.operation.Operation]:
    """Ejecuta el QNode con parámetros dummy para extraer las operaciones.
 
    Args:
        qnode: QNode de PennyLane.
 
    Returns:
        Lista de operaciones del circuito.
    """
    import pennylane as qml
 
    # Crear un tape con parámetros dummy
    circuit = qnode.func.__self__  # type: ignore[union-attr]
    n_data = circuit.n_data
    l_kernel = circuit.l_kernel
    reupload = getattr(circuit, 'reupload', 1)
    ppqpl = getattr(circuit, 'kernel_type', 'strongly_entangling')
    # Obtener params_per_qubit_per_layer del registro del circuito
    registry = getattr(circuit, 'KERNEL_REGISTRY', {})
    n_params_per_layer = registry.get(ppqpl, {}).get('params_per_qubit_per_layer', 3)

    dummy_features = np.zeros(2**n_data, dtype=float)
    dummy_features[0] = 1.0
    # kernel_params SIEMPRE tiene dim reupload desde weight_shapes (4D)
    if n_params_per_layer > 1:
        dummy_kernel = np.zeros((reupload, l_kernel, n_data, n_params_per_layer), dtype=float)
    else:
        dummy_kernel = np.zeros((reupload, l_kernel, n_data), dtype=float)
    dummy_perceptron = np.zeros(4 * n_data, dtype=float)
 
    with qml.queuing.AnnotatedQueue() as q:
        qnode.func(dummy_features, dummy_kernel, dummy_perceptron)
    tape = qml.tape.QuantumScript.from_queue(q)
    return tape.operations


def circuit_metrics(qnode: qml.QNode) -> dict:
    """Calcula métricas del circuito SASQuaTCh.

    Desglosa todas las puertas compuestas (QFT, StronglyEntanglingLayers,
    BasicEntanglerLayers, etc.) en sus puertas elementales para un
    recuento detallado.

    Args:
        qnode: QNode de PennyLane del circuito SASQuaTCh.

    Returns:
        Diccionario con: n_qubits, depth, n_gates, n_2qubit_gates,
        gate_breakdown_detallado, n_params.
    """
    ops = _draw_circuit_ops(qnode)

    # Expandir todas las operaciones compuestas en puertas elementales
    TEMPLATES_TO_EXPAND = {
        "StronglyEntanglingLayers",
        "BasicEntanglerLayers",
        "QFT",
        "Adjoint(QFT)",
    }
    expanded_ops: list[qml.operation.Operation] = []
    for op in ops:
        if op.name in TEMPLATES_TO_EXPAND:
            expanded_ops.extend(_expand_strongly_entangling(op))
        else:
            expanded_ops.append(op)

    gate_names = [op.name for op in expanded_ops]
    n_2q = sum(1 for op in expanded_ops if len(op.wires) >= 2)

    # Calcular profundidad (contando capas paralelizables)
    n_qubits = max(max(op.wires) for op in expanded_ops) + 1 if expanded_ops else 0
    qubit_depth = [0] * n_qubits
    for op in expanded_ops:
        affected = list(op.wires)
        gate_layer = max(qubit_depth[q] for q in affected) + 1
        for q in affected:
            qubit_depth[q] = gate_layer
    depth = max(qubit_depth) if qubit_depth else 0

    # Número de parámetros entrenables
    n_params = 0
    for op in expanded_ops:
        if op.name in ("RX", "RY", "RZ", "CRX", "CRY", "CRZ", "Rot"):
            n_params += len(op.parameters)

    return {
        "n_qubits": n_qubits,
        "depth": depth,
        "n_gates_total": len(expanded_ops),
        "n_2qubit_gates": n_2q,
        "gate_breakdown": dict(Counter(gate_names)),
        "n_trainable_params": n_params,
    }


def save_circuit_metrics(
    metrics: dict,
    dataset: str,
    n_train: int,
    n_dev: int,
    n_test: int,
    max_features: int,
    results_dir: str,
) -> str:
    """Guarda las métricas del circuito en un archivo JSON.

    Args:
        metrics: Métricas del circuito.
        dataset: Nombre del dataset.
        n_train: Muestras de entrenamiento.
        n_dev: Muestras de validación.
        n_test: Muestras de test.
        max_features: Dimensión del vector de features.
        results_dir: Directorio de resultados.

    Returns:
        Ruta al archivo guardado.
    """
    report = {
        "dataset": dataset,
        "circuit_metrics": metrics,
        "dataset_stats": {
            "n_train": n_train,
            "n_dev": n_dev,
            "n_test": n_test,
            "n_total": n_train + n_dev + n_test,
            "max_features": max_features,
        },
    }

    path = os.path.join(results_dir, "circuit_metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("Métricas del circuito SASQuaTCh")
    print("=" * 60)
    print(f"  Qubits totales:       {metrics['n_qubits']}")
    print(f"  Profundidad:          {metrics['depth']}")
    print(f"  Puertas totales:      {metrics['n_gates_total']}")
    print(f"  Puertas 2-qubit:      {metrics['n_2qubit_gates']}")
    print(f"  Parámetros entrenables:{metrics['n_trainable_params']}")
    print(f"  Desglose de puertas:  {metrics['gate_breakdown']}")
    print(f"  Dataset:              {dataset}")
    print(f"  Muestras train/dev/test: {n_train}/{n_dev}/{n_test}")
    print(f"  Dimensión features:   {max_features}")
    print(f"Métricas guardadas en: {path}")
    print("=" * 60)

    return path


# ──────────────────────────────────────────────
#  Logging y resultados
# ──────────────────────────────────────────────


def build_run_tag(dataset: str, config_summary: str = "") -> str:
    """Construye un tag único para la ejecución.

    Args:
        dataset: Nombre del dataset.
        config_summary: Resumen de configuración (opcional).

    Returns:
        Tag con formato ``YYYYMMDD_HHMMSS_dataset[_config]``.
    """
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{now}_{dataset}"
    if config_summary:
        tag += f"_{config_summary}"
    return tag


def save_training_log(history: dict, results_dir: str) -> str:
    """Guarda el historial de entrenamiento como JSON.

    Args:
        history: Diccionario con listas de pérdidas y accuracies.
        results_dir: Directorio de resultados.

    Returns:
        Ruta al archivo guardado.
    """
    path = os.path.join(results_dir, "training_log.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Training log guardado en: {path}")
    return path


def plot_curves(
    history: dict,
    test_acc: float,
    results_dir: str,
    circuit_type: str = "sasquatch",
    reupload: int = 1,
) -> str:
    """Genera y guarda gráficas de pérdida y accuracy en formato 2×2.
 
    Sigue el mismo estilo que DisCoCirc: cuatro subfigures separadas para
    train loss, validation loss, train accuracy y validation accuracy.
 
    Args:
        history: Diccionario con 'train_loss', 'dev_loss', 'train_acc', 'dev_acc'.
        test_acc: Accuracy final en test.
        results_dir: Directorio de resultados.
        circuit_type: Tipo de circuito ('sasquatch' o 'quantum_fnet') para el título.
        reupload: Data re-uploading factor (1 = sin re-uploading).
 
    Returns:
        Ruta a la imagen generada.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
 
    fig, ((ax_tl, ax_tr), (ax_bl, ax_br)) = plt.subplots(
        2, 2, sharex=True, figsize=(10, 6),
    )
    colors = iter(plt.rcParams["axes.prop_cycle"].by_key()["color"])
 
    # Título general con test accuracy
    model_name = "Quantum FNet" if circuit_type == "quantum_fnet" else "SASQuaTCh"
    reupload_str = f" + ReUpload (x{reupload})" if reupload > 1 else ""
    fig.suptitle(
        f"{model_name}{reupload_str} Training — Test Acc: {test_acc:.2%}",
        fontsize=13, fontweight="bold",
    )

    # (0,0) — Train Loss
    ax_tl.plot(epochs, history["train_loss"], color=next(colors))
    ax_tl.set_title("Training")
    ax_tl.set_ylabel("Loss")
    ax_tl.grid(alpha=0.3)

    # (0,1) — Validation Loss
    ax_tr.plot(epochs, history["dev_loss"], color=next(colors))
    ax_tr.set_title("Validation")
    ax_tr.grid(alpha=0.3)

    # (1,0) — Train Accuracy
    ax_bl.plot(epochs, history["train_acc"], color=next(colors))
    ax_bl.set_xlabel("Epoch")
    ax_bl.set_ylabel("Accuracy")
    ax_bl.grid(alpha=0.3)

    # (1,1) — Validation Accuracy + línea test
    c_val = next(colors)
    ax_br.plot(epochs, history["dev_acc"], color=c_val, label="Val Acc")
    ax_br.axhline(y=test_acc, color="g", linestyle="--",
                  label=f"Test Acc = {test_acc:.2%}", alpha=0.8)
    ax_br.set_xlabel("Epoch")
    ax_br.legend(fontsize="small")
    ax_br.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(results_dir, "curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Curves guardadas en: {path}")
    return path


def save_summary(
    history: dict,
    test_acc: float,
    test_loss: float,
    t_total: float,
    t_train: float,
    start_dt: str,
    config: dict,
    results_dir: str,
    warmup_time: float = 0.0,
    time_w2v_seconds: float = 0.0,
    time_prep_seconds: float = 0.0,
    n_params: int = 0,
) -> str:
    """Guarda un resumen de la ejecución.

    Args:
        history: Historial de entrenamiento.
        test_acc: Accuracy en test.
        test_loss: Pérdida en test.
        t_total: Tiempo total en segundos.
        t_train: Tiempo de entrenamiento en segundos.
        start_dt: Fecha/hora de inicio.
        config: Configuración usada.
        results_dir: Directorio de resultados.
        warmup_time: Tiempo de warmup en segundos (opcional).
        time_w2v_seconds: Tiempo de entrenar/cargar Word2Vec en segundos.
        time_prep_seconds: Tiempo de preparacion de datos (amplitude encoding) en segundos.

    Returns:
        Ruta al archivo guardado.
    """
    summary = {
        "start_time": start_dt,
        "total_time_seconds": t_total,
        "training_time_seconds": t_train,
        "warmup_time_seconds": warmup_time,
        "time_w2v_seconds": time_w2v_seconds,
        "time_prep_seconds": time_prep_seconds,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "best_dev_accuracy": max(history["dev_acc"]) if history["dev_acc"] else 0.0,
        "best_dev_loss": min(history["dev_loss"]) if history["dev_loss"] else 0.0,
        "epochs_completed": len(history["train_loss"]),
        "n_params": n_params,
        "config": config,
    }

    path = os.path.join(results_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Summary guardado en: {path}")
    return path


# ──────────────────────────────────────────────
#  Predicciones crudas
# ──────────────────────────────────────────────


def save_raw_predictions(
    probs: np.ndarray,
    labels: np.ndarray,
    results_dir: str,
    filename: str = "raw_predictions.csv",
) -> str:
    """Guarda predicciones crudas como CSV para comparacion entre modelos.

    Args:
        probs: Array (N, 2) con probabilidades [P(0), P(1)].
        labels: Array (N,) con etiquetas verdaderas (0 o 1).
        results_dir: Directorio de resultados.
        filename: Nombre del archivo CSV.

    Returns:
        Ruta al archivo guardado.
    """
    import csv

    path = os.path.join(results_dir, filename)
    pred_labels = (probs[:, 1] > 0.5).astype(int)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prob_class0", "prob_class1", "true_label", "pred_label"])
        for i in range(len(labels)):
            writer.writerow([
                float(probs[i, 0]),
                float(probs[i, 1]),
                int(labels[i]),
                int(pred_labels[i]),
            ])

    print(f"Raw predictions guardadas en: {path}")
    return path
