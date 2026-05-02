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


def _draw_circuit_ops(qnode: qml.QNode) -> list[qml.operation.Operation]:
    """Ejecuta el QNode con parámetros dummy para extraer las operaciones.

    Args:
        qnode: QNode de PennyLane.

    Returns:
        Lista de operaciones del circuito.
    """
    import pennylane as qml

    # Crear un tape con parámetros dummy
    n_data = qnode.func.__self__.n_data  # type: ignore[union-attr]
    l_kernel = qnode.func.__self__.l_kernel  # type: ignore[union-attr]

    dummy_features = np.zeros(2**n_data, dtype=float)
    dummy_features[0] = 1.0
    dummy_kernel = np.zeros((l_kernel, n_data, 3), dtype=float)
    dummy_perceptron = np.zeros(4 * n_data, dtype=float)

    with qml.queuing.AnnotatedQueue() as q:
        qnode.func(dummy_features, dummy_kernel, dummy_perceptron)
    tape = qml.tape.QuantumScript.from_queue(q)
    return tape.operations


def circuit_metrics(qnode: qml.QNode) -> dict:
    """Calcula métricas del circuito SASQuaTCh.

    Args:
        qnode: QNode de PennyLane del circuito SASQuaTCh.

    Returns:
        Diccionario con: n_qubits, depth, n_gates, n_2qubit_gates,
        gate_breakdown, n_params.
    """
    ops = _draw_circuit_ops(qnode)

    gate_names = [op.name for op in ops]
    n_2q = sum(1 for op in ops if len(op.wires) >= 2)

    # Calcular profundidad (contando capas paralelizables)
    n_qubits = max(max(op.wires) for op in ops) + 1 if ops else 0
    qubit_depth = [0] * n_qubits
    for op in ops:
        affected = list(op.wires)
        gate_layer = max(qubit_depth[q] for q in affected) + 1
        for q in affected:
            qubit_depth[q] = gate_layer
    depth = max(qubit_depth) if qubit_depth else 0

    # Número de parámetros entrenables (StronglyEntanglingLayers + CRX/RX/CRZ/RZ)
    n_params = 0
    for op in ops:
        if op.name == "StronglyEntanglingLayers":
            # Parámetros: array de shape (L, N, 3)
            for p in op.parameters:
                if isinstance(p, np.ndarray):
                    n_params += p.size
                elif hasattr(p, "numel"):
                    n_params += p.numel()
        elif op.name in ("CRX", "RX", "CRZ", "RZ"):
            n_params += len(op.parameters)

    return {
        "n_qubits": n_qubits,
        "depth": depth,
        "n_gates_total": len(ops),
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
) -> str:
    """Genera y guarda gráficas de pérdida y accuracy.

    Args:
        history: Diccionario con 'train_loss', 'dev_loss', 'train_acc', 'dev_acc'.
        test_acc: Accuracy final en test.
        results_dir: Directorio de resultados.

    Returns:
        Ruta a la imagen generada.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Título general con test accuracy
    fig.suptitle(
        f"Curvas de entrenamiento — Test Accuracy: {test_acc:.2%}",
        fontsize=13, fontweight="bold", y=1.02,
    )

    # Pérdida
    ax1.plot(epochs, history["train_loss"], label="Train Loss", alpha=0.8)
    ax1.plot(epochs, history["dev_loss"], label="Dev Loss", alpha=0.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], label="Train Acc", alpha=0.8)
    ax2.plot(epochs, history["dev_acc"], label="Dev Acc", alpha=0.8)
    ax2.axhline(y=test_acc, color="g", linestyle="--",
                label=f"Test Acc = {test_acc:.2%}", alpha=0.8)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curves")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, "curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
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

    Returns:
        Ruta al archivo guardado.
    """
    summary = {
        "start_time": start_dt,
        "total_time_seconds": t_total,
        "training_time_seconds": t_train,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "best_dev_accuracy": max(history["dev_acc"]) if history["dev_acc"] else 0.0,
        "best_dev_loss": min(history["dev_loss"]) if history["dev_loss"] else 0.0,
        "epochs_completed": len(history["train_loss"]),
        "config": config,
    }

    path = os.path.join(results_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Summary guardado en: {path}")
    return path
