"""
Pipeline de entrenamiento para el modelo SASQuaTCh.

Incluye:
  - Warmup (forward+backward con 1 muestra para estimar tiempos)
  - Training loop con early stopping
  - Evaluación en dev y test
  - Guardado de resultados (modelo, log, curvas, summary)
"""

from __future__ import annotations

import gc
import os
import time
from datetime import datetime
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from sasquatch_circuit import SASQuaTChCircuit
from utils import (
    accuracy,
    binary_cross_entropy,
    build_run_tag,
    circuit_metrics,
    plot_curves,
    save_circuit_metrics,
    save_raw_predictions,
    save_summary,
    save_training_log,
)


# ──────────────────────────────────────────────
#  Warmup
# ──────────────────────────────────────────────


def warmup_estimate(
    model: torch.nn.Module,
    sample_features: torch.Tensor,
    sample_labels: torch.Tensor,
    batch_size: int = 1,
) -> float:
    """Realiza un forward+backward con 1 muestra para estimar tiempos.

    También verifica que los gradientes fluyen correctamente.

    Args:
        model: Modelo PyTorch.
        sample_features: Tensor de features de una muestra.
        sample_labels: Tensor de labels de una muestra.
        batch_size: Tamaño de batch (por defecto 1).

    Returns:
        Tiempo de la iteración en segundos.
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Asegurar batch dimension
    if sample_features.dim() == 1:
        sample_features = sample_features.unsqueeze(0)
    if sample_labels.dim() == 0:
        sample_labels = sample_labels.unsqueeze(0)

    torch.manual_seed(42)
    t0 = time.perf_counter()

    y_hat = model(sample_features)[..., 1]
    loss = binary_cross_entropy(y_hat, sample_labels.float())
    loss.backward()
    optimizer.step()

    torch_time = time.perf_counter() - t0

    # ── Verificar gradientes ──
    grad_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            gn = param.grad.norm().item()
            grad_norms.append((name, gn))
        else:
            grad_norms.append((name, None))

    has_grad = any(gn is not None and gn > 0 for _, gn in grad_norms)
    if not has_grad:
        print("    ¡ATENCIÓN! Ningún gradiente fluye a los parámetros del circuito.")
        print("     Posibles causas:")
        print("       - diff_method inadecuado para la arquitectura")
        print("       - AmplitudeEmbedding con normalize=True rompe el gradiente")
        print("       - Las features de entrada no requieren gradiente (no es necesario)")
    else:
        print("  Gradientes fluyendo correctamente:")
        for name, gn in grad_norms:
            if gn is not None:
                print(f"     {name}: grad_norm = {gn:.6f}")

    return torch_time


# ──────────────────────────────────────────────
#  Evaluación
# ──────────────────────────────────────────────


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
) -> tuple[float, float]:
    """Evalúa pérdida y accuracy en un conjunto de datos.

    Args:
        model: Modelo PyTorch.
        loader: DataLoader con los datos.

    Returns:
        ``(loss, accuracy)``.
    """
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for features, labels in loader:
        y_hat = model(features)[..., 1]
        loss = binary_cross_entropy(y_hat, labels.float())
        acc = accuracy(y_hat, labels)

        total_loss += loss.item()
        total_acc += acc
        n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


# ──────────────────────────────────────────────
#  Entrenamiento con Early Stopping
# ──────────────────────────────────────────────


def train_with_early_stopping(
    model: torch.nn.Module,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    config: Config,
    results_dir: str,
) -> dict:
    """Entrena el modelo con early stopping y scheduler configurable.

    Soporta dos tipos de scheduler:
      - ``'plateau'``: ReduceLROnPlateau (reduce LR cuando dev_loss se estanca).
      - ``'cosine'``: CosineAnnealingWarmRestarts (reinicia LR periódicamente
        para escapar de mesetas / barren plateaus). Recomendado para VQAs.

    Args:
        model: Modelo PyTorch.
        train_loader: DataLoader de entrenamiento.
        dev_loader: DataLoader de validación.
        config: Configuración del entrenamiento.
        results_dir: Directorio donde guardar resultados.

    Returns:
        Historial de entrenamiento como diccionario.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    # ── Scheduler ──
    if config.scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.T_0,
            T_mult=config.T_mult,
            eta_min=config.lr * config.scheduler_factor,
        )
        print(f"  Scheduler: CosineAnnealingWarmRestarts "
              f"(T_0={config.T_0}, T_mult={config.T_mult}, "
              f"eta_min={config.lr * config.scheduler_factor:.2e})")
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )
        print(f"  Scheduler: ReduceLROnPlateau "
              f"(factor={config.scheduler_factor}, patience={config.scheduler_patience})")

    grad_clip = config.grad_clip

    history = {
        "train_loss": [],
        "train_acc": [],
        "dev_loss": [],
        "dev_acc": [],
        "lr": [],
    }

    best_dev_loss = float("inf")
    patience_counter = 0
    best_model_path = os.path.join(results_dir, "model.pth")

    t_start = time.perf_counter()

    def _fmt_eta(secs: float) -> str:
        """Formatea segundos a hh:mm:ss."""
        m, s = divmod(int(secs), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m:02d}m {s:02d}s"
        elif m > 0:
            return f"{m}m {s:02d}s"
        else:
            return f"{s}s"

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()

        # ── Training ──
        model.train()
        epoch_train_loss = 0.0
        epoch_train_acc = 0.0
        n_train_batches = 0

        for features, labels in train_loader:
            optimizer.zero_grad()

            y_hat = model(features)[..., 1]
            loss = binary_cross_entropy(y_hat, labels.float())
            acc = accuracy(y_hat, labels)

            loss.backward()

            # Gradient clipping (opcional, mitiga barren plateau)
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=grad_clip
                )

            optimizer.step()

            epoch_train_loss += loss.item()
            epoch_train_acc += acc
            n_train_batches += 1

        avg_train_loss = epoch_train_loss / n_train_batches
        avg_train_acc = epoch_train_acc / n_train_batches

        # ── Dev ──
        dev_loss, dev_acc = evaluate_epoch(model, dev_loader)

        # ── Scheduler ──
        if config.scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(dev_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # ── Tiempo de epoch ──
        epoch_time = time.perf_counter() - epoch_start
        total_elapsed = time.perf_counter() - t_start
        epochs_done = epoch
        epochs_left = config.epochs - epoch
        avg_epoch_time = total_elapsed / epochs_done
        eta = avg_epoch_time * epochs_left

        # ── Log ──
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(avg_train_acc)
        history["dev_loss"].append(dev_loss)
        history["dev_acc"].append(dev_acc)
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch:3d}/{config.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} Acc: {avg_train_acc:.4f} | "
            f"Dev Loss: {dev_loss:.4f} Acc: {dev_acc:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"{_fmt_eta(epoch_time)} ETA: {_fmt_eta(eta)}"
        )

        # ── Early Stopping ──
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Mejor modelo guardado (dev_loss={dev_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"Early stopping en época {epoch}")
                break

        # ── Garbage collection ──
        if epoch % 10 == 0:
            gc.collect()

    t_train = time.perf_counter() - t_start

    # Cargar mejor modelo
    model.load_state_dict(torch.load(best_model_path))
    print(f"Mejor modelo cargado desde: {best_model_path}")

    return history, t_train


# ──────────────────────────────────────────────
#  Pipeline completo
# ──────────────────────────────────────────────


def _init_near_identity(
    model: torch.nn.Module,
    kernel_scale: float = 0.1,
    perceptron_scale: float = 0.1,
) -> None:
    """Inicializa los parámetros del circuito cerca de la identidad.

    Asigna valores aleatorios pequeños (~Uniform(-scale, scale)) a los
    parámetros del kernel y del perceptron. Esto mitiga el barren plateau
    porque el circuito empieza cerca de la identidad, permitiendo que
    los gradientes fluyan al inicio del entrenamiento.

    Args:
        model: Modelo TorchLayer que contiene los parámetros.
        kernel_scale: Escala para parámetros del kernel.
        perceptron_scale: Escala para parámetros del perceptron.
    """
    for name, param in model.named_parameters():
        if "kernel" in name:
            param.data.uniform_(-kernel_scale, kernel_scale)
        elif "perceptron" in name:
            param.data.uniform_(-perceptron_scale, perceptron_scale)


def run_training(
    config: Config,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    dev_features: np.ndarray,
    dev_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    t_w2v: float = 0.0,
    t_prep: float = 0.0,
) -> dict:
    """Ejecuta el pipeline completo de entrenamiento.

    Args:
        config: Configuración.
        train_features: Features de entrenamiento (N_train, max_features).
        train_labels: Labels de entrenamiento (N_train,).
        dev_features: Features de validación (N_dev, max_features).
        dev_labels: Labels de validación (N_dev,).
        test_features: Features de test (N_test, max_features).
        test_labels: Labels de test (N_test,).
        t_w2v: Tiempo de entrenar/cargar Word2Vec en segundos.
        t_prep: Tiempo de preparacion de datos (amplitude encoding) en segundos.

    Returns:
        Diccionario con resultados del entrenamiento.
    """
    # ── Crear directorio de resultados ──
    tag = build_run_tag(config.dataset)
    results_dir = os.path.join(config.results_dir, tag)
    os.makedirs(results_dir, exist_ok=True)
    config.run_tag = tag
    config.results_path = results_dir

    # Guardar configuración
    config.save(os.path.join(results_dir, "config.json"))

    start_dt = datetime.now().isoformat()
    t_total_start = time.perf_counter()

    # ── Construir circuito y modelo ──
    print("=" * 60)
    reupload_tag = ""
    if config.circuit_type == "quantum_fnet":
        from quantum_fnet import QuantumFNetCircuit
        CircuitClass = QuantumFNetCircuit
        circuit_label = "Quantum FNet"
    else:
        CircuitClass = SASQuaTChCircuit
        circuit_label = "SASQuaTCh"
    if config.reupload > 1:
        reupload_tag = f" + Data Re-uploading (R={config.reupload})"
    print(f"Construyendo circuito {circuit_label}{reupload_tag}...")
    circuit = CircuitClass(
        n_data_qubits=config.n_qubits_data,
        l_kernel=config.l_kernel,
        kernel_type=config.kernel_type,
        diff_method=config.diff_method,
        device_backend=config.device_backend,
        reupload=config.reupload,
    )
    print(f"  {circuit}")
    print(f"  Total params: {circuit.total_params}")
    # ── Verbose params/muestra ──
    n_train_samples = len(train_features)
    params_per_sample = circuit.total_params / n_train_samples if n_train_samples > 0 else 0.0
    print(f"  Train samples: {n_train_samples}")
    print(f"  Params/muestra: {params_per_sample:.4f}")
    if params_per_sample < 0.01:
        print(f"    Bajo (< 0.01) — riesgo de underparameterization")
    elif params_per_sample < 0.1:
        print(f"    Medio (< 0.1)")
    else:
        print(f"    Adecuado (>= 0.1)")

    # Calcular y guardar métricas del circuito
    metrics = circuit_metrics(circuit._qnode)
    save_circuit_metrics(
        metrics,
        dataset=config.dataset,
        n_train=len(train_features),
        n_dev=len(dev_features),
        n_test=len(test_features),
        max_features=config.max_features,
        results_dir=results_dir,
    )

    model = circuit.to_torch_layer()
    print(f"  Model: {model}")

    # ── Near-identity initialization ──
    if config.init_scale > 0:
        print(f"  Init near-identity con scale={config.init_scale}")
        _init_near_identity(model, kernel_scale=config.init_scale,
                            perceptron_scale=config.init_scale)
    else:
        print("  Usando inicialización por defecto (init_scale=0)")

    # ── Warmup ──
    print("\nWarmup (forward+backward con 1 muestra)...")
    sample_features = torch.tensor(train_features[0], dtype=torch.float32)
    sample_labels = torch.tensor(train_labels[0], dtype=torch.long)
    warmup_time = warmup_estimate(model, sample_features, sample_labels)
    print(f"  Warmup time: {warmup_time:.4f}s")

    # ── DataLoaders ──
    train_dataset = TensorDataset(
        torch.tensor(train_features, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.long),
    )
    dev_dataset = TensorDataset(
        torch.tensor(dev_features, dtype=torch.float32),
        torch.tensor(dev_labels, dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(test_features, dtype=torch.float32),
        torch.tensor(test_labels, dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # ── Entrenamiento ──
    print("\n" + "=" * 60)
    print("Iniciando entrenamiento...")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Dev samples:   {len(dev_dataset)}")
    print(f"  Test samples:  {len(test_dataset)}")
    print(f"  Batch size:    {config.batch_size}")
    print(f"  Max epochs:    {config.epochs}")
    print(f"  Patience:      {config.patience}")
    print(f"  Init scale:    {config.init_scale}")
    print(f"  Grad clip:     {config.grad_clip}")
    print(f"  Kernel type:   {config.kernel_type}")
    print("=" * 60)

    history, t_train = train_with_early_stopping(
        model, train_loader, dev_loader, config, results_dir
    )

    # ── Evaluación en test ──
    print("\n" + "=" * 60)
    print("Evaluando en test...")
    test_loss, test_acc = evaluate_epoch(model, test_loader)
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Acc:  {test_acc:.4f} ({test_acc:.2%})")

    # ── Guardar predicciones crudas ──
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for features, labels in test_loader:
            y_hat = model(features)  # shape: (batch, 2)
            all_probs.append(y_hat.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    save_raw_predictions(all_probs, all_labels, results_dir)

    t_total = time.perf_counter() - t_total_start

    # ── Mostrar tiempos ──
    def _fmt(secs: float) -> str:
        m, s = divmod(int(secs), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        elif m > 0:
            return f"{m}m {s}s"
        else:
            return f"{s}s"

    print(f"\n  Tiempo warmup:     {_fmt(warmup_time)}")
    print(f"  Tiempo entrenamiento: {_fmt(t_train)}")
    print(f"  Tiempo total:      {_fmt(t_total)}")

    # ── Guardar resultados ──
    save_training_log(history, results_dir)
    plot_curves(history, test_acc, results_dir,
                circuit_type=config.circuit_type, reupload=config.reupload)
    save_summary(
        history=history,
        test_acc=test_acc,
        test_loss=test_loss,
        t_total=t_total,
        t_train=t_train,
        warmup_time=warmup_time,
        start_dt=start_dt,
        config=config.to_dict(),
        results_dir=results_dir,
        time_w2v_seconds=t_w2v,
        time_prep_seconds=t_prep,
        n_params=config.total_params,
    )

    print(f"\nResultados guardados en: {results_dir}")
    print("=" * 60)

    return {
        "history": history,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "t_total": t_total,
        "t_train": t_train,
        "results_dir": results_dir,
    }
