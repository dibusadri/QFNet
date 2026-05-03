"""
Script lanzador para entrenar SASQuaTCh con IMDb.

Ejecución (dentro de SASQuaTCh/):
    .venv\Scripts\python.exe run_imdb.py [--epochs 50] [--lr 0.001] [--batch-size 32]

O desde la raíz:
    SASQuaTCh\.venv\Scripts\python.exe SASQuaTCh/run_imdb.py [--epochs 50]

NOTA: Este script evita el segfault (STATUS_ACCESS_VIOLATION) que ocurre
al ejecutar main.py directamente. El problema es un bug de inicialización
de las extensiones C++ de PennyLane con circuitos de 10+ qubits.
La solución es importar pennylane al principio del script.
"""
import sys
import os

# Asegurar que estamos en el directorio de SASQuaTCh
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Importar pennylane AL PRINCIPIO para forzar la inicialización temprana
# de sus extensiones C++. Esto evita el segfault STATUS_ACCESS_VIOLATION
# que ocurre con circuitos de 10+ qubits cuando pennylane se importa
# más tarde dentro del flujo de ejecución.
import pennylane  # noqa: F401

import argparse
import numpy as np

from config import Config
from data_utils import load_imdb, load_word2vec, prepare_dataset
from train_model import run_training


def main():
    parser = argparse.ArgumentParser(description="SASQuaTCh — IMDb Training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--diff-method", choices=["backprop", "parameter-shift", "best"],
                        default="backprop")
    parser.add_argument("--subsample", type=int, default=None,
                        help="Usar solo N muestras de train (para pruebas rápidas)")
    parser.add_argument("--patience", type=int, default=None,
                        help="Early stopping patience (default: 5 de config.py)")
    parser.add_argument("--l-kernel", type=int, default=None,
                        help="Número de capas del kernel ansatz (default: 3)")
    parser.add_argument("--kernel-type",
                        choices=["strongly_entangling", "basic_entangling"],
                        default="strongly_entangling",
                        help="Tipo de kernel ansatz")
    parser.add_argument("--init-scale", type=float, default=0.1,
                        help="Escala near-identity init (0.01-0.1 mitiga barren plateau)")
    parser.add_argument("--grad-clip", type=float, default=None,
                        help="Gradient clipping max norm (None = sin clipping)")
    args = parser.parse_args()

    cfg = Config(
        dataset="imdb",
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        diff_method=args.diff_method,
        subsample=args.subsample,
        kernel_type=args.kernel_type,
        init_scale=args.init_scale,
        grad_clip=args.grad_clip,
    )
    if args.patience is not None:
        cfg.patience = args.patience
    if args.l_kernel is not None:
        cfg.l_kernel = args.l_kernel
    cfg.max_tokens = 100
    cfg.n_qubits_data = 9  # 2^9 = 512 >= 400 features

    np.random.seed(cfg.seed)

    print("=" * 60)
    print("SASQuaTCh — Entrenamiento con IMDb")
    print("=" * 60)
    print(f"  Épocas:          {cfg.epochs}")
    print(f"  Learning rate:    {cfg.lr}")
    print(f"  Batch size:       {cfg.batch_size}")
    print(f"  Diff method:      {cfg.diff_method}")
    print(f"  Capas kernel:     {cfg.l_kernel}")
    print(f"  Kernel type:      {cfg.kernel_type}")
    print(f"  Init scale:       {cfg.init_scale}")
    print(f"  Grad clip:        {cfg.grad_clip}")
    print(f"  Patience:         {cfg.patience}")
    print(f"  Qubits datos:     {cfg.n_qubits_data}")
    print(f"  Qubits totales:   {cfg.n_total_qubits}")
    print(f"  Parámetros:       {cfg.total_params}")
    if cfg.subsample:
        print(f"  Subsample:       {cfg.subsample}")
    print("=" * 60)

    # Preparar datos
    print("\nPreparando datos...")
    data_dir = os.path.join(cfg.dataset_dir, "imdb")
    train_items, dev_items, test_items = load_imdb(
        data_dir,
        subsample=cfg.subsample,
        dev_split=cfg.dev_split,
        seed=cfg.seed,
    )
    print(f"  Train: {len(train_items)}, Dev: {len(dev_items)}, Test: {len(test_items)}")

    w2v_path = os.path.join(cfg.word2vec_dir, "imdb_word2vec.model")
    w2v_model = load_word2vec(w2v_path)
    print(f"  Word2Vec vocab: {len(w2v_model.wv)}")

    cache_dir = os.path.join(cfg.circuits_dir, "imdb")
    os.makedirs(cache_dir, exist_ok=True)

    # Incluir subsample en el nombre del caché para que cada
    # configuración tenga su propia caché (evita confusiones
    # al cambiar --subsample entre ejecuciones).
    subsample_suffix = f"_sub{cfg.subsample}" if cfg.subsample else ""
    cache_train = os.path.join(cache_dir, f"train{subsample_suffix}.pkl")
    cache_dev   = os.path.join(cache_dir, f"dev{subsample_suffix}.pkl")
    cache_test  = os.path.join(cache_dir, f"test{subsample_suffix}.pkl")

    train_f, train_l = prepare_dataset(
        "train", w2v_model, cfg.max_tokens, cfg.max_features,
        train_items, cache_path=cache_train,
    )
    dev_f, dev_l = prepare_dataset(
        "dev", w2v_model, cfg.max_tokens, cfg.max_features,
        dev_items, cache_path=cache_dev,
    )
    test_f, test_l = prepare_dataset(
        "test", w2v_model, cfg.max_tokens, cfg.max_features,
        test_items, cache_path=cache_test,
    )
    print(f"  Features: train={train_f.shape}, dev={dev_f.shape}, test={test_f.shape}")

    # Entrenar
    results = run_training(
        cfg,
        train_f, train_l,
        dev_f, dev_l,
        test_f, test_l,
    )

    def _fmt(secs: float) -> str:
        m, s = divmod(int(secs), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        elif m > 0:
            return f"{m}m {s}s"
        else:
            return f"{s}s"

    print(f"\n Entrenamiento completado.")
    print(f"   Test accuracy:  {results['test_acc']:.2%}")
    print(f"   Tiempo total:   {_fmt(results['t_total'])}")
    print(f"   Tiempo entren.: {_fmt(results['t_train'])}")
    print(f"   Resultados en:  {results['results_dir']}")


if __name__ == "__main__":
    main()
