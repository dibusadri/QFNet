"""
Punto de entrada principal para el entrenamiento del modelo SASQuaTCh.

Modo interactivo (por defecto):
  - Pregunta al usuario los parametros clave
  - Prepara los datos (Word2Vec + amplitude encoding)
  - Ejecuta el entrenamiento

Modo CLI:
  - Usa argparse para todos los parametros
  - Util para ejecuciones automatizadas / scripts
"""

from __future__ import annotations

import os
import sys

# Monkey-patch de MottonenStatePreparation para permitir broadcasting
# con data re-uploading (reupload > 1) y batch_size > 1.
# El codigo subyacente YA SOPORTA broadcasting; la unica barrera es un
# guard clause artificial en la linea 411 de mottonen.py.
# Ver _mottonen_patch.py para mas detalles.
import pennylane as qml  # noqa: F401 - debe importarse antes del patch
from _mottonen_patch import apply_patch as _apply_mottonen_patch
_apply_mottonen_patch()

import numpy as np

from config import (
    Config,
    _compute_n_qubits,
    _round_to_power_of_two,
    MAX_TOKENS_IMDB,
    MAX_TOKENS_MC,
)
from data_utils import (
    load_mc,
    load_imdb,
    load_imdb_fixed,
    tokenize,
    train_word2vec,
    load_word2vec,
    prepare_dataset,
    compute_token_statistics,
)
from train_model import run_training
from utils import circuit_metrics, save_circuit_metrics


# ──────────────────────────────────────────────
#  Configuracion interactiva
# ──────────────────────────────────────────────


def _resolve_max_tokens_interactive(cfg: Config) -> None:
    """Pregunta al usuario el modo de max_tokens y lo resuelve.

    Modifica ``cfg.max_tokens``, ``cfg._max_tokens_mode`` y
    ``cfg.n_qubits_data`` in-place.
    """
    print("\nModos de max_tokens:")
    print("  [valor]  Numero exacto de tokens (se redondea a potencia de 2)")
    print("  [max]    Usar el review mas largo del dataset")
    print("  [mean]   Usar el promedio de tokens")
    default_str = str(MAX_TOKENS_IMDB if cfg.dataset == "imdb" else MAX_TOKENS_MC)
    mt_input = input(f"max_tokens (default: {default_str}): ").strip().lower()

    if mt_input == "max" or mt_input == "mean":
        cfg._max_tokens_mode = mt_input
        cfg.max_tokens = 0  # placeholder, se computa tras cargar datos
    elif mt_input.isdigit():
        cfg.max_tokens = _round_to_power_of_two(int(mt_input))
        cfg._max_tokens_mode = "explicit"
    else:
        cfg.max_tokens = int(default_str)
        cfg._max_tokens_mode = "default"

    if cfg.max_tokens > 0:
        cfg.n_qubits_data = _compute_n_qubits(cfg.max_tokens, cfg.v_word2vec)


def _ask_config() -> Config:
    """Solicita al usuario los parametros de configuracion.

    Returns:
        Config con los valores seleccionados.
    """
    cfg = Config()

    print("=" * 60)
    print("Configuracion interactiva de SASQuaTCh")
    print("=" * 60)

    # Dataset
    ds = input("Dataset [mc/imdb] (default: mc): ").strip().lower()
    if ds in ("imdb", "i"):
        cfg.dataset = "imdb"
    else:
        cfg.dataset = "mc"

    # Max tokens
    _resolve_max_tokens_interactive(cfg)

    # Qubits (solo si ya tenemos max_tokens resuelto)
    if cfg.max_tokens > 0:
        default_n = _compute_n_qubits(cfg.max_tokens, cfg.v_word2vec)
        n_q_str = input(
            f"Numero de qubits de datos (default: {default_n}): "
        ).strip()
        if n_q_str:
            cfg.n_qubits_data = int(n_q_str)
        else:
            cfg.n_qubits_data = default_n

    # Kernel layers
    l_str = input(f"Capas del kernel ansatz (default: {cfg.l_kernel}): ").strip()
    if l_str:
        cfg.l_kernel = int(l_str)

    # Learning rate
    lr_str = input(f"Learning rate (default: {cfg.lr}): ").strip()
    if lr_str:
        cfg.lr = float(lr_str)

    # Batch size
    bs_str = input(f"Batch size (default: {cfg.batch_size}): ").strip()
    if bs_str:
        cfg.batch_size = int(bs_str)

    # Epochs
    ep_str = input(f"Epocas maximas (default: {cfg.epochs}): ").strip()
    if ep_str:
        cfg.epochs = int(ep_str)

    # Patience
    pat_str = input(f"Patience early stopping (default: {cfg.patience}): ").strip()
    if pat_str:
        cfg.patience = int(pat_str)

    # Diff method
    diff = input("Metodo de diferenciacion [backprop/parameter-shift/best] (default: best): ").strip()
    if diff in ("parameter-shift", "ps"):
        cfg.diff_method = "parameter-shift"
    elif diff in ("best", "b"):
        cfg.diff_method = "best"

    # Subsample (IMDb)
    if cfg.dataset == "imdb":
        sub_str = input("Subsample (numero de muestras train, default: todas): ").strip()
        if sub_str:
            cfg.subsample = int(sub_str)

    print("\n" + "=" * 60)
    print(f"Dataset:          {cfg.dataset}")
    print(f"Max tokens:       {cfg.max_tokens}")
    print(f"Qubits datos:     {cfg.n_qubits_data}")
    print(f"Qubits totales:   {cfg.n_total_qubits}")
    print(f"Max features:     {cfg.max_features}")
    print(f"Kernel layers:    {cfg.l_kernel}")
    print(f"Params kernel:    {cfg.params_kernel}")
    print(f"Params perceptron:{cfg.params_perceptron}")
    print(f"Params totales:   {cfg.total_params}")
    print(f"Learning rate:    {cfg.lr}")
    print(f"Batch size:       {cfg.batch_size}")
    print(f"Max epochs:       {cfg.epochs}")
    print(f"Patience:         {cfg.patience}")
    print(f"Diff method:      {cfg.diff_method}")
    if cfg.subsample:
        print(f"Subsample:        {cfg.subsample}")
    print("=" * 60)

    return cfg


# ──────────────────────────────────────────────
#  Preparacion de datos
# ──────────────────────────────────────────────


def _resolve_max_tokens_from_data(cfg: Config, train_items: list) -> None:
    """Resuelve modos automaticos de max_tokens que requieren los datos cargados.

    Modifica ``cfg.max_tokens``, ``cfg.n_qubits_data`` y ``cfg._max_tokens_mode``
    in-place si ``cfg._max_tokens_mode`` es 'max' o 'mean'.
    """
    if cfg._max_tokens_mode not in ("max", "mean"):
        return

    pow2, stats = compute_token_statistics(train_items, mode=cfg._max_tokens_mode)
    print(f"\n  Estadisticas de tokens (train):")
    print(f"    max={stats['max']}, min={stats['min']}, "
          f"mean={stats['mean']:.1f}, median={stats['median']:.0f}")
    print(f"  Modo '{cfg._max_tokens_mode}': raw={stats['max_tokens_raw']} "
          f"-> pow2={pow2}")
    if pow2 > 512:
        respuesta = input(
            f"  [WARNING] max_tokens={pow2} es >512. Esto requiere "
            f"{_compute_n_qubits(pow2, cfg.v_word2vec)} qubits de datos. "
            f"Continuar? [s/N]: "
        ).strip().lower()
        if respuesta != "s":
            print("Abortado por el usuario.")
            sys.exit(0)
    cfg.max_tokens = pow2
    cfg._max_tokens_mode = "auto_resolved"
    cfg.n_qubits_data = _compute_n_qubits(cfg.max_tokens, cfg.v_word2vec)


def _prepare_data(cfg: Config):
    """Prepara los datos: carga, Word2Vec, amplitude encoding.

    Returns:
        ``(train_f, train_l, dev_f, dev_l, test_f, test_l, t_w2v, t_prep)``.
    """
    import time

    print("\n" + "=" * 60)
    print("Preparando datos...")
    print("=" * 60)

    # ── Cargar items ──
    if cfg.dataset == "mc":
        data_dir = os.path.join(cfg.dataset_dir, "mc")
        train_items, dev_items, test_items = load_mc(data_dir)
    elif cfg.dataset == "imdb_fixed":
        train_items, dev_items, test_items = load_imdb_fixed(cfg.dataset_dir)
    else:
        data_dir = os.path.join(cfg.dataset_dir, "imdb")
        print("Cargando dataset IMDb...")
        train_items, dev_items, test_items = load_imdb(
            data_dir,
            subsample=cfg.subsample,
            dev_split=cfg.dev_split,
            seed=cfg.seed,
        )

    print(f"Train items: {len(train_items)}")
    print(f"Dev items:   {len(dev_items)}")
    print(f"Test items:  {len(test_items)}")

    # Resolver max_tokens si depende de los datos (modo 'max' o 'mean')
    _resolve_max_tokens_from_data(cfg, train_items)

    # ── Tokenizar para Word2Vec ──
    print("Tokenizando textos...")
    all_sentences = [
        tokenize(text) for _, text in (train_items + dev_items + test_items)
    ]
    print(f"Total sentences tokenizadas: {len(all_sentences)}")

    # ── Word2Vec ──
    t_w2v_start = time.perf_counter()
    w2v_path = os.path.join(cfg.word2vec_dir, f"{cfg.dataset}_word2vec.model")
    if os.path.exists(w2v_path):
        print(f"Cargando Word2Vec desde: {w2v_path}")
        w2v_model = load_word2vec(w2v_path)
    else:
        print("Entrenando Word2Vec CBOW (puede tardar varios minutos)...")
        w2v_model = train_word2vec(
            all_sentences,
            vector_size=cfg.v_word2vec,
            path=w2v_path,
        )
    t_w2v = time.perf_counter() - t_w2v_start

    vocab_size = len(w2v_model.wv)
    print(f"Vocabulario Word2Vec: {vocab_size} palabras")
    print(f"Tiempo Word2Vec: {t_w2v:.1f}s")

    # ── Preprocesar a amplitude features ──
    cache_dir = os.path.join(cfg.circuits_dir, cfg.dataset)
    os.makedirs(cache_dir, exist_ok=True)

    # Cache con version de max_tokens para invalidacion automatica
    mt_suffix = f"_mt{cfg.max_tokens}"
    subsample_suffix = f"_sub{cfg.subsample}" if cfg.subsample else ""

    print("Generando features (amplitude encoding)...")
    t_prep_start = time.perf_counter()
    train_f, train_l = prepare_dataset(
        "train", w2v_model, cfg.max_tokens, cfg.max_features,
        train_items,
        cache_path=os.path.join(cache_dir, f"train{mt_suffix}{subsample_suffix}.pkl"),
    )
    dev_f, dev_l = prepare_dataset(
        "dev", w2v_model, cfg.max_tokens, cfg.max_features,
        dev_items,
        cache_path=os.path.join(cache_dir, f"dev{mt_suffix}{subsample_suffix}.pkl"),
    )
    test_f, test_l = prepare_dataset(
        "test", w2v_model, cfg.max_tokens, cfg.max_features,
        test_items,
        cache_path=os.path.join(cache_dir, f"test{mt_suffix}{subsample_suffix}.pkl"),
    )
    t_prep = time.perf_counter() - t_prep_start

    print(f"\nFeatures shape — train: {train_f.shape}, dev: {dev_f.shape}, test: {test_f.shape}")
    print(f"Tiempo preparacion features: {t_prep:.1f}s")

    return train_f, train_l, dev_f, dev_l, test_f, test_l, t_w2v, t_prep


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────


def main() -> None:
    """Punto de entrada principal."""
    try:
        # Detectar flag --interactive / -i antes de parsear
        if "-i" in sys.argv or "--interactive" in sys.argv:
            # Quitamos el flag para que argparse no se queje
            argv_clean = [a for a in sys.argv[1:] if a not in ("-i", "--interactive")]
            cfg = Config.from_args(argv_clean or None)
            # Si no habia otros argumentos, preguntamos interactivamente
            if not argv_clean:
                cfg = _ask_config()
        elif len(sys.argv) > 1:
            cfg = Config.from_args()
        else:
            cfg = _ask_config()

        # Fijar semilla
        np.random.seed(cfg.seed)

        # Preparar datos
        train_f, train_l, dev_f, dev_l, test_f, test_l, t_w2v, t_prep = _prepare_data(cfg)

        # Entrenar (run_training construye el circuito internamente)
        results = run_training(
            cfg,
            train_f, train_l,
            dev_f, dev_l,
            test_f, test_l,
            t_w2v=t_w2v,
            t_prep=t_prep,
        )

        print(f"\n Entrenamiento completado.")
        print(f"   Test accuracy: {results['test_acc']:.2%}")
        print(f"   Resultados en: {results['results_dir']}")

    except Exception as e:
        print(f"\nError: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
