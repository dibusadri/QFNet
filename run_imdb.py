"""
Script lanzador para entrenar SASQuaTCh con IMDb.

Ejecucion (dentro de SASQuaTCh/):
    .venv\Scripts\python.exe run_imdb.py [--epochs 50] [--lr 0.001] [--batch-size 32]

O desde la raiz:
    SASQuaTCh\.venv\Scripts\python.exe SASQuaTCh/run_imdb.py [--epochs 50]

NOTA: Este script evita el segfault (STATUS_ACCESS_VIOLATION) que ocurre
al ejecutar main.py directamente. El problema es un bug de inicializacion
de las extensiones C++ de PennyLane con circuitos de 10+ qubits.
La solucion es importar pennylane al principio del script.
"""
import sys
import os

# Asegurar que estamos en el directorio de SASQuaTCh
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Importar pennylane AL PRINCIPIO para forzar la inicializacion temprana
# de sus extensiones C++. Esto evita el segfault STATUS_ACCESS_VIOLATION
# que ocurre con circuitos de 10+ qubits cuando pennylane se importa
# mas tarde dentro del flujo de ejecucion.
import pennylane  # noqa: F401

# Monkey-patch de MottonenStatePreparation para permitir broadcasting
# con data re-uploading (reupload > 1) y batch_size > 1.
# El codigo subyacente YA SOPORTA broadcasting; la unica barrera es un
# guard clause artificial en la linea 411 de mottonen.py.
# Ver _mottonen_patch.py para mas detalles.
from _mottonen_patch import apply_patch as _apply_mottonen_patch
_apply_mottonen_patch()

import argparse
import numpy as np

from config import (
    Config, _compute_n_qubits, _round_to_power_of_two,
    MAX_TOKENS_IMDB, INIT_SCALE, EPOCHS, LR, BATCH_SIZE, PATIENCE,
    L_KERNEL, KERNEL_TYPE, V_WORD2VEC, DEVICE_BACKEND,
    CIRCUIT_TYPE, REUPLOAD, SCHEDULER_TYPE, SCHEDULER_FACTOR, T_0, T_MULT,
)
from data_utils import (
    load_imdb, load_word2vec, prepare_dataset, train_word2vec, tokenize,
    compute_token_statistics,
)
from train_model import run_training


def main():
    parser = argparse.ArgumentParser(description="SASQuaTCh — IMDb Training")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Tamaño del batch de entrenamiento (32 para IMDb)")
    parser.add_argument("--diff-method", choices=["backprop", "parameter-shift", "best"],
                        default="backprop")
    parser.add_argument("--subsample", type=int, default=None,
                        help="Usar solo N muestras de train (para pruebas rapidas)")
    parser.add_argument("--patience", type=int, default=PATIENCE,
                        help="Early stopping patience")
    parser.add_argument("--l-kernel", type=int, default=L_KERNEL,
                        help="Numero de capas del kernel ansatz")
    parser.add_argument("--kernel-type",
                        choices=["strongly_entangling", "basic_entangling"],
                        default=KERNEL_TYPE,
                        help="Tipo de kernel ansatz")
    parser.add_argument("--init-scale", type=float, default=INIT_SCALE,
                        help="Escala near-identity init (0.01-0.1 mitiga barren plateau)")
    parser.add_argument("--grad-clip", type=float, default=None,
                        help="Gradient clipping max norm (None = sin clipping)")
    parser.add_argument("--v-word2vec", type=int, default=V_WORD2VEC,
                        help="Dimension de embeddings Word2Vec (4-8-16, mas grande = mas qubits)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Maximo de tokens por review (se redondea a potencia de 2)")
    parser.add_argument("--max-tokens-mode", choices=["max", "mean"], default=None,
                        help="Modo automatico: 'max' = review mas largo, "
                             "'mean' = promedio. Redondea a potencia de 2.")
    parser.add_argument("--device-backend",
                        choices=["auto", "lightning.gpu", "lightning.qubit", "default.qubit"],
                        default=DEVICE_BACKEND,
                        help="Backend de simulacion (auto=mejor disponible, "
                             "lightning.qubit ~10-100x mas rapido)")
    parser.add_argument("--circuit-type",
                        choices=["sasquatch", "quantum_fnet"],
                        default=CIRCUIT_TYPE,
                        help="Tipo de circuito: sasquatch (QFT+IQFT) o quantum_fnet (QFT sin IQFT)")
    parser.add_argument("--scheduler",
                        choices=["plateau", "cosine"],
                        default=SCHEDULER_TYPE,
                        help="Scheduler: plateau (ReduceLROnPlateau) o cosine (CosineAnnealingWarmRestarts)")
    parser.add_argument("--scheduler-factor", type=float, default=SCHEDULER_FACTOR,
                        help="Factor del scheduler (eta_min para cosine, factor de reduccion para plateau)")
    parser.add_argument("--T-0", type=int, default=T_0,
                        help="T_0 para CosineAnnealingWarmRestarts (epocas del primer ciclo)")
    parser.add_argument("--T-mult", type=int, default=T_MULT,
                        help="T_mult para CosineAnnealingWarmRestarts (factor multiplicativo por ciclo)")
    parser.add_argument("--reupload", type=int, default=REUPLOAD,
                        help="Data re-uploading factor (1=sin re-uploading), "
                             "multiplica params del kernel por R")
    args = parser.parse_args()

    cfg = Config(
        dataset="imdb",
        v_word2vec=args.v_word2vec,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        diff_method=args.diff_method,
        subsample=args.subsample,
        kernel_type=args.kernel_type,
        reupload=args.reupload,
        init_scale=args.init_scale,
        grad_clip=args.grad_clip,
        device_backend=args.device_backend,
        circuit_type=args.circuit_type,
        scheduler_type=args.scheduler,
        scheduler_factor=args.scheduler_factor,
        T_0=args.T_0,
        T_mult=args.T_mult,
        patience=args.patience,
        l_kernel=args.l_kernel,
    )

    # Resolver max_tokens: prioridad a valor explicito > modo > default
    if args.max_tokens is not None:
        cfg.max_tokens = _round_to_power_of_two(args.max_tokens)
        cfg._max_tokens_mode = "explicit"
    elif args.max_tokens_mode is not None:
        cfg._max_tokens_mode = args.max_tokens_mode
        cfg.max_tokens = 0  # placeholder, se computa tras cargar datos
    else:
        cfg.max_tokens = MAX_TOKENS_IMDB
        cfg._max_tokens_mode = "default"

    # n_qubits_data se recalcula tras resolver max_tokens
    if cfg.max_tokens > 0:
        cfg.n_qubits_data = _compute_n_qubits(cfg.max_tokens, cfg.v_word2vec)
    else:
        cfg.n_qubits_data = 0  # placeholder

    np.random.seed(cfg.seed)

    print("=" * 60)
    reupload_tag = ""
    if args.reupload > 1:
        reupload_tag = f" + Data Re-uploading (R={args.reupload})"
    if args.circuit_type == "quantum_fnet":
        print(f"Quantum FNet — Entrenamiento con IMDb (sin IQFT){reupload_tag}")
    else:
        print(f"SASQuaTCh — Entrenamiento con IMDb{reupload_tag}")
    print("=" * 60)

    import time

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

    # Resolver modos automaticos de max_tokens (necesitan train_items cargados)
    if cfg._max_tokens_mode in ("max", "mean"):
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
        cfg.n_qubits_data = _compute_n_qubits(cfg.max_tokens, cfg.v_word2vec)

    # Mostrar configuracion final
    print(f"\n  Epocas:          {cfg.epochs}")
    print(f"  Learning rate:    {cfg.lr}")
    print(f"  Batch size:       {cfg.batch_size}")
    print(f"  Circuit type:     {cfg.circuit_type}")
    print(f"  Reupload:         {cfg.reupload}")
    print(f"  Scheduler:         {args.scheduler}")
    print(f"  Diff method:      {cfg.diff_method}")
    print(f"  Word2Vec dim:     {cfg.v_word2vec}")
    print(f"  Max tokens:       {cfg.max_tokens}")
    print(f"  Capas kernel:     {cfg.l_kernel}")
    print(f"  Kernel type:      {cfg.kernel_type}")
    print(f"  Init scale:       {cfg.init_scale}")
    print(f"  Grad clip:        {cfg.grad_clip}")
    print(f"  Patience:         {cfg.patience}")
    print(f"  Qubits datos:     {cfg.n_qubits_data}")
    print(f"  Qubits totales:   {cfg.n_total_qubits}")
    print(f"  Max features:     {cfg.max_features}")
    print(f"  Parametros:       {cfg.total_params}")
    if cfg.subsample:
        print(f"  Subsample:       {cfg.subsample}")
    print("=" * 60)

    # Word2Vec: cargar con la dimension correcta o entrenar uno nuevo
    t_w2v_start = time.perf_counter()
    w2v_path = os.path.join(cfg.word2vec_dir, f"imdb_word2vec_v{cfg.v_word2vec}.model")
    if os.path.exists(w2v_path):
        print(f"Cargando Word2Vec desde: {w2v_path}")
        w2v_model = load_word2vec(w2v_path)
    else:
        print(f"Entrenando Word2Vec CBOW (vector_size={cfg.v_word2vec})...")
        # Tokenizar todos los textos para entrenar word2vec
        all_sentences = [
            tokenize(text) for _, text in (train_items + dev_items + test_items)
        ]
        w2v_model = train_word2vec(
            all_sentences,
            vector_size=cfg.v_word2vec,
            path=w2v_path,
        )
    t_w2v = time.perf_counter() - t_w2v_start
    print(f"  Word2Vec vocab: {len(w2v_model.wv)}")
    print(f"  Tiempo Word2Vec: {t_w2v:.1f}s")

    cache_dir = os.path.join(cfg.circuits_dir, "imdb")
    os.makedirs(cache_dir, exist_ok=True)

    # Cache con version de v_word2vec y max_tokens para invalidacion automatica
    v_suffix = f"_v{cfg.v_word2vec}"
    mt_suffix = f"_mt{cfg.max_tokens}"
    subsample_suffix = f"_sub{cfg.subsample}" if cfg.subsample else ""
    cache_train = os.path.join(cache_dir, f"train{v_suffix}{mt_suffix}{subsample_suffix}.pkl")
    cache_dev   = os.path.join(cache_dir, f"dev{v_suffix}{mt_suffix}{subsample_suffix}.pkl")
    cache_test  = os.path.join(cache_dir, f"test{v_suffix}{mt_suffix}{subsample_suffix}.pkl")

    t_prep_start = time.perf_counter()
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
    t_prep = time.perf_counter() - t_prep_start
    print(f"  Features: train={train_f.shape}, dev={dev_f.shape}, test={test_f.shape}")
    print(f"  Tiempo preparacion features: {t_prep:.1f}s")

    # Entrenar
    results = run_training(
        cfg,
        train_f, train_l,
        dev_f, dev_l,
        test_f, test_l,
        t_w2v=t_w2v,
        t_prep=t_prep,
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
