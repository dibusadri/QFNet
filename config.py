"""
Módulo de configuración para el entrenamiento del modelo SASQuaTCh.

Define constantes, valores por defecto y una dataclass Config
que centraliza todos los hiperparámetros del pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional


# ──────────────────────────────────────────────
#  Constantes globales (valores por defecto)
# ──────────────────────────────────────────────

SEED: int = 42
"""Semilla global para reproducibilidad."""

V_WORD2VEC: int = 8
"""Dimensión de los embeddings de Word2Vec (CBOW)."""

MAX_TOKENS_MC: int = 17
"""Máximo número de tokens para el dataset MC (17 palabras únicas)."""

MAX_TOKENS_IMDB: int = 128
"""Máximo número de tokens para IMDb (potencia de 2: 128 = 2^7)."""

L_KERNEL: int = 7
"""Número de capas del kernel ansatz (StronglyEntanglingLayers)."""

KERNEL_TYPE: str = "strongly_entangling"
"""Tipo de kernel ansatz: 'strongly_entangling' (3 rot + CNOT) o 'basic_entangling' (1 rot + CNOT)."""

INIT_SCALE: float = 0.01
"""Escala para near-identity initialization de parámetros del circuito.
Valores pequeños (~0.01-0.1) mitigan barren plateau al empezar cerca de la identidad.
0.01 recomendado para capas profundas (l_kernel >= 5)."""

GRAD_CLIP: Optional[float] = None
"""Valor máximo de norma de gradiente (gradient clipping). None = sin clipping."""

LR: float = 1e-3
"""Learning rate inicial."""

BATCH_SIZE: int = 4
"""Tamaño de batch para entrenamiento."""

EPOCHS: int = 200
"""Número máximo de épocas de entrenamiento."""

PATIENCE: int = 50
"""Paciencia para early stopping (épocas sin mejora en dev loss)."""

DEV_SPLIT: float = 0.15
"""Fracción del conjunto de entrenamiento para validación."""

TEST_SPLIT: float = 0.15
"""Fracción del conjunto total para test (solo MC; IMDb ya tiene split)."""

OPTIMIZER: str = "adamw"
"""Optimizador: 'adamw' o 'adam'."""

SCHEDULER_TYPE: str = "cosine"
"""Tipo de scheduler: 'plateau' (ReduceLROnPlateau) o 'cosine' (CosineAnnealingWarmRestarts)."""

SCHEDULER_FACTOR: float = 0.01
"""Factor de reducción del scheduler (ReduceLROnPlateau) o eta_min relativo (cosine).
Con CosineAnnealingWarmRestarts, eta_min = lr * scheduler_factor = 1e-5.
Valores bajos (~0.01) permiten fine-tuning fino tras los warm restarts."""

SCHEDULER_PATIENCE: int = 10
"""Paciencia del scheduler (épocas sin mejora para reducir LR, solo plateau)."""

T_0: int = 20
"""T_0 para CosineAnnealingWarmRestarts: épocas del primer ciclo."""

T_MULT: int = 2
"""T_mult para CosineAnnealingWarmRestarts: factor multiplicativo por ciclo."""

DIFF_METHOD: str = "best"
"""Método de diferenciación de PennyLane: 'backprop', 'parameter-shift' o 'best'."""

DEVICE_BACKEND: str = "auto"
"""Backend de dispositivo PennyLane: 'auto' (mejor disponible), 'lightning.gpu',
'lightning.qubit' (C++ CPU, ~10-100x) o 'default.qubit' (Python puro)."""

CIRCUIT_TYPE: str = "quantum_fnet"
"""Tipo de circuito: 'sasquatch' (QFT + IQFT, paper original) o
'quantum_fnet' (QFT sin IQFT, siguiendo intuicion de FNet clasico)."""

REUPLOAD: int = 1
"""Data re-uploading factor (1 = sin re-uploading, >1 = R codificaciones de datos
intercaladas con capas de kernel). Multiplica los parametros del kernel por R
y añade R veces el AmplitudeEmbedding+QFT. Basado en Perez-Salinas et al. (2020)."""

# El directorio base del proyecto SASQuaTCh (donde está este archivo)
_PROJECT_DIR: str = os.path.dirname(os.path.abspath(__file__))

# Directorios locales (fuera de OneDrive, para no saturar espacio en nube)
_LOCAL_BASE: str = r"C:\TFM"
os.makedirs(_LOCAL_BASE, exist_ok=True)

DATASET_DIR: str = os.path.join(_PROJECT_DIR, "datasets")
"""Directorio raiz para datasets (local, pequeño)."""

RESULTS_DIR: str = os.path.join(_LOCAL_BASE, "results_sasquatch")
"""Directorio raiz para resultados de entrenamiento (local, C:\\TFM\\)"""

WORD2VEC_DIR: str = os.path.join(_PROJECT_DIR, "word2vec")
"""Directorio para guardar modelos Word2Vec (local, pequeño)."""

CIRCUITS_DIR: str = os.path.join(_LOCAL_BASE, "circuits_sasquatch")
"""Directorio para guardar circuitos pre-procesados (local, C:\\TFM\\)"""


# ──────────────────────────────────────────────
#  Dataclass de configuración
# ──────────────────────────────────────────────


@dataclass
class Config:
    """Configuración completa del pipeline de entrenamiento.

    Todos los campos tienen valores por defecto definidos en las constantes
    del módulo. Se puede instanciar directamente o mediante ``from_args()``.
    """

    # Reproducibilidad
    seed: int = SEED

    # Word2Vec
    v_word2vec: int = V_WORD2VEC

    # Dataset
    dataset: str = "mc"                     # "mc" | "imdb"
    max_tokens: int = MAX_TOKENS_MC
    dev_split: float = DEV_SPLIT
    test_split: float = TEST_SPLIT
    subsample: Optional[int] = None         # None = usar todo

    # Circuito
    n_qubits_data: int = 7                  # Se recalcula según max_tokens
    l_kernel: int = L_KERNEL
    kernel_type: str = KERNEL_TYPE
    reupload: int = REUPLOAD
    init_scale: float = INIT_SCALE
    device_backend: str = DEVICE_BACKEND
    circuit_type: str = CIRCUIT_TYPE

    # Entrenamiento
    lr: float = LR
    batch_size: int = BATCH_SIZE
    epochs: int = EPOCHS
    patience: int = PATIENCE
    optimizer: str = OPTIMIZER
    scheduler_type: str = SCHEDULER_TYPE
    scheduler_factor: float = SCHEDULER_FACTOR
    scheduler_patience: int = SCHEDULER_PATIENCE
    T_0: int = T_0
    T_mult: int = T_MULT
    diff_method: str = DIFF_METHOD
    grad_clip: Optional[float] = GRAD_CLIP

    # Directorios
    dataset_dir: str = DATASET_DIR
    results_dir: str = RESULTS_DIR
    word2vec_dir: str = WORD2VEC_DIR
    circuits_dir: str = CIRCUITS_DIR

    # Internos (se rellenan durante la ejecución)
    run_tag: str = ""
    """Identificador único de la ejecución (YYYYMMDD_HHMMSS_tag)."""
    results_path: str = ""
    """Ruta completa al directorio de resultados de esta ejecución."""

    # Modo de selección de max_tokens (no se guarda en JSON)
    _max_tokens_mode: str = "default"
    """Modo de selección de max_tokens: 'default', 'explicit', 'max' o 'mean'."""

    # ── propiedades derivadas ─────────────────

    @property
    def n_total_qubits(self) -> int:
        """Número total de qubits (datos + ancilla)."""
        return self.n_qubits_data + 1

    @property
    def params_kernel(self) -> int:
        """Número de parámetros del kernel ansatz, según el tipo.

        - 'strongly_entangling': L * 3 * N  (RY, RZ, RY + CNOT por capa)
        - 'basic_entangling':    L * N      (RX + CNOT por capa)
        """
        if self.kernel_type == "basic_entangling":
            return self.l_kernel * self.n_qubits_data
        return self.l_kernel * 3 * self.n_qubits_data

    @property
    def params_perceptron(self) -> int:
        """Número de parámetros del perceptron: 4 * N."""
        return 4 * self.n_qubits_data

    @property
    def total_params(self) -> int:
        """Número total de parámetros entrenables = reupload × kernel + perceptron."""
        return self.reupload * self.params_kernel + self.params_perceptron

    @property
    def max_features(self) -> int:
        """Número de features tras amplitude encoding = 2^N."""
        return 2 ** self.n_qubits_data

    # ── métodos ────────────────────────────────

    @staticmethod
    def from_args(argv: Optional[list[str]] = None) -> "Config":
        """Construye un Config desde argumentos de línea de comandos.

        Si no se pasan argumentos, se usa ``sys.argv[1:]``.
        """
        parser = argparse.ArgumentParser(
            description="SASQuaTCh — Quantum Language Model Training"
        )

        parser.add_argument("--dataset", 
                            choices=["mc", "imdb", "imdb_fixed"], default="mc")
        parser.add_argument("--max-tokens", type=int, default=None,
                            help="Máximo de tokens por review (se redondea a potencia de 2)")
        parser.add_argument("--max-tokens-mode", choices=["max", "mean"], default=None,
                            help="Modo automático: 'max' = review más largo, "
                                 "'mean' = promedio. Redondea a potencia de 2.")
        parser.add_argument("--n-qubits-data", type=int, default=None)
        parser.add_argument("--v-word2vec", type=int, default=V_WORD2VEC,
                            help="Dimensión de embeddings Word2Vec (más grande = más qubits)")
        parser.add_argument("--l-kernel", type=int, default=L_KERNEL)
        parser.add_argument("--kernel-type",
                            choices=["strongly_entangling", "basic_entangling"],
                            default=KERNEL_TYPE,
                            help="Tipo de kernel ansatz")
        parser.add_argument("--init-scale", type=float, default=INIT_SCALE,
                            help="Escala de init near-identity (0.01-0.1 mitiga barren plateau)")
        parser.add_argument("--grad-clip", type=float, default=None,
                            help="Gradient clipping max norm (None = sin clipping)")
        parser.add_argument("--device-backend",
                            choices=["auto", "lightning.gpu", "lightning.qubit", "default.qubit"],
                            default=DEVICE_BACKEND,
                            help="Backend de simulación (auto=mejor disponible)")
        parser.add_argument("--circuit-type",
                            choices=["sasquatch", "quantum_fnet"],
                            default=CIRCUIT_TYPE,
                            help="Tipo de circuito: sasquatch (QFT+IQFT) o quantum_fnet (QFT sin IQFT)")
        parser.add_argument("--reupload", type=int, default=REUPLOAD,
                            help="Data re-uploading factor (1=sin re-uploading), "
                                 "multiplica params del kernel por R")
        parser.add_argument("--lr", type=float, default=LR)
        parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
        parser.add_argument("--epochs", type=int, default=EPOCHS)
        parser.add_argument("--patience", type=int, default=PATIENCE)
        parser.add_argument("--seed", type=int, default=SEED)
        parser.add_argument("--diff-method", choices=["backprop", "parameter-shift", "best"],
                            default=DIFF_METHOD)
        parser.add_argument("--subsample", type=int, default=None)
        parser.add_argument("--dev-split", type=float, default=DEV_SPLIT)
        parser.add_argument("--test-split", type=float, default=TEST_SPLIT)
        parser.add_argument("--scheduler", choices=["plateau", "cosine"],
                            default=SCHEDULER_TYPE,
                            help="Tipo de scheduler: plateau o cosine")
        parser.add_argument("--T-0", type=int, default=T_0,
                            help="T_0 para CosineAnnealingWarmRestarts")
        parser.add_argument("--T-mult", type=int, default=T_MULT,
                            help="T_mult para CosineAnnealingWarmRestarts")
        parser.add_argument("--scheduler-factor", type=float, default=SCHEDULER_FACTOR,
                            help="Factor del scheduler (eta_min para cosine, factor de reduccion para plateau)")
        parser.add_argument("--scheduler-patience", type=int, default=SCHEDULER_PATIENCE,
                            help="Paciencia del scheduler ReduceLROnPlateau")
        parser.add_argument("--interactive", "-i", action="store_true",
                            help="Forzar modo interactivo aunque se pasen argumentos CLI")

        args = parser.parse_args(argv)

        cfg = Config(
            seed=args.seed,
            dataset=args.dataset,
            v_word2vec=args.v_word2vec,
            l_kernel=args.l_kernel,
            kernel_type=args.kernel_type,
            reupload=args.reupload,
            init_scale=args.init_scale,
            grad_clip=args.grad_clip,
            device_backend=args.device_backend,
            circuit_type=args.circuit_type,
            lr=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            scheduler_type=args.scheduler,
            scheduler_factor=args.scheduler_factor,
            scheduler_patience=args.scheduler_patience,
            T_0=args.T_0,
            T_mult=args.T_mult,
            diff_method=args.diff_method,
            subsample=args.subsample,
            dev_split=args.dev_split,
            test_split=args.test_split,
        )

        # Ajustar max_tokens según dataset
        if args.max_tokens is not None:
            cfg.max_tokens = _round_to_power_of_two(args.max_tokens)
            cfg._max_tokens_mode = "explicit"
        elif args.max_tokens_mode is not None:
            cfg._max_tokens_mode = args.max_tokens_mode
            cfg.max_tokens = 0  # placeholder, se computa tras cargar datos
        elif cfg.dataset == "mc":
            cfg.max_tokens = MAX_TOKENS_MC
            cfg._max_tokens_mode = "default"
        else:
            cfg.max_tokens = MAX_TOKENS_IMDB
            cfg._max_tokens_mode = "default"

        # Ajustar n_qubits_data
        if args.n_qubits_data is not None:
            cfg.n_qubits_data = args.n_qubits_data
        else:
            cfg.n_qubits_data = _compute_n_qubits(cfg.max_tokens, cfg.v_word2vec)

        return cfg

    def to_dict(self) -> dict:
        """Convierte la configuración a diccionario (para logging)."""
        return asdict(self)

    def save(self, path: str) -> None:
        """Guarda la configuración como JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @staticmethod
    def load(path: str) -> "Config":
        """Carga una configuración desde un archivo JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return Config(**data)


# ──────────────────────────────────────────────
#  Funciones auxiliares
# ──────────────────────────────────────────────


def _next_power_of_two(n: int) -> int:
    """Redondea un entero a la siguiente potencia de 2 (o lo devuelve si ya lo es).

    Args:
        n: Valor de entrada.

    Returns:
        La menor potencia de 2 mayor o igual a n.
    """
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


def _round_to_power_of_two(n: int) -> int:
    """Redondea un valor positivo a la siguiente potencia de 2, con cota inferior 1.

    Args:
        n: Valor de entrada.

    Returns:
        ``max(n, 1)`` redondeado a la siguiente potencia de 2.
    """
    return _next_power_of_two(max(n, 1))


def _compute_n_qubits(max_tokens: int, v_word2vec: int) -> int:
    """Calcula el número mínimo de qubits de datos necesario.

    ``max_features = max_tokens * v_word2vec`` debe caber en ``2^N``.
    """
    max_features = max_tokens * v_word2vec
    n = 1
    while 2 ** n < max_features:
        n += 1
    return n
