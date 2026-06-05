"""
Utilidades de datos: carga de datasets, tokenización, Word2Vec y preprocesado
para amplitude encoding.
"""

from __future__ import annotations

import os
import re
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec


# ──────────────────────────────────────────────
#  Carga de datasets
# ──────────────────────────────────────────────


def _parse_mc_file(path: str) -> list[tuple[int, str]]:
    """Parsea un archivo MC en formato ``label texto`` (sin punto final).

    Args:
        path: Ruta al archivo .txt.

    Returns:
        Lista de ``(label, texto)``.
    """
    items: list[tuple[int, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Formato: "1 man bakes tasty lunch . he used to be ..."
            # El primer carácter es el label (0 o 1), seguido de espacio y el texto
            if len(line) > 1 and line[0] in ("0", "1") and line[1] == " ":
                label = int(line[0])
                text = line[2:].strip()
                items.append((label, text))
    return items


def load_mc(data_dir: str) -> tuple[list[tuple[int, str]], ...]:
    """Carga los tres splits del dataset MC.

    Returns:
        ``(train_items, dev_items, test_items)``, cada uno como
        ``list[(label, text)]``.
    """
    train = _parse_mc_file(os.path.join(data_dir, "mc_train.txt"))
    dev = _parse_mc_file(os.path.join(data_dir, "mc_dev.txt"))
    test = _parse_mc_file(os.path.join(data_dir, "mc_test.txt"))
    return train, dev, test


def load_imdb(
    data_dir: str,
    subsample: Optional[int] = None,
    dev_split: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]], list[tuple[int, str]]]:
    """Carga el dataset IMDb desde HuggingFace Datasets.

    Args:
        data_dir: Directorio donde cachear el dataset.
        subsample: Si se especifica, usa solo N muestras de train.
        dev_split: Fracción de train para validation.
        seed: Semilla para el split reproducible.

    Returns:
        ``(train_items, dev_items, test_items)``.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "Se necesita 'datasets' para cargar IMDb. "
            "Instálalo con: pip install datasets"
        )

    print("Cargando IMDb desde HuggingFace...")
    dataset = load_dataset("imdb", cache_dir=data_dir)

    # Test set ya viene separado
    test_raw = dataset["test"]
    test_items = [(sample["label"], sample["text"]) for sample in test_raw]

    # Train set: separar train/dev
    train_raw = dataset["train"]
    all_train = [(sample["label"], sample["text"]) for sample in train_raw]

    if subsample is not None:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(all_train), size=subsample, replace=False)
        all_train = [all_train[i] for i in indices]

    # Split train/dev
    n_dev = int(len(all_train) * dev_split)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_train))
    dev_indices = perm[:n_dev]
    train_indices = perm[n_dev:]

    train_items = [all_train[i] for i in train_indices]
    dev_items = [all_train[i] for i in dev_indices]

    return train_items, dev_items, test_items


def load_imdb_fixed(data_dir: str) -> tuple[list[tuple[int, str]], ...]:
    """Carga dataset IMDb pre-procesado (subset fijo identico para ambos modelos).

    Los ficheros son generados por ``scripts/preprocess_imdb.py``.

    Busca primero en C:\\TFM\\datasets\\imdb_fixed\\, luego en data_dir.

    Returns:
        ``(train_items, dev_items, test_items)`` con split exacto.
    """
    candidates = [
        Path(r"C:\TFM\datasets\imdb_fixed"),
        Path(data_dir) / "imdb_fixed",
    ]

    fixed_dir = None
    for p in candidates:
        if p.is_dir():
            fixed_dir = p
            break

    if fixed_dir is None:
        print("\n" + "=" * 60)
        print("  Dataset imdb_fixed no encontrado.")
        print("=" * 60)
        for p in candidates:
            print(f"    - {p}")
        print(f"\n  Para generarlo, ejecuta:")
        print(f"    python scripts/preprocess_imdb.py")
        print("=" * 60 + "\n")
        raise FileNotFoundError(
            "Dataset imdb_fixed no encontrado. "
            "Ejecuta 'python scripts/preprocess_imdb.py' primero."
        )

    train = _parse_mc_file(os.path.join(fixed_dir, "train.txt"))
    dev = _parse_mc_file(os.path.join(fixed_dir, "dev.txt"))
    test = _parse_mc_file(os.path.join(fixed_dir, "test.txt"))
    print(f"  imdb_fixed ({fixed_dir}): train={len(train)}, dev={len(dev)}, test={len(test)}")
    return train, dev, test


# ──────────────────────────────────────────────
#  Tokenización
# ──────────────────────────────────────────────


def tokenize(text: str) -> list[str]:
    """Tokeniza un texto: minúsculas, split por espacios/puntuación simple.

    Para MC (vocabulario muy pequeño) esto es suficiente.
    Para IMDb se puede cambiar a ``nltk.word_tokenize`` si es necesario.
    """
    text = text.lower()
    # Reemplazar puntuación común por espacios
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t]


# ──────────────────────────────────────────────
#  Word2Vec
# ──────────────────────────────────────────────


class _EpochLogger(CallbackAny2Vec):
    """Callback para logging durante el entrenamiento de Word2Vec."""

    def __init__(self) -> None:
        self.epoch = 0

    def on_epoch_end(self, model: Word2Vec) -> None:
        self.epoch += 1
        if self.epoch % 10 == 0 or self.epoch == 1:
            print(f"  Word2Vec epoch {self.epoch}")


def train_word2vec(
    sentences: list[list[str]],
    vector_size: int = 4,
    path: Optional[str] = None,
) -> Word2Vec:
    """Entrena un modelo Word2Vec CBOW.

    Args:
        sentences: Lista de oraciones tokenizadas.
        vector_size: Dimensión del embedding.
        path: Si se especifica, guarda el modelo en esta ruta.

    Returns:
        Modelo Word2Vec entrenado.
    """
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=3,
        min_count=1,
        sg=0,                # CBOW
        workers=4,
        epochs=100,
        seed=42,
        callbacks=[_EpochLogger()],
    )
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
        print(f"Word2Vec guardado en: {path}")
    return model


def load_word2vec(path: str) -> Word2Vec:
    """Carga un modelo Word2Vec guardado."""
    return Word2Vec.load(path)


# ──────────────────────────────────────────────
#  Preprocesado para Amplitude Encoding
# ──────────────────────────────────────────────


def encode_review(
    text: str,
    w2v_model: Word2Vec,
    max_tokens: int,
    max_features: int,
) -> np.ndarray:
    """Convierte un texto en un vector normalizado para amplitude encoding.

    Proceso:
        1. Tokenizar.
        2. Obtener vector Word2Vec (V=4) por token.
        3. Concatenar todos los vectores → vector plano.
        4. Padding o truncado a ``max_features``.
        5. Normalización L2.

    Args:
        text: Texto de entrada.
        w2v_model: Modelo Word2Vec entrenado.
        max_tokens: Máximo número de tokens.
        max_features: Tamaño del vector de salida (debe ser 2^N).

    Returns:
        Array numpy 1-D normalizado, listo para ``AmplitudeEmbedding``.
    """
    tokens = tokenize(text)[:max_tokens]
    vec_size = w2v_model.vector_size  # V

    # Obtener vectores (word2vec devuelve cero para OOV)
    vectors = []
    for token in tokens:
        try:
            v = w2v_model.wv[token]
        except KeyError:
            v = np.zeros(vec_size)
        vectors.append(v)

    if len(vectors) == 0:
        # Texto vacío → vector de ceros
        features = np.zeros(max_features)
        features[0] = 1.0  # pequeño sesgo
        return features / np.linalg.norm(features)

    # Concatenar
    flat = np.concatenate(vectors)  # shape: (len(tokens) * V,)

    # Padding o truncado
    if len(flat) < max_features:
        padded = np.zeros(max_features)
        padded[: len(flat)] = flat
    else:
        padded = flat[:max_features]

    # Normalización L2
    norm = np.linalg.norm(padded)
    if norm > 0:
        padded = padded / norm
    else:
        padded[0] = 1.0

    return padded


def prepare_dataset(
    dataset_name: str,
    w2v_model: Word2Vec,
    max_tokens: int,
    max_features: int,
    items: list[tuple[int, str]],
    cache_path: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocesa un conjunto de items a features + labels.

    Args:
        dataset_name: Nombre del dataset (para logging).
        w2v_model: Modelo Word2Vec.
        max_tokens: Máximo de tokens por review.
        max_features: Dimensión del vector amplitude-encoded.
        items: Lista de ``(label, text)``.
        cache_path: Si se especifica, guarda/carga desde pickle.

    Returns:
        ``(features, labels)`` donde features es ``(N, max_features)``
        y labels es ``(N,)``.
    """
    # Intentar cargar desde caché
    if cache_path and os.path.exists(cache_path):
        print(f"Cargando features desde caché: {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    n = len(items)
    features = np.zeros((n, max_features), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)

    for i, (label, text) in enumerate(items):
        features[i] = encode_review(text, w2v_model, max_tokens, max_features)
        labels[i] = label

        if (i + 1) % 50 == 0:
            print(f"  [{dataset_name}] Procesados {i + 1}/{n}")

    # Guardar en caché
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump((features, labels), f)
        print(f"Features guardados en caché: {cache_path}")

    return features, labels


# ──────────────────────────────────────────────
#  Estadísticas de tokens
# ──────────────────────────────────────────────


def compute_token_statistics(
    items: list[tuple[int, str]],
    mode: str = "max",
) -> tuple[int, dict]:
    """Calcula estadísticas de tokens de un conjunto de items y devuelve
    el valor de ``max_tokens`` redondeado a la siguiente potencia de 2.

    Args:
        items: Lista de ``(label, text)``.
        mode:
            - ``'max'``:  usa el máximo de tokens entre todos los items.
            - ``'mean'``: usa la media de tokens (redondeada al alza).

    Returns:
        ``(max_tokens_pow2, stats_dict)`` donde ``stats_dict`` contiene
        las estadísticas detalladas: max, min, mean, median, std, n_reviews,
        mode, max_tokens_raw y max_tokens_pow2.
    """
    from config import _round_to_power_of_two

    token_counts = np.array([len(tokenize(text)) for _, text in items])
    stats: dict = {
        "max": int(token_counts.max()),
        "min": int(token_counts.min()),
        "mean": float(token_counts.mean()),
        "median": float(np.median(token_counts)),
        "std": float(token_counts.std()),
        "n_reviews": len(items),
    }

    if mode == "max":
        raw = stats["max"]
    elif mode == "mean":
        raw = int(np.ceil(stats["mean"]))
    else:
        raise ValueError(f"Modo desconocido: '{mode}'. Opciones: 'max', 'mean'.")

    pow2 = _round_to_power_of_two(raw)
    stats["mode"] = mode
    stats["max_tokens_raw"] = raw
    stats["max_tokens_pow2"] = pow2

    return pow2, stats
