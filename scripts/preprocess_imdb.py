"""
preprocess_imdb.py - Prepara dataset IMDb fijo para experimentos controlados.

Genera un subset reproducible de IMDb (850 train + 150 dev + 500 test)
para que DisCoCirc y QFNet usen EXACTAMENTE los mismos datos.

Uso:
    python scripts/preprocess_imdb.py

Requiere: pip install datasets

Los datos se guardan en C:\\TFM\\datasets\\imdb_fixed\\ (ruta local compartida).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURACION
# ---------------------------------------------------------------------------
N_TRAIN = 1000
N_TEST = 500
DEV_SPLIT = 0.15
SEED = 69

LOCAL_OUT = Path(r"C:\TFM\datasets\imdb_fixed")
FALLBACK_OUT = Path(__file__).resolve().parent.parent / "datasets" / "imdb_fixed"


def clean_text(text: str) -> str:
    return (
        text.replace("<br /><br />", " ")
        .replace("<br />", " ")
        .replace("<br/>", " ")
        .lower()
    )


def main() -> None:
    from datasets import load_dataset

    print("=" * 60)
    print("Preprocess IMDb — subset fijo para experimentos")
    print("=" * 60)

    print("\nCargando IMDb desde HuggingFace...")
    imdb = load_dataset("imdb")

    train_raw = [
        (sample["label"], clean_text(sample["text"]))
        for sample in imdb["train"]
    ]
    random.Random(SEED).shuffle(train_raw)
    train_subset = train_raw[:N_TRAIN]

    rng = random.Random(SEED)
    rng.shuffle(train_subset)
    n_dev = max(1, int(len(train_subset) * DEV_SPLIT))
    dev_items = train_subset[:n_dev]
    train_items = train_subset[n_dev:]
    print(f"  Train: {len(train_items)}  Dev: {len(dev_items)}")

    test_raw = [
        (sample["label"], clean_text(sample["text"]))
        for sample in imdb["test"]
    ]
    random.Random(SEED).shuffle(test_raw)
    test_items = test_raw[:N_TEST]
    print(f"  Test:  {len(test_items)}")

    out_dir = LOCAL_OUT if LOCAL_OUT.exists() or os.access(
        str(LOCAL_OUT.parent), os.W_OK) else FALLBACK_OUT
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nGuardando en: {out_dir}")

    for name, items in [("train.txt", train_items),
                         ("dev.txt", dev_items),
                         ("test.txt", test_items)]:
        path = out_dir / name
        with open(path, "w", encoding="utf-8") as f:
            for label, text in items:
                f.write(f"{label} {text}\n")
        print(f"  {name}: {len(items)} muestras")

    print(f"\n¡Listo! Dataset en: {out_dir}")


if __name__ == "__main__":
    main()
