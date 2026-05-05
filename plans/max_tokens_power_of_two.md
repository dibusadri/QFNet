# Plan: `max_tokens` como potencia de 2 con modos automaticos

## 1. Motivacion

Actualmente `MAX_TOKENS_IMDB = 100` no es potencia de 2. Con `V = 8` (Word2Vec), el espacio de features es `T * V = 800`, que requiere `N = ceil(log2(800)) = 10` qubits (`max_features = 2^10 = 1024`). Esto desperdicia `1024 - 800 = 224` slots del espacio de Hilbert que los 10 qubits ya estan pagando. Si `T = 128 = 2^7`, entonces `T * V = 1024 = 2^10` exacto, aprovechando cada amplitud disponible sin overhead.

### Relacion `T`, `V`, `N`

```
max_features = T * V  <= 2^N
```

Dado que `V` ya es potencia de 2 (8, 16...), si `T` tambien lo es, el producto `T * V` es potencia de 2 y `2^N` se aprovecha al maximo. Formalmente:

```
N = log2(T * V) = log2(T) + log2(V)    (cuando T es potencia de 2)
```

## 2. Puntos de modificacion

Hay 4 lugares donde `max_tokens` se fija o fluye:

| # | Archivo | Linea(s) | Que hace ahora | Que debe hacer |
|---|---------|----------|----------------|----------------|
| 1 | [`config.py`](config.py:30) | 30 | `MAX_TOKENS_IMDB: int = 100` | Cambiar a `128` |
| 2 | [`config.py`](config.py:183) | 193,240-245 | `--max-tokens` acepta cualquier int | Aceptar `--max-tokens` (valor directo) y `--max-tokens-mode` (max/mean) |
| 3 | [`run_imdb.py`](run_imdb.py:79) | 79 | `cfg.max_tokens = 100` hardcodeado | Usar `--max-tokens` o `--max-tokens-mode`, con logica de computo automatico |
| 4 | [`main.py`](main.py:55) | 55 | `cfg.max_tokens = 100` hardcodeado | Preguntar al usuario con opciones de modo |

## 3. Funciones nuevas necesarias

### 3.1 `_next_power_of_two(n: int) -> int` en `config.py`

```python
def _next_power_of_two(n: int) -> int:
    """Redondea n a la siguiente potencia de 2 (o n si ya lo es)."""
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p
```

### 3.2 `_round_to_power_of_two(n: int) -> int` en `config.py`

Wrapper semantico para redondear `max_tokens`:

```python
def _round_to_power_of_two(n: int) -> int:
    """Redondea un valor a la siguiente potencia de 2, con cota inferior 1."""
    return _next_power_of_two(max(n, 1))
```

### 3.3 `compute_token_statistics(items, mode) -> int` en `data_utils.py`

```python
def compute_token_statistics(
    items: list[tuple[int, str]],
    mode: str = "max",
) -> tuple[int, dict]:
    """Calcula estadisticas de tokens y devuelve el valor redondeado a potencia de 2.

    Args:
        items: Lista de (label, text).
        mode:
            - 'max':   maximo numero de tokens en un review
            - 'mean':  media de tokens por review

    Returns:
        (max_tokens_pow2, stats_dict) donde stats_dict contiene:
        {max, min, mean, median, std, mode, max_tokens_raw, max_tokens_pow2}
    """
    token_counts = [len(tokenize(text)) for _, text in items]
    arr = np.array(token_counts)
    stats = {
        "max": int(arr.max()),
        "min": int(arr.min()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "n_reviews": len(items),
    }
    if mode == "max":
        raw = stats["max"]
    elif mode == "mean":
        raw = int(np.ceil(stats["mean"]))
    else:
        raise ValueError(f"Modo desconocido: {mode}")

    pow2 = _round_to_power_of_two(raw)
    stats["mode"] = mode
    stats["max_tokens_raw"] = raw
    stats["max_tokens_pow2"] = pow2
    return pow2, stats
```

## 4. Modificaciones detalladas por archivo

### 4.1 [`config.py`](config.py) — Constantes, argparse y helpers

**Cambio A**: `MAX_TOKENS_IMDB` de 100 a 128

```python
MAX_TOKENS_IMDB: int = 128
"""Maximo numero de tokens para IMDb (potencia de 2)."""
```

**Cambio B**: Nuevo argumento `--max-tokens-mode` en `from_args()`

```python
parser.add_argument("--max-tokens", type=int, default=None,
                    help="Maximo numero de tokens (se redondea a potencia de 2)")
parser.add_argument("--max-tokens-mode", choices=["max", "mean"], default=None,
                    help="Modo automatico: 'max' usa el review mas largo, "
                         "'mean' usa el promedio. Redondea a potencia de 2.")
```

**Cambio C**: Logica de resolucion de `max_tokens` en `from_args()`

```python
# En from_args(), despues de parsear:

# Prioridad: --max-tokens explicito > --max-tokens-mode > default segun dataset
if args.max_tokens is not None:
    cfg.max_tokens = _round_to_power_of_two(args.max_tokens)
    cfg._max_tokens_mode = "explicit"
elif args.max_tokens_mode is not None:
    cfg._max_tokens_mode = args.max_tokens_mode
    # El valor real se computa tras cargar el dataset (se deja pendiente)
    cfg.max_tokens = 0  # placeholder
else:
    cfg._max_tokens_mode = "default"
    if cfg.dataset == "mc":
        cfg.max_tokens = MAX_TOKENS_MC
    else:
        cfg.max_tokens = MAX_TOKENS_IMDB
```

**Cambio D**: Añadir campo `_max_tokens_mode` a `Config` dataclass

```python
_max_tokens_mode: str = "default"
"""Modo de seleccion de max_tokens: 'default', 'explicit', 'max', 'mean'."""
```

**Cambio E**: Añadir `_next_power_of_two()` y `_round_to_power_of_two()` como funciones auxiliares.

### 4.2 [`data_utils.py`](data_utils.py) — Estadisticas de tokens

**Cambio**: Añadir `compute_token_statistics()` como funcion publica (ver seccion 3.3).

Requiere importar `numpy as np` (ya esta importado).

### 4.3 [`run_imdb.py`](run_imdb.py) — CLI de IMDb

**Cambio A**: Añadir `--max-tokens` y `--max-tokens-mode` al `ArgumentParser`

```python
parser.add_argument("--max-tokens", type=int, default=None,
                    help="Maximo numero de tokens (se redondea a potencia de 2)")
parser.add_argument("--max-tokens-mode", choices=["max", "mean"], default=None,
                    help="Modo automatico: 'max'=review mas largo, 'mean'=promedio")
```

**Cambio B**: Sustituir el hardcodeo `cfg.max_tokens = 100` (linea 79) por:

```python
from data_utils import compute_token_statistics, tokenize

# ...despues de cargar train_items...
if args.max_tokens is not None:
    cfg.max_tokens = _round_to_power_of_two(args.max_tokens)
    print(f"  max_tokens: {args.max_tokens} -> {cfg.max_tokens} (potencia de 2)")
elif args.max_tokens_mode is not None:
    pow2, stats = compute_token_statistics(train_items, mode=args.max_tokens_mode)
    print(f"  Estadisticas de tokens (train):")
    print(f"    max={stats['max']}, min={stats['min']}, mean={stats['mean']:.1f}, median={stats['median']:.0f}")
    print(f"  Modo '{args.max_tokens_mode}': raw={stats['max_tokens_raw']} -> pow2={pow2}")
    if pow2 > 512:
        respuesta = input(f"  [WARNING] max_tokens={pow2} es >512. Esto requiere "
                          f"{_compute_n_qubits(pow2, cfg.v_word2vec)} qubits de datos. "
                          f"Continuar? [s/N]: ").strip().lower()
        if respuesta != "s":
            print("Abortado por el usuario.")
            sys.exit(0)
    cfg.max_tokens = pow2
else:
    cfg.max_tokens = MAX_TOKENS_IMDB  # 128 por defecto
```

**Cambio C**: El cache de features debe incluir `max_tokens` en el nombre para invalidacion:

```python
mt_suffix = f"_mt{cfg.max_tokens}"
cache_train = os.path.join(cache_dir, f"train{v_suffix}{mt_suffix}{subsample_suffix}.pkl")
```

### 4.4 [`main.py`](main.py) — Modo interactivo

**Cambio A**: En `_ask_config()`, tras seleccionar dataset IMDb, preguntar:

```python
if ds in ("imdb", "i"):
    cfg.dataset = "imdb"
    print("\nModos de max_tokens:")
    print("  [valor]  Numero exacto de tokens (se redondea a potencia de 2)")
    print("  [max]    Usar el review mas largo del dataset")
    print("  [mean]   Usar el promedio de tokens")
    print("  [enter]  Usar default (128)")
    mt_input = input("max_tokens: ").strip().lower()
    if mt_input == "max" or mt_input == "mean":
        cfg._max_tokens_mode = mt_input
        cfg.max_tokens = 0  # placeholder
    elif mt_input.isdigit():
        cfg.max_tokens = _round_to_power_of_two(int(mt_input))
        cfg._max_tokens_mode = "explicit"
    else:
        cfg.max_tokens = MAX_TOKENS_IMDB  # 128
        cfg._max_tokens_mode = "default"
```

**Cambio B**: En `_prepare_data()`, despues de cargar train_items, resolver modos automaticos:

```python
if cfg._max_tokens_mode in ("max", "mean"):
    pow2, stats = compute_token_statistics(train_items, mode=cfg._max_tokens_mode)
    print(f"Modo '{cfg._max_tokens_mode}': raw={stats['max_tokens_raw']} -> pow2={pow2}")
    if pow2 > 512:
        respuesta = input(f"[WARNING] max_tokens={pow2} es >512 ({_compute_n_qubits(pow2, cfg.v_word2vec)} qubits datos). Continuar? [s/N]: ").strip().lower()
        if respuesta != "s":
            print("Abortado.")
            sys.exit(0)
    cfg.max_tokens = pow2
    cfg.n_qubits_data = _compute_n_qubits(cfg.max_tokens, cfg.v_word2vec)
```

## 5. Diagrama de flujo de `max_tokens`

```mermaid
flowchart TD
    A["Usuario / CLI"] --> B{"Como se especifica\nmax_tokens?"}
    B -->|"--max-tokens N"| C["_round_to_power_of_two(N)"]
    B -->|"--max-tokens-mode max/mean"| D["Cargar train_items"]
    B -->|"nada (default)"| E["Usar constante:\nMC=17, IMDb=128"]

    D --> F["compute_token_statistics()\ncalcula max/mean de tokens"]
    F --> G["Redondear a potencia de 2"]
    G --> H{"pow2 > 512?"}
    H -->|"Si"| I["[WARNING] Preguntar\nabortar/continuar"]
    H -->|"No"| J["Asignar cfg.max_tokens"]

    C --> J
    E --> J
    I -->|"Continuar"| J
    I -->|"Abortar"| K["sys.exit(0)"]

    J --> L["cfg.n_qubits_data =\n_compute_n_qubits(T, V)"]
    L --> M["cfg.max_features = 2^N"]
    M --> N["encode_review() usa T tokens\ny rellena a max_features"]
```

## 6. Invalidacion de cache

Actualmente el cache de features usa el sufijo `_v{V}` (dimension Word2Vec) y `_sub{N}` (subsample). Al añadir `max_tokens` como variable, el cache debe incluir tambien `_mt{T}`:

```python
mt_suffix = f"_mt{cfg.max_tokens}"
cache_train = os.path.join(cache_dir, f"train{v_suffix}{mt_suffix}{subsample_suffix}.pkl")
```

Esto aplica tanto en [`run_imdb.py`](run_imdb.py:142) como en [`main.py`](main.py:191-208).

## 7. Potencias de 2 tipicas para IMDb (con V=8)

| T (pow2) | T*V | N qubits | max_features | Uso |
|----------|-----|----------|--------------|-----|
| 16 | 128 | 7 | 128 | Test rapido |
| 32 | 256 | 8 | 256 | Test rapido |
| 64 | 512 | 9 | 512 | ~440 tokens desperdiciados del mean (~72) |
| 128 | 1024 | 10 | 1024 | DEFAULT. ~128 tokens, cubre media y mayoria |
| 256 | 2048 | 11 | 2048 | ~256 tokens, cubre la mayoria de reviews |
| 512 | 4096 | 12 | 4096 | WARNING threshold. Muchos reviews caben completos |
| 1024 | 8192 | 13 | 8192 | Todos los reviews caben (max ~2500 tokens) |

## 8. Resumen de cambios por archivo

| Archivo | Cambios |
|---------|---------|
| [`config.py`](config.py) | `MAX_TOKENS_IMDB=128`, +`_next_power_of_two()`, +`_round_to_power_of_two()`, +`--max-tokens-mode`, +campo `_max_tokens_mode` en `Config`, logica de resolucion en `from_args()` |
| [`data_utils.py`](data_utils.py) | +`compute_token_statistics()` |
| [`run_imdb.py`](run_imdb.py) | +`--max-tokens`, +`--max-tokens-mode`, logica de computo automatico, warning >512, cache con `_mt{T}` |
| [`main.py`](main.py) | `_ask_config()`: opciones de modo para max_tokens, `_prepare_data()`: resolucion de modos automaticos, warning >512, cache con `_mt{T}` |
