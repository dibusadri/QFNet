# SASQuaTCh & Quantum FNet — Clasificación Cuántica de Sentimiento

Clasificación binaria de sentimiento sobre reseñas de texto (IMDb, MC) usando **circuitos cuánticos variacionales** con arquitectura transformer inspirada en SASQuaTCh (arXiv:2403.14753) y QSAN (arXiv:2305.02652).

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.39+-green.svg)](https://pennylane.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Tabla de Contenidos

- [Problema y Objetivo](#-problema-y-objetivo)
- [Arquitecturas](#-arquitecturas)
- [Pipeline de Datos](#-pipeline-de-datos)
- [Resultados](#-resultados)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [Hiperparámetros y Funcionalidades](#-hiperparámetros-y-funcionalidades)
- [Backends y GPU](#-backends-y-gpu)
- [Referencias](#-referencias)

---

## 🎯 Problema y Objetivo

**Problema**: Clasificación binaria de sentimiento (positivo/negativo) sobre reseñas textuales usando modelos cuánticos variacionales (VQAs) integrados con PyTorch.

**Datasets**:

| Dataset | Muestras | Vocabulario | Origen |
|---------|----------|-------------|--------|
| **MC** (sintético) | ~130 frases | 17 palabras | Reviews de comida/software |
| **IMDb** | 50K reseñas | ~100K palabras | HuggingFace `datasets` |

**Objetivo**: Explorar el rendimiento de arquitecturas cuánticas tipo transformer para NLP, con foco en la escalabilidad del número de qubits y la mitigación de barren plateaus.

---

## 🏗️ Arquitecturas

El proyecto soporta **dos variantes** del circuito, seleccionables con `--circuit-type`:

### Quantum FNet ⭐ (default)

```
|ψ⟩ → QFT⊗N → U_kernel(θ) → H[ancilla] → U_p(θ) → medida
```

- **Sin IQFT**: los datos tras el kernel ansatz se leen directamente en el dominio de frecuencias
- Inspirado en el paper clásico **FNet** (arXiv:2105.03824), que demostró que eliminar la transformada inversa de Fourier no degrada el rendimiento en transformers
- Ahorra ~66 puertas IQFT (`ControlledPhaseShift` + `SWAP`) respecto a SASQuaTCh
- Menor profundidad → menor efecto de barren plateaus

### SASQuaTCh (original)

```
|ψ⟩ → QFT⊗N → U_kernel(θ) → IQFT⊗N → H[ancilla] → U_p(θ) → medida
```

- Arquitectura del paper original (arXiv:2403.14753)
- La IQFT devuelve los datos al dominio de posición antes del perceptron

### Data Re-uploading 🔄

Ambas arquitecturas soportan **data re-uploading** (`--reupload R`): los datos se
codifican R veces, intercaladas con capas de kernel independientes:

```
[AmpEmbed → QFT → U_kernel(θ₁)] → [AmpEmbed → QFT → U_kernel(θ₂)] → ... ×R → perceptron
```

- Cada repetición tiene sus propios parámetros de kernel (θ₁, θ₂, ... θ_R)
- Aumenta la expresividad del modelo sin añadir qubits
- **Coste**: R × más parámetros de kernel y R × más puertas
- **Total parámetros con reupload**: `R × L × 3 × N + 4 × N`

### Componentes comunes

| Componente | Operación | Parámetros |
|-----------|-----------|------------|
| **Embedding** | `AmplitudeEmbedding` (N qubits) | 0 (fijo) |
| **QFT⊗N** | `qml.QFT` (N qubits) | 0 (fijo) |
| **U_kernel(θ)** | `StronglyEntanglingLayers` (L capas sobre N qubits) | R × L × 3 × N |
| **H[ancilla]** | `qml.Hadamard` (1 qubit) | 0 (fijo) |
| **U_p(θ)** | Perceptron: `CRX, RX, CRZ, RZ` por cada data qubit → ancilla | 4 × N |
| **Medida** | `qml.probs(wires=[ancilla])` → `P(|1⟩)` | — |

**Total parámetros**: `R × L × 3 × N + 4 × N`

### Kernel Ansatz

| Tipo | Operación por qubit | Parámetros/qubit/capa |
|------|--------------------|-----------------------|
| `strongly_entangling` | RY → RZ → RY → CNOT | 3 |
| `basic_entangling` | RX → CNOT | 1 |

---

## 📊 Pipeline de Datos

```
Review textual
    → Tokenización
    → Word2Vec CBOW (V=8 default, configurable)
    → Concatenación + padding/truncado a 2^N
    → Normalización L2
    → AmplitudeEncoding → |ψ⟩ en N qubits
    → Circuito cuántico (Quantum FNet / SASQuaTCh)
    → BCE Loss + CosineAnnealingWarmRestarts + AdamW
```

**Word2Vec**: Entrenamiento ad-hoc con gensim sobre el corpus del dataset. Auto-retrain si no existe modelo guardado. Dimensión configurable con `--v-word2vec`.

---

## 📈 Resultados

| Ejecución | Dataset | Arquitectura | Parámetros | Qubits | Test Acc | Tiempo |
|-----------|---------|-------------|------------|--------|----------|--------|
| Última | IMDb (21.25K) | SASQuaTCh | 228 | 13 (12+1) | **60.3%** | ~50h |
| Anterior | IMDb (21.25K) | SASQuaTCh | 171 | 11 (10+1) | **58.3%** | ~16h |
| MC | MC (~130) | SASQuaTCh | 91 | 8 (7+1) | **82-83%** | <5 min |

> ⚠️ Los entrenamientos largos (50h) sufren de barren plateaus. El scheduler `CosineAnnealingWarmRestarts` (nuevo default) está diseñado para mitigar este problema reseteando periódicamente el learning rate.

---

## 📁 Estructura del Proyecto

```
SASQuaTCh/
├── README.md                     # Este archivo
├── requirements.txt              # Dependencias pip
├── TFM_2-environment.yml         # Entorno conda
├── .gitignore
├── plan_SASQuaTCh.md             # Plan técnico detallado
│
├── config.py                     # Constantes, dataclass Config, CLI
├── data_utils.py                 # Carga de datos, Word2Vec, encoding
├── encoding.py                   # Amplitude encoding wrapper
├── ansatz_kernel.py              # U_kernel (StronglyEntanglingLayers)
├── ansatz_perceptron.py          # U_p (perceptron readout)
├── sasquatch_circuit.py          # SASQuaTCh (QFT+IQFT)
├── quantum_fnet.py               # Quantum FNet (QFT sin IQFT)
├── train_model.py                # Pipeline de entrenamiento
├── utils.py                      # Métricas, plotting, logging
│
├── main.py                       # Entry point interactivo
├── run_imdb.py                   # Entry point CLI para IMDb
├── run_imdb.bat                  # Lanzador Windows
│
├── datasets/
│   ├── mc/                       # MC dataset
│   └── imdb/                     # IMDb (gitignored)
├── results/                      # Resultados de entrenamiento (gitignored)
└── word2vec/                     # Modelos Word2Vec (gitignored)
```

---

## 💿 Instalación

### Opción 1: Conda (recomendado)

```bash
cd SASQuaTCh
conda env create -f TFM_2-environment.yml
conda activate TFM_2
```

### Opción 2: pip + requirements.txt

```bash
cd SASQuaTCh
pip install -r requirements.txt
```

> **Nota**: PyTorch debe instalarse según tu sistema (CPU/CUDA). El `requirements.txt` asume CPU. Para GPU:
> ```bash
> pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu118
> ```

---

## 🚀 Uso

### Entrenamiento con IMDb (CLI, recomendado)

```bash
# Entrenamiento con defaults (Quantum FNet, CosineAnnealingWarmRestarts)
python run_imdb.py

# Con subsample para pruebas rápidas
python run_imdb.py --subsample 1000 --epochs 20

# Con SASQuaTCh original y ReduceLROnPlateau
python run_imdb.py --circuit-type sasquatch --scheduler plateau

# Ajuste completo de hiperparámetros
python run_imdb.py \
    --circuit-type quantum_fnet \
    --scheduler cosine \
    --l-kernel 7 \
    --v-word2vec 8 \
    --max-tokens 128 \
    --batch-size 32 \
    --lr 0.001 \
    --epochs 200 \
    --patience 50 \
    --init-scale 0.01 \
    --T-0 20 \
    --T-mult 2
```

### Entrenamiento interactivo (MC o IMDb)

```bash
python main.py
```

---

## ⚙️ Hiperparámetros y Funcionalidades

### Parámetros principales

| Argumento | Default | Descripción |
|-----------|---------|-------------|
| `--circuit-type` | `quantum_fnet` | `quantum_fnet` (sin IQFT) o `sasquatch` (original) |
| `--scheduler` | `cosine` | `cosine` (CosineAnnealingWarmRestarts) o `plateau` (ReduceLROnPlateau) |
| `--l-kernel` | `7` | Capas del kernel ansatz (más = más expresividad, más barren plateau) |
| `--v-word2vec` | `8` | Dimensión de embeddings Word2Vec (más = más qubits necesarios) |
| `--max-tokens` | `128` | Tokens máximos por review (redondeado a potencia de 2) |
| `--init-scale` | `0.01` | Escala de near-identity initialization (mitiga barren plateaus) |
| `--patience` | `50` | Épocas sin mejora para early stopping |
| `--T-0` | `20` | Épocas del primer ciclo de CosineAnnealingWarmRestarts |
| `--T-mult` | `2` | Factor multiplicativo por ciclo (20 → 40 → 80 → ...) |
| `--lr` | `0.001` | Learning rate inicial |
| `--batch-size` | `32` | Tamaño de batch |
| `--epochs` | `50` | Épocas máximas |
| `--kernel-type` | `strongly_entangling` | `strongly_entangling` (3 rot/qubit) o `basic_entangling` (1 rot/qubit) |
| `--reupload` | `1` | Factor de data re-uploading (1 = sin, >1 = R codificaciones intercaladas) |
| `--device-backend` | `auto` | `auto`, `lightning.gpu`, `lightning.qubit`, `default.qubit` |
| `--scheduler-factor` | `0.01` | Factor del scheduler (gamma para plateau, solo informativo para cosine) |
| `--grad-clip` | `None` | Gradient clipping max norm |
| `--subsample` | `None` | Usar solo N muestras (pruebas rápidas) |

### Funcionalidades destacadas

| Funcionalidad | Descripción |
|---------------|-------------|
| **Autodetección de backend** | `lightning.gpu` → `default.qubit` (+backprop) → `lightning.qubit`. El mejor disponible se selecciona solo. |
| **Backpropagation** | `default.qubit` + `diff_method="backprop"` es ~7-20× más rápido que parameter-shift |
| **Data Re-uploading** | Re-codifica los datos R veces intercaladas con capas de kernel. Aumenta expresividad sin añadir qubits. |
| **CosineAnnealingWarmRestarts** | Resetea el LR periódicamente para escapar de barren plateaus. Más efectivo que ReduceLROnPlateau para VQAs. |
| **Near-identity initialization** | Inicializa parámetros en `[-scale, scale]` para empezar en región de gradientes no nulos |
| **Gradient clipping** | Opcional para estabilizar entrenamiento |
| **Word2Vec auto-retrain** | Entrena automáticamente si no existe modelo guardado |
| **Early stopping** | Guarda el mejor modelo y para cuando no hay mejora |
| **Métricas y gráficas** | `training_log.json`, `curves.png`, `circuit_metrics.json`, `summary.json` por ejecución |
| **Factory pattern** | Selección dinámica de circuito (`QuantumFNetCircuit` / `SASQuaTChCircuit`) |

---

## 🖥️ Backends y GPU

### Backends disponibles

| Backend | Dispositivo | Backprop | Velocidad relativa |
|---------|------------|----------|-------------------|
| `default.qubit` | CPU | ✅ | **1× (referencia)** |
| `lightning.qubit` | CPU | ❌ | ~0.05-0.1× (parameter-shift) |
| `lightning.gpu` | GPU | ❌ | — (solo expectation values) |

### Estrategia de autodetección

```
Prioridad: lightning.gpu → default.qubit (+backprop) → lightning.qubit (explícito)
```

- `default.qubit` + `backprop` es el predeterminado real (~7-20× más rápido que alternativas)
- `lightning.gpu` se intenta primero pero requiere `parameter-shift` (más lento para >50 params)
- `lightning.qubit` solo se usa si se solicita explícitamente

### ¿Por qué no GPU + backprop?

Actualmente **ningún framework cuántico** soporta GPU + backpropagation para simulación con `qml.probs()`. El análisis detallado (5 frameworks evaluados) está en [`plan_SASQuaTCh.md`](plan_SASQuaTCh.md#26-análisis-gpu-y-frameworks-cuánticos). La infraestructura de autodetección permite migrar a `lightning.gpu` + backprop cuando esté disponible cambiando una sola línea.

### Nota sobre adjoint

`diff_method='adjoint'` en `lightning.qubit` **no es compatible** con `qml.probs()` en PennyLane 0.44.1, lanzando `QuantumFunctionError`. No se puede usar como alternativa a backprop.

### Nota sobre shots (muestreo)

Una pregunta frecuente es si usar **shots** (muestreo de la distribución de salida) en lugar del statevector completo podría acelerar el entrenamiento.

**¿Shots + backprop?** ❌ Incompatible. `diff_method='backprop'` requiere el statevector exacto para autograd.

**¿Shots + parameter-shift?** Técnicamente sí, pero:

| Método | Coste por batch | Escala con |
|--------|:---------------:|:----------:|
| **backprop** (statevector) | 1 forward + 1 backward | O(2^N) — 1024 para N=10 |
| **parameter-shift + shots** | 2 × P forwards | O(P) — 2 × 500 = 1000 para P=500 |

Con nuestro circuito (N ~ 8-10, P ~ 200-500), ambos métodos tienen coste similar (~1000 operaciones) pero parameter-shift tiene el **overhead de construir/re-evaluar el circuito** 2P veces. El benchmark real confirma:

- **Sin batch** (1 muestra): parameter-shift/lightning es **~3.8× más rápido** que backprop/default.qubit
- **Batch=32** (nuestro caso): parameter-shift/lightning es solo **~1.1× más rápido** — diferencia marginal

**Conclusión:** Con qubits modestos (N ≤ 12) y muchos parámetros (P > 100), **backprop + default.qubit es tan rápido o más que cualquier alternativa**. Shots solo serían beneficiosos para circuitos muy anchos (N ⨠ 12) y superficiales (P ≪ 100), donde O(2^N) se vuelve prohibitivo y O(P) es manejable.

---

## 🩹 Monkey-patch de MottonenStatePreparation

### El problema

PennyLane (v0.39+) tiene una restricción **artificial** en [`MottonenStatePreparation`](SASQuaTCh/.venv/Lib/site-packages/pennylane/templates/state_preparations/mottonen.py:411) que impide el broadcasting con batch. Esto bloquea el data re-uploading (`reupload > 1`) porque `AmplitudeEmbedding` usa `MottonenStatePreparation` internamente y la segunda codificación encuentra los qubits fuera del estado |0⟩.

```python
# mottonen.py, lineas 411-416 — el guard clause que causa el problema:
if len(qml.math.shape(state_vector)) > 1:
    raise ValueError("Broadcasting with MottonenStatePreparation is not supported...")
```

### La solución

El código subyacente (`compute_theta`, `_get_alpha_y`, `_get_alpha_z`, `_apply_uniform_rotation_dagger`) **YA SOPORTA broadcasting** de forma nativa. El archivo [`_mottonen_patch.py`](SASQuaTCh/_mottonen_patch.py) reemplaza `MottonenStatePreparation.compute_decomposition` con una versión idéntica pero sin ese guard clause.

Los entry points ([`run_imdb.py`](SASQuaTCh/run_imdb.py:35) y [`main.py`](SASQuaTCh/main.py:25)) aplican el patch automáticamente al inicio. No se requiere ninguna acción adicional del usuario.

### Rendimiento

Los datos reales (CPU, `default.qubit` + `backprop`, batch=32, kernel_type=`strongly_entangling`, l_kernel=7, IMDb 21K muestras):

| Config | Qubits | Forward/batch | Train/batch | Epoch (train) | Factor vs R=1 |
|--------|:-----:|:-------------:|:-----------:|:-------------:|:-------------:|
| R=1 | 10 | 213ms | 417ms | **~5 min** | 1× |
| R=2 | 10 | 1,087ms | 2,410ms | **~27 min** | ~5.8× |
| R=1 | 12 | ~1s* | ~2s* | **~25 min*** | ~5× |

> *Estimación basada en escalado ~4× por 2 qubits adicionales.

**¿Por qué R=2 es ~6× más lento (no 2×)?** El primer `AmplitudeEmbedding` se aplica sobre |0...0⟩ (fase cero → solo cascada RY). El segundo se aplica tras QFT+kernel (fase no nula → cascadas RY + RZ = **el doble de puertas**). Además, el backward propaga gradientes por todas las puertas, añadiendo ~120% de overhead.

> ⚠️ La escalabilidad con `reupload` es **super-lineal** (~3× por cada duplicación de R). Para experimentos rápidos, priorizar reducir qubits (vía `--max-tokens` o `--v-word2vec`) antes que reducir R. Con 8 qubits y R=2, un epoch es **~5 min**.

---

## 📚 Referencias

1. **SASQuaTCh** (2024): "Learning with SASQuaTCh: a Novel Variational Quantum Transformer Architecture with Kernel-Based Self-Attention" — [arXiv:2403.14753](https://arxiv.org/abs/2403.14753)
2. **FNet** (2021): "FNet: Mixing Tokens with Fourier Transforms" — [arXiv:2105.03824](https://arxiv.org/abs/2105.03824)
3. **QSAN** (2023): "Design of a Quantum Self-Attention Neural Network on Quantum Circuits" — [arXiv:2305.02652](https://arxiv.org/abs/2305.02652)
4. **PennyLane**: [pennylane.ai](https://pennylane.ai/)
5. **CUDA-Q**: [NVIDIA CUDA-Q](https://developer.nvidia.com/cuda-q)

---