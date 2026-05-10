# Plan de Implementación: SASQuaTCh para Clasificación de Sentimiento (MC e IMDb)

## 1. Resumen del Proyecto

Entrenar un modelo cuántico-variacional de lenguaje para clasificación binaria de sentimiento sobre los datasets **MC** (synthetic food/software reviews, ~130 frases) e **IMDb** (movie reviews, ~50k muestras) usando la arquitectura **SASQuaTCh** (arXiv:2403.14753, 2024), adaptada a texto mediante el pipeline de **amplitude encoding + Word2Vec** propuesto en el paper **QSAN** (arXiv:2305.02652, 2023).

---

## 2. Decisiones Arquitectónicas y Técnicas

### 2.1 Librería Cuántica: **PennyLane + PyTorch**

| Aspecto | Decisión | Justificación |
|---------|----------|---------------|
| Librería cuántica | **PennyLane** v0.39+ | Ambos papers (SASQuaTCh, QSAN) usan PennyLane. El código existente (DisCoCirc) ya usa PennyLane vía lambeq. Integración nativa con PyTorch mediante `TorchLayer`. |
| Backend | **Autodetección**: `lightning.gpu` → `default.qubit` (backprop) → `lightning.qubit` (explícito) | El sistema detecta automáticamente el mejor backend disponible. `default.qubit` es el predeterminado real por ser el único que soporta backpropagation (~7-20× más rápido). |
| Diferenciación | `diff_method="backprop"` con autodetección | `default.qubit` + backprop es ~7-20× más rápido que parameter-shift. Si se usa `lightning.gpu` o `lightning.qubit`, se fuerza `parameter-shift` automáticamente. |
| Integración DL | **PyTorch** via `qml.qnn.TorchLayer` | Permite usar AdamW, CosineAnnealingWarmRestarts, early stopping (mismo patrón que [`DisCoCirc/train_model.py`](../DisCoCirc/train_model.py)). |

### 2.2 Word Embeddings: **Word2Vec CBOW ad-hoc (gensim)**

| Aspecto | Decisión | Justificación |
|---------|----------|---------------|
| Modelo | **CBOW** (Continuous Bag-of-Words) | El paper QSAN usa CBOW para MC. CBOW es más rápido que Skip-gram en corpus pequeños. |
| Dimensión | **V = 8** (default, configurable con `--v-word2vec`) | Aumentado de 4 a 8 para IMDb. Mayor dimensionalidad captura mejor la semántica, a costa de más qubits. El paper QSAN usa V=4 para MC. |
| Entrenamiento | **Ad-hoc** (sobre el corpus de cada dataset) | MC tiene solo 17 palabras únicas → ad-hoc es trivial. IMDb tiene ~100k vocabulario → entrenar CBOW sobre el corpus IMDb lleva ~2 min en CPU. Auto-retrain si no existe modelo guardado. |
| Librería | **gensim** `Word2Vec` | Estándar, eficiente en CPU, soporta multiprocesamiento. |
| Normalización | **L2-norm** de cada vector antes de amplitude encoding | Necesario para que `||x||² = 1` y los amplitudes sean válidos como estado cuántico. |

### 2.3 Estrategia de Encoding: **Review completo codificado como vector único de amplitudes**

**Proceso:**
1. Tokenizar review → secuencia de tokens
2. Mapear cada token a vector Word2Vec 4-d → secuencia de vectores 4-d
3. Concatenar todos los vectores = vector plano de longitud `T × V` (V=4)
4. **Padding/truncado** a longitud `max_features = 2^N` (potencia de 2)
5. Normalizar L2 → vector unitario
6. Amplitude encoding en N qubits de datos (vía `qml.AmplitudeEmbedding`)

**Cálculo de qubits:**

| Dataset | Max tokens | Max features (V=4) | Qubits datos (N) | Qubits totales (N+1 ancilla) |
|---------|-----------|-------------------|-----------------|------------------------------|
| **MC** | 17 palabras | 68 (2^7=128 ≥ 68) | **7** | **8** |
| **IMDb** (100 tok) | 100 | 400 (2^9=512 ≥ 400) | **9** | **10** |
| **IMDb** (200 tok) | 200 | 800 (2^10=1024 ≥ 800) | **10** | **11** |
| **IMDb** (500 tok) | 500 | 2000 (2^11=2048 ≥ 2000) | **11** | **12** |
| Máximo planificado | — | — | **19** | **20** |

### 2.4 Método de Diferenciación: Backpropagation vs Parameter-Shift

| Método | Pros | Contras |
|--------|------|---------|
| **Backprop** (`default.qubit` + `diff_method="backprop"`) | ~10× más rápido en CPU; gradientes exactos | No funciona con todos los dispositivos/mediciones |
| **Parameter-shift** | Universal; funciona con cualquier dispositivo | Lento (2 ejecuciones del circuito por parámetro por gradiente) |

**Estrategia implementada:** El sistema de autodetección en [`sasquatch_circuit.py`](sasquatch_circuit.py:37) y [`quantum_fnet.py`](quantum_fnet.py) prueba `lightning.gpu` → `default.qubit` → `lightning.qubit`. Si el backend es `default.qubit`, se usa `backprop` (~7-20× más rápido). Si es `lightning.*`, se fuerza `parameter-shift`. Ver sección [2.6](#26-análisis-gpu-y-frameworks-cuánticos) para el análisis completo de GPU y frameworks.

### 2.5 Pipeline de Datos

```
Review textual
    → Tokenización (split simple o nltk.word_tokenize)
    → Word2Vec embedding (CBOW, V=8 default, configurable)
    → Concatenación + padding/truncado a max_features = 2^N
    → Normalización L2
    → AmplitudeEncoding → estado |ψ⟩ en N qubits
    → Circuito (Quantum FNet o SASQuaTCh) → P(|1⟩)
    → BCE Loss + CosineAnnealingWarmRestarts + entrenamiento PyTorch
```

**Soporte para dos arquitecturas**: `--circuit-type quantum_fnet` (default, sin IQFT, inspirado en FNet arXiv:2105.03824) o `--circuit-type sasquatch` (original con IQFT).

### 2.6 Análisis GPU y Frameworks Cuánticos

#### 2.6.1 El problema: GPU + backpropagation

PennyLane soporta `diff_method="backprop"` **solo** con el simulador CPU [`default.qubit`](https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.default_qubit.html). Los backends GPU (`lightning.gpu`, `lightning.kokkos`) **no** soportan backpropagation:

| Backend | Dispositivo | ¿Backprop? | ¿Parameter-shift? | ¿Adjoint? | ¿`qml.probs()`? |
|---------|------------|------------|-------------------|-----------|-----------------|
| `default.qubit` | CPU | ✅ (~7-20× más rápido) | ✅ | ✅ | ✅ |
| `lightning.qubit` | CPU | ❌ | ✅ | ✅ | ✅ |
| `lightning.gpu` | GPU | ❌ | ✅ | ✅ | ❌ (solo expectation values) |
| `lightning.kokkos` | CPU/GPU | ❌ | ✅ | ❌ | ❌ |

**¿Por qué GPU + parameter-shift no es más rápido?**

El método parameter-shift requiere **2 × P** ejecuciones del circuito por cada paso de gradiente (donde P = parámetros entrenables). Para un circuito de ~200 parámetros:
- CPU + backprop: 1 ejecución forward + 1 backward (~7-20 ejecuciones equivalentes)
- GPU + parameter-shift: 2 × 200 = 400 ejecuciones del circuito

La GPU acelera cada ejecución individual ~2-5×, pero 400 ejecuciones dominan sobre ~20 equivalentes. **Resultado**: `default.qubit` + backprop es actualmente la opción más rápida para nuestro caso de uso.

#### 2.6.2 Comparativa de frameworks cuánticos

| Framework | Backprop | GPU+Backprop | Integración PyTorch | `qml.probs()` | Madurez |
|-----------|----------|-------------|---------------------|---------------|---------|
| **PennyLane** | ✅ (default.qubit) | ❌ | ✅ Nativa (`TorchLayer`) | ✅ | Alta (v0.39+) |
| **TorchQuantum** | ✅ (CPU) | ❌ (GPU solo inference) | ✅ Nativa | ✅ | Media (research) |
| **TensorFlow Quantum** | ✅ (CPU) | ❌ | ❌ (solo TF/Keras) | ✅ | Alta |
| **Qiskit Machine Learning** | ❌ (solo gradientes numéricos/param-shift) | N/A | ✅ Vía `TorchConnector` | ✅ | Alta |
| **CUDA-Q (NVIDIA)** | ✅ (GPU, nativa) | ✅ | ❌ (API propia C++/Python) | ✅ | Emergente |

**CUDA-Q** es el único framework que ofrece GPU + backprop nativo, pero:
- No tiene integración con PyTorch para `TorchLayer` (habría que reimplementar todo el pipeline)
- API y ecosistema menos maduros que PennyLane
- Comunidad más pequeña, menos documentación y ejemplos
- Migrar supondría reescribir `train_model.py`, `data_utils.py`, y el sistema de autodetección

#### 2.6.3 Infraestructura de autodetección implementada

El proyecto ya implementa detección automática de backend en [`sasquatch_circuit.py`](sasquatch_circuit.py:37) y [`quantum_fnet.py`](quantum_fnet.py):

```
Prioridad: lightning.gpu → default.qubit (backprop) → lightning.qubit (explícito)
```

- `lightning.gpu` se intenta primero. Si está disponible, se usa con `parameter-shift`.
- `default.qubit` es el predeterminado real, con `backprop` (~7-20× más rápido).
- `lightning.qubit` solo se usa si se solicita explícitamente con `--device lightning.qubit`.

Esta infraestructura hace que una futura migración a GPU+backprop sea **trivial**: si PennyLane añade soporte en `lightning.gpu`, solo hay que cambiar una línea en `_detect_backend()`.

#### 2.6.4 Recomendación

**Permanecer con PennyLane**. Razones:

1. **`default.qubit` + backprop ya es la opción más rápida** para circuitos con >50 parámetros entrenables.
2. **Integración PyTorch nativa** vía `TorchLayer` — AdamW, schedulers, early stopping, DataLoader funcionan sin código adicional.
3. **Migración futura trivial** — la infraestructura de autodetección ya está implementada. Cuando PennyLane o `lightning.gpu` añadan backprop, basta con actualizar la prioridad en `_detect_backend()`.
4. **Ecosistema maduro** — documentación extensa, comunidad activa, releases frecuentes.
5. **CUDA-Q** es prometedor pero requeriría reescribir todo el pipeline y perder la integración PyTorch.

---

## 3. Arquitectura del Circuito

### 3.0 Arquitecturas disponibles

El proyecto soporta dos variantes del circuito, seleccionables con `--circuit-type`:

| Tipo | Archivo | Descripción |
|------|---------|-------------|
| **`quantum_fnet`** ⭐ (default) | [`quantum_fnet.py`](quantum_fnet.py) | Quantum FNet: QFT → Kernel → H → Perceptron → medida (**sin IQFT**). Inspirado en FNet (arXiv:2105.03824). |
| **`sasquatch`** | [`sasquatch_circuit.py`](sasquatch_circuit.py) | SASQuaTCh original: QFT → Kernel → **IQFT** → H → Perceptron → medida. |

Quantum FNet elimina ~66 puertas IQFT (ControlledPhaseShift + SWAP) y reduce la profundidad del circuito, mitigando el problema de barren plateaus. El paper FNet demostró que eliminar la transformada inversa de Fourier no degrada el rendimiento en arquitecturas transformer.

### 3.1 Diagrama de Bloques

```mermaid
flowchart LR
    A["Review<br/>texto"] --> B["Tokenización"]
    B --> C["Word2Vec<br/>CBOW V=4"]
    C --> D["Amplitude<br/>Encoding<br/>N qubits datos"]
    D --> E["QFT⊗N<br/>N data qubits"]
    E --> F["U_kernelθ<br/>StronglyEntanglingLayers<br/>SOLO data qubits<br/>3 params/qubit/layer"]
    F --> G["IQFT⊗N<br/>N data qubits"]
    G --> H["H<br/>Hadamard<br/>ancilla"]
    H --> I["U_pθ<br/>Perceptron<br/>CRX,RX,CRZ,RZ<br/>por data qubit"]
    I --> J["Medición<br/>Ancilla<br/>P|1⟩ para BCE"]
    
    style A fill:#f9f,stroke:#333
    style J fill:#f9f,stroke:#333
    style D fill:#bbf,stroke:#333
    style E fill:#bfb,stroke:#333
    style F fill:#bfb,stroke:#333
    style G fill:#bfb,stroke:#333
    style H fill:#ff8,stroke:#333
    style I fill:#bfb,stroke:#333
```

### 3.2 Circuito Detallado (según Figuras 1-3 del paper)

```mermaid
sequenceDiagram
    participant r as Ancilla r
    participant q1 as Data q₁
    participant q2 as Data q₂
    participant qN as Data q_N
    
    Note over q1,qN: AmplitudeEmbedding(features) en q₁...q_N
    Note over q1,qN: QFT⊗N aplicado a q₁...q_N
    Note over q1,qN: U_kernel(θ) = L capas de StronglyEntanglingLayers<br/>Sobre q₁...q_N (NO ancilla)
    Note over q1,qN: IQFT⊗N aplicado a q₁...q_N
    Note over r: H (Hadamard) en ancilla
    Note over r,qN: U_p(θ): por cada data qubit q_i:<br/>CRX(θ₁, q_i, r) → RX(θ₂, r) →<br/>CRZ(θ₃, q_i, r) → RZ(θ₄, r)
    Note over r: qml.probs(wires=[r]) → [P(0), P(1)]
```

### 3.3 Componentes del Circuito

#### Fase 1: Amplitude Encoding (`encoding.py`)
- **Operación**: `qml.AmplitudeEmbedding(features=ψ_normalized, wires=range(N), normalize=True)`
- **Entrada**: Vector unitario de longitud `2^N`
- **Salida**: Estado cuántico `|ψ⟩ = Σ α_i |i⟩` donde `α_i` son las amplitudes normalizadas
- **Parámetros**: Ninguno (capa fija, no entrenable)
- **Alcance**: Solo los N qubits de datos

#### Fase 2: QFT⊗N (`sasquatch_circuit.py`)
- **Operación**: `qml.QFT(wires=range(N))`
- **Propósito**: Transformar a base de Fourier para permitir mezcla de canales (channel mixing) vía kernel en dominio frecuencial
- **Alcance**: Solo los N qubits de datos

#### Fase 3: U_kernel(θ) — Kernel Ansatz (`ansatz_kernel.py`)
- **Operación**: `qml.StronglyEntanglingLayers(weights=θ, wires=range(N))`
- **Alcance**: **SOLO los N qubits de datos** (NO incluye ancilla)
- **Estructura por capa** (por cada qubit):
  1. `qml.RY(θ[l, i, 0], wires=q_i)` — rotación Y
  2. `qml.RZ(θ[l, i, 1], wires=q_i)` — rotación Z
  3. `qml.RY(θ[l, i, 2], wires=q_i)` — rotación Y (3ª rotación)
  4. `qml.CNOT(wires=[q_i, q_{i+1}])` — entangling
- **Parámetros por capa**: `3 × N` (tres rotaciones RY, RZ, RY por qubit)
- **Parámetros total kernel**: `L_kernel × 3 × N`

> **Nota**: El paper usa `R(α, β, γ)` que son 3 rotaciones por qubit por capa. En `StronglyEntanglingLayers` de PennyLane los parámetros se interpretan como `[RY(θ₁), RZ(θ₂), RY(θ₃), CNOT]` por qubit — dando los 3 parámetros por qubit por capa requeridos.

#### Fase 4: IQFT⊗N (`sasquatch_circuit.py`)
- **Operación**: `qml.QFT(wires=range(N)).adjoint()` o `qml.QFT(wires=range(N)).inv()`
- **Propósito**: Volver a base computacional
- **Alcance**: Solo los N qubits de datos

#### Fase 5: Hadamard en Ancilla (`sasquatch_circuit.py`)
- **Operación**: `qml.Hadamard(wires=[ancilla_wire])`
- **Propósito**: Inicializar la ancilla en superposición antes del perceptron readout
- **Alcance**: Solo el qubit ancilla (wire = N, el último)

#### Fase 6: U_p(θ) — Perceptron Readout (`ansatz_perceptron.py`)
- **Operación**: Por cada qubit de datos `q_i` (i = 0, ..., N-1):
  1. `qml.CRX(θ[4*i + 0], wires=[q_i, ancilla])` — RX controlada por q_i
  2. `qml.RX(θ[4*i + 1], wires=ancilla)` — RX sin controlar (bias)
  3. `qml.CRZ(θ[4*i + 2], wires=[q_i, ancilla])` — RZ controlada por q_i
  4. `qml.RZ(θ[4*i + 3], wires=ancilla)` — RZ sin controlar (bias)
- **Parámetros total perceptron**: `4 × N` (CRX, RX, CRZ, RZ por cada qubit de datos)

#### Fase 7: Medición
- **Operación**: `qml.probs(wires=[ancilla_wire])`
- **Salida**: `[P(|0⟩), P(|1⟩)]`
- **Loss**: Binary cross-entropy: `BCE(y_true, P(|1⟩))`

### 3.4 Cómputo de Parámetros Totales

```
Parámetros totales = L_kernel × 3 × N + 4 × N

Ejemplo MC (N=7, L_kernel=3):
  Kernel: 3 × 3 × 7 = 63
  Perceptron: 4 × 7 = 28
  Total: 91 parámetros

Ejemplo IMDb (N=9, L_kernel=3):
  Kernel: 3 × 3 × 9 = 81
  Perceptron: 4 × 9 = 36
  Total: 117 parámetros

Ejemplo IMDb (N=11, L_kernel=3):
  Kernel: 3 × 3 × 11 = 99
  Perceptron: 4 × 11 = 44
  Total: 143 parámetros
```

### 3.5 Pseudocódigo del Circuito

```python
import pennylane as qml
import torch

def sasquatch_circuit(features, kernel_params, perceptron_params):
    """
    Circuito SASQuaTCh completo.
    
    Args:
        features: vector amplitude-encoded (2^N)
        kernel_params: θ_kernel de shape (L, N, 3)
        perceptron_params: θ_p de shape (4*N,)
    """
    N = len(qml.wires) - 1  # N data qubits, 1 ancilla
    ancilla = N
    
    # 1. Amplitude Encoding en data qubits
    qml.AmplitudeEmbedding(features, wires=range(N), normalize=True)
    
    # 2. QFT⊗N
    qml.QFT(wires=range(N))
    
    # 3. U_kernel(θ) — SOLO data qubits
    qml.StronglyEntanglingLayers(kernel_params, wires=range(N))
    
    # 4. IQFT⊗N
    qml.QFT(wires=range(N)).inv()
    
    # 5. Hadamard en ancilla
    qml.Hadamard(wires=[ancilla])
    
    # 6. U_p(θ) — Perceptron (CRX, RX, CRZ, RZ por data qubit)
    for i in range(N):
        qml.CRX(perceptron_params[4*i + 0], wires=[i, ancilla])
        qml.RX(perceptron_params[4*i + 1], wires=ancilla)
        qml.CRZ(perceptron_params[4*i + 2], wires=[i, ancilla])
        qml.RZ(perceptron_params[4*i + 3], wires=ancilla)
    
    # 7. Medición
    return qml.probs(wires=[ancilla])
```

---

## 4. Estructura de Archivos

```
SASQuaTCh/
│
├── config.py                     # Constantes, configuración, dataclasses
├── data_utils.py                 # Carga de datos, tokenización, Word2Vec
├── encoding.py                   # Amplitude encoding wrapper
├── ansatz_kernel.py              # U_kernel (StronglyEntanglingLayers, solo data qubits)
├── ansatz_perceptron.py          # U_p (perceptron readout: CRX,RX,CRZ,RZ por data qubit)
├── sasquatch_circuit.py          # Circuito SASQuaTCh original (con IQFT) + TorchLayer
├── quantum_fnet.py               # Circuito Quantum FNet (sin IQFT) + TorchLayer
├── train_model.py                # Pipeline de entrenamiento (factory pattern para circuitos)
├── utils.py                      # Métricas, plotting, logging
├── main.py                       # Punto de entrada con config interactiva
├── run_imdb.py                   # Entry point CLI para IMDb (sin interacción)
│
├── plan_SASQuaTCh.md             # Este plan
├── TODO.md                       # Notas y tareas pendientes
├── TFM_2-environment.yml         # Entorno conda
├── .gitignore
│
├── datasets/
│   ├── mc/                       # MC dataset (3 ficheros .txt copiados de DisCoCirc)
│   └── imdb/                     # IMDb (descargado vía datasets.load_dataset)
│
├── results/                      # Resultados de entrenamiento
│   └── YYYYMMDD_HHMMSS_tag/      # Carpeta por ejecución
│       ├── training_log.json
│       ├── curves.png
│       ├── circuit_metrics.json
│       ├── summary.json
│       └── model.pth
└── word2vec/                     # Modelos Word2Vec guardados
    ├── mc_word2vec.model
    └── imdb_word2vec.model
```

---

## 5. Diagrama de Clases / Módulos

```mermaid
classDiagram
    class Config {
        +int SEED
        +int V_WORD2VEC
        +int MAX_TOKENS
        +int N_QUBITS
        +int L_KERNEL
        +float LR
        +int BATCH_SIZE
        +int EPOCHS
        +float PATIENCE
        +str DIFF_METHOD
        +load_from_args()
        +to_dict()
    }
    
    class DataUtils {
        +load_mc() List
        +load_imdb() List
        +tokenize(text) List[str]
        +train_word2vec(sentences, path) Word2Vec
        +encode_review(text, model, max_features) np.ndarray
        +prepare_dataset(dataset_name) Tuple
    }
    
    class AmplitudeEncoding {
        +num_qubits: int
        +forward(features) qml.QNode
    }
    
    class KernelAnsatz {
        +num_qubits: int  (solo data, sin ancilla)
        +num_layers: int
        +num_params: int  (3 * N * L)
        +forward(params) qml.QNode
    }
    
    class PerceptronAnsatz {
        +num_data_qubits: int
        +ancilla_wire: int
        +num_params: int  (4 * N)
        +forward(params) qml.QNode
        +apply_one(wire_data, params_slice)
    }
    
    class SASQuaTChCircuit {
        +n_data: int
        +n_total: int  (n_data + 1 ancilla)
        +l_kernel: int
        +params_kernel: int  (3 * N * L)
        +params_perceptron: int  (4 * N)
        +total_params: int
        +circuit(features, params_k, params_p) List[float]
        +to_torch_layer() TorchLayer
    }
    
    class Trainer {
        +config: Config
        +model: torch.nn.Module
        +train_loader: DataLoader
        +dev_loader: DataLoader
        +optimizer: AdamW
        +scheduler: ReduceLROnPlateau
        +train() Dict
        +evaluate() Tuple
        +save_results()
        +plot_curves()
    }
    
    DataUtils --> Config : usa
    AmplitudeEncoding --> SASQuaTChCircuit : compone
    KernelAnsatz --> SASQuaTChCircuit : compone
    PerceptronAnsatz --> SASQuaTChCircuit : compone
    SASQuaTChCircuit --> Trainer : usa
    Trainer --> Config : configura
```

---

## 6. Pipeline de Entrenamiento

### 6.1 Flujo de Ejecución

```mermaid
flowchart TD
    A["main.py"] --> B{"Seleccionar<br/>dataset"}
    B --> C["MC"]
    B --> D["IMDb"]
    
    C --> E["data_utils.py<br/>Cargar MC .txt"]
    D --> F["data_utils.py<br/>Descargar IMDb via HF"]

    E --> G["data_utils.py<br/>Tokenizar + Word2Vec CBOW (V=4)"]
    F --> G
    
    G --> H["data_utils.py<br/>Amplitude preprocessing<br/>concatenar + padding + normalizar"]
    H --> I["sasquatch_circuit.py<br/>Construir circuito SASQuaTCh<br/>completo → TorchLayer"]
    I --> J["train_model.py<br/>Split train/dev/test"]
    J --> K["train_model.py<br/>Entrenar con early stopping"]
    K --> L{"¿Test<br/>accuracy aceptable?"}
    L -->|"Sí"| M["Guardar modelo<br/>y resultados"]
    L -->|"No"| N["Ajustar<br/>hiperparámetros"]
    N --> I
```

### 6.2 Hiperparámetros por Defecto

| Parámetro | Valor | Notas |
|-----------|-------|-------|
| `CIRCUIT_TYPE` | `quantum_fnet` | Quantum FNet (sin IQFT) — default. Alternativa: `sasquatch` |
| `SEED` | 42 | Reproducibilidad |
| `V_WORD2VEC` | 8 | Dimensión embedding (configurable con `--v-word2vec`) |
| `MAX_TOKENS_MC` | 17 | Suficiente para MC (máx palabras en dataset) |
| `MAX_TOKENS_IMDB` | 128 | Truncar reseñas (potencia de 2: 128 = 2^7) |
| `L_KERNEL` | 7 | Capas del kernel ansatz (aumentado de 3→7 para mayor expresividad) |
| `INIT_SCALE` | 0.01 | Near-identity initialization (más agresiva para mitigar barren plateaus) |
| `LR` | 1e-3 | Learning rate inicial |
| `BATCH_SIZE` | 4-8 | Limitado por simulación cuántica |
| `EPOCHS` | 200 | Con early stopping |
| `PATIENCE` | 50 | Épocas sin mejora para early stopping (aumentado de 20→50) |
| `DEV_SPLIT` | 0.15 | Fracción de dev |
| `TEST_SPLIT` | 0.15 | Fracción de test (IMDb tiene split propio) |
| `OPTIMIZER` | AdamW | Mismo que DisCoCirc |
| `SCHEDULER` | CosineAnnealingWarmRestarts (default) | T_0=20, T_mult=2, eta_min=lr×0.01. Alternativa: ReduceLROnPlateau |
| `SCHEDULER_PATIENCE` | 10 | Solo para ReduceLROnPlateau |
| `KERNEL_TYPE` | `strongly_entangling` | 3 rotaciones (RY,RZ,RY) + CNOT por qubit. Alternativa: `basic_entangling` |
| `DIFF_METHOD` | Autodetección: `backprop` (default.qubit) / `parameter-shift` (lightning.*) | Ver sección 2.6 |

### 6.3 Estrategias de Optimización en CPU

| Técnica | Aplicación |
|---------|------------|
| **MKL** | Asegurar que numpy/PyTorch usen MKL (ya incluido en conda) |
| **OMP_NUM_THREADS** | Ajustar hilos de MKL al número de cores físicos |
| **backprop** | ~10× más rápido que parameter-shift para circuitos pequeños |
| **Batch processing** | Procesar múltiples reviews en batch (PyTorch DataLoader) |
| **Pre-computación** | Generar features amplitude encoding una vez, no en cada época |
| **Pickle caching** | Guardar features pre-procesados para evitar re-generación |
| **Single precision** | Usar `torch.float32` (por defecto, explícito) |
| **Garbage collection** | `gc.collect()` entre épocas si hay memory leak |

### 6.4 Early Stopping y Scheduler

**Scheduler dual: CosineAnnealingWarmRestarts (default) o ReduceLROnPlateau**

```python
# Patrón implementado en train_model.py (líneas 146-286)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

# Scheduler dual
if config.scheduler_type == "cosine":
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config.T_0,          # 20 épocas en el primer ciclo
        T_mult=config.T_mult,    # ×2 cada ciclo (20, 40, 80, ...)
        eta_min=config.lr * config.scheduler_factor,  # 1% del LR inicial
    )
else:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min',
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )

best_dev_loss = float('inf')
patience_counter = 0

for epoch in range(config.epochs):
    train_loss, train_acc = train_epoch(model, train_loader, optimizer)
    dev_loss, dev_acc = evaluate(model, dev_loader)
    
    # Cosine no necesita dev_loss; ReduceLROnPlateau sí
    if config.scheduler_type == "cosine":
        scheduler.step()
    else:
        scheduler.step(dev_loss)
    
    if dev_loss < best_dev_loss:
        best_dev_loss = dev_loss
        patience_counter = 0
        torch.save(model.state_dict(), best_model_path)
    else:
        patience_counter += 1
        if patience_counter >= config.patience:
            print(f"Early stopping en época {epoch}")
            break
```

**Justificación de CosineAnnealingWarmRestarts para VQAs:**

El problema de barren plateaus en circuitos cuánticos variacionales profundos hace que `ReduceLROnPlateau` sea contraproducente: cuando el gradiente se anula por la geometría del paisaje de pérdida (no por estar cerca de un mínimo), reducir el LR solo empeora la situación haciendo los pasos aún más pequeños.

`CosineAnnealingWarmRestarts` resetea periódicamente el LR al valor inicial, permitiendo que el optimizador dé "saltos" para escapar de mesetas. La envolvente de los ciclos (T_mult=2) asegura que los ciclos son cada vez más largos, dando más tiempo de refinamiento en etapas tardías.

Ver análisis detallado en sección [2.6](#26-análisis-gpu-y-frameworks-cuánticos).

### 6.5 Near-Identity Initialization

Para mitigar barren plateaus en circuitos profundos (l_kernel ≥ 5):

```python
def _init_near_identity(params, scale=0.01):
    """Inicializa parámetros cerca de la identidad (todos ~0)."""
    with torch.no_grad():
        params.uniform_(-scale, scale)
```

Con `init_scale=0.01`, los parámetros empiezan en [-0.01, 0.01], haciendo que las rotaciones sean casi identidad. Esto evita que el circuito empiece en una región de gradiente nulo.

---

## 7. Datasets

### 7.1 MC Dataset

- **Formato**: 3 ficheros `.txt` (train/dev/test) en `DisCoCirc/datasets/mc/`
- **Línea por línea**: `label texto .` (label 0 o 1, texto en minúsculas, punto final)
- **Estadísticas**: ~130 frases, ~43 por split, 17 palabras únicas, 3-4 palabras/frase
- **Carga**: Copiar a `SASQuaTCh/datasets/mc/` y usar `_parse_mc_file()` adaptado de [`DisCoCirc/generate_circuits.py`](../DisCoCirc/generate_circuits.py#L183)

### 7.2 IMDb Dataset

- **Origen**: HuggingFace `datasets.load_dataset("imdb")`
- **Split**: 25k train + 25k test (sin dev explícito; crear dev 15% de train)
- **Preprocesado**: Limpiar HTML tags, minúsculas, truncar a `MAX_TOKENS_IMDB` tokens
- **Muestreo**: Opción de entrenar con subset (ej. 1000, 5000 muestras) para pruebas rápidas

---

## 8. Entorno Conda (`TFM_2-environment.yml`)

Basado en [`DisCoCirc/TFM-environment.yml`](../DisCoCirc/TFM-environment.yml) pero **simplificado**: sin lambeq, sin discopy, sin depccg, sin maverick. Añadir gensim, nltk, y PennyLane explícito.

```yaml
name: TFM_2
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.10.19
  - pip
  - numpy<2.0
  - scipy
  - matplotlib
  - jupyter
  - ipykernel
  - pytorch=2.2.2
  - cpuonly
  - pip:
    - pennylane>=0.39
    - gensim>=4.3
    - nltk>=3.9
    - datasets>=3.0
    - scikit-learn>=1.4
    - tqdm
    - pytest
```

---

## 9. Configuración de Git

```bash
cd SASQuaTCh/
git init
git add .
git commit -m "Initial commit: SASQuaTCh plan and structure"
```

Archivo `.gitignore`:
```
__pycache__/
*.pyc
.DS_Store
.vscode/
.venv/
results/
circuits/
word2vec/
datasets/imdb/
*.pth
*.pickle
*.log
```

---

## 10. Plan de Implementación (Orden de Tareas)

### 10.1 Tareas completadas

| # | Tarea | Archivo | Estado |
|---|-------|---------|--------|
| 1 | Crear entorno conda `TFM_2` e instalar dependencias | `TFM_2-environment.yml` | ✅ |
| 2 | Inicializar git y `.gitignore` | `SASQuaTCh/` | ✅ |
| 3 | Copiar datasets MC de DisCoCirc | `datasets/mc/` | ✅ |
| 4 | Implementar `config.py` con todas las constantes | `config.py` | ✅ |
| 5 | Implementar `data_utils.py` (carga, tokenización, Word2Vec) | `data_utils.py` | ✅ |
| 6 | Implementar `encoding.py` (amplitude encoding) | `encoding.py` | ✅ |
| 7 | Implementar `ansatz_kernel.py` (StronglyEntanglingLayers) | `ansatz_kernel.py` | ✅ |
| 8 | Implementar `ansatz_perceptron.py` (readout ancilla) | `ansatz_perceptron.py` | ✅ |
| 9 | Implementar `sasquatch_circuit.py` (SASQuaTCh original) | `sasquatch_circuit.py` | ✅ |
| 10 | Implementar `utils.py` (métricas, plotting, logging) | `utils.py` | ✅ |
| 11 | Implementar `train_model.py` (training loop) | `train_model.py` | ✅ |
| 12 | Implementar `main.py` (entry point interactivo) | `main.py` | ✅ |
| 13 | Probar con MC dataset | — | ✅ (82-83% acc) |
| 14 | Probar con IMDb dataset | — | ✅ (60.3% acc, última ejecución) |
| 15 | Multibackend autodetection (GPU→CPU, backprop fallback) | `sasquatch_circuit.py` | ✅ |
| 16 | Quantum FNet: arquitectura sin IQFT | `quantum_fnet.py` | ✅ |
| 17 | CosineAnnealingWarmRestarts + dual scheduler | `train_model.py`, `config.py` | ✅ |
| 18 | Near-identity initialization y defaults optimizados | `train_model.py`, `config.py` | ✅ |
| 19 | Análisis GPU/frameworks documentado | `plan_SASQuaTCh.md` | ✅ |

### 10.2 Próximas iteraciones

| # | Tarea | Prioridad | Notas |
|---|-------|-----------|-------|
| 20 | Probar Quantum FNet con CosineAnnealingWarmRestarts | Alta | Evaluar si los cambios combinados superan 60.3% |
| 21 | Explorar `BasicEntanglerLayers` como kernel | Media | Menos parámetros = menos barren plateau |
| 22 | Probar `v_word2vec=4` con `max_tokens=256` | Media | Más tokens, menos dimensión |
| 23 | Probar `init_scale` más agresivo (0.001) | Baja | Para l_kernel≥7 |
| 24 | Explorar data re-uploading | Baja | Múltiples embeddings intercalados |
| 25 | Migrar a `lightning.gpu` + backprop | Futura | Cuando esté disponible |

---

## 11. Referencias

1. **SASQuaTCh Paper**: "Learning with SASQuaTCh: a Novel Variational Quantum Transformer Architecture with Kernel-Based Self-Attention" (2024) — [`2024 Learning with SASQuaTCh a Novel Variational Quantum Transformer.pdf`](2024%20Learning%20with%20SASQuaTCh%20a%20Novel%20Variational%20Quantum%20Transformer.pdf)
2. **FNet Paper**: "FNet: Mixing Tokens with Fourier Transforms" (arXiv:2105.03824, 2021) — Inspiración para eliminar la IQFT. Demuestra que la transformada inversa de Fourier no es necesaria para arquitecturas transformer.
3. **QSAN Paper**: "Design of a Quantum Self-Attention Neural Network on Quantum Circuits" (2023) — [`../QASN/2023 QSAN Design of a Quantum Self-Attention Neural Network on Quantum Circuits.pdf`](../QASN/2023%20QSAN%20Design%20of%20a%20Quantum%20Self-Attention%20Neural%20Network%20on%20Quantum%20Circuits.pdf)
4. **DisCoCirc Codebase**: [`../DisCoCirc/train_model.py`](../DisCoCirc/train_model.py) y [`../DisCoCirc/generate_circuits.py`](../DisCoCirc/generate_circuits.py) — patrones de entrenamiento y generación de datos
5. **PennyLane Docs**: [PennyLane QML](https://docs.pennylane.ai/)
6. **gensim Word2Vec**: [gensim Word2Vec](https://radimrehurek.com/gensim/models/word2vec.html)
7. **CUDA-Q**: [NVIDIA CUDA-Q](https://developer.nvidia.com/cuda-q) — Único framework con GPU + backprop nativo; evaluado en sección 2.6.
