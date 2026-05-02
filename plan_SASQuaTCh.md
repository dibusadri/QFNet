# Plan de Implementación: SASQuaTCh para Clasificación de Sentimiento (MC e IMDb)

## 1. Resumen del Proyecto

Entrenar un modelo cuántico-variacional de lenguaje para clasificación binaria de sentimiento sobre los datasets **MC** (synthetic food/software reviews, ~130 frases) e **IMDb** (movie reviews, ~50k muestras) usando la arquitectura **SASQuaTCh** (arXiv:2403.14753, 2024), adaptada a texto mediante el pipeline de **amplitude encoding + Word2Vec** propuesto en el paper **QSAN** (arXiv:2305.02652, 2023).

---

## 2. Decisiones Arquitectónicas y Técnicas

### 2.1 Librería Cuántica: **PennyLane + PyTorch**

| Aspecto | Decisión | Justificación |
|---------|----------|---------------|
| Librería cuántica | **PennyLane** v0.39+ | Ambos papers (SASQuaTCh, QSAN) usan PennyLane. El código existente (DisCoCirc) ya usa PennyLane vía lambeq. Integración nativa con PyTorch mediante `TorchLayer`. |
| Backend | `default.qubit` (CPU) | Simulación en CPU. Compatible con diferenciación automática vía backpropagation. |
| Diferenciación | `diff_method="backprop"` (intento principal), fallback a `"parameter-shift"` | Backprop es ~10× más rápido que parameter-shift en CPU para circuitos de ~20 qubits. |
| Integración DL | **PyTorch** via `qml.qnn.TorchLayer` | Permite usar AdamW, schedulers, early stopping (mismo patrón que [`DisCoCirc/train_model.py`](../DisCoCirc/train_model.py)). |

### 2.2 Word Embeddings: **Word2Vec CBOW ad-hoc (gensim)**

| Aspecto | Decisión | Justificación |
|---------|----------|---------------|
| Modelo | **CBOW** (Continuous Bag-of-Words) | El paper QSAN usa CBOW para MC. CBOW es más rápido que Skip-gram en corpus pequeños. |
| Dimensión | **V = 4** (fijo) | Seleccionado por el usuario. Coincide con el paper QSAN que usa vectores 4-d. |
| Entrenamiento | **Ad-hoc** (sobre el corpus de cada dataset) | MC tiene solo 17 palabras únicas → ad-hoc es trivial. IMDb tiene ~100k vocabulario → entrenar CBOW sobre el corpus IMDb lleva ~2 min en CPU. |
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

**Estrategia:** Intentar `backprop` primero. Si PennyLane lanza advertencia de que `qml.probs()` fuerza parameter-shift, cambiar explícitamente a parameter-shift. El plan es probar ambos y documentar cuál es más rápido.

### 2.5 Pipeline de Datos

```
Review textual
    → Tokenización (split simple o nltk.word_tokenize)
    → Word2Vec embedding (CBOW, V=4)
    → Concatenación + padding/truncado a max_features = 2^N
    → Normalización L2
    → AmplitudeEncoding → estado |ψ⟩ en N qubits
    → Circuito SASQuaTCh (QFT⊗N → U_kernel(θ) → IQFT⊗N → H[ancilla] → U_p(θ))
    → Medición ancilla → P(|1⟩)
    → BCE Loss + entrenamiento PyTorch
```

---

## 3. Arquitectura del Circuito SASQuaTCh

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
├── sasquatch_circuit.py          # Circuito SASQuaTCh completo + TorchLayer
├── train_model.py                # Pipeline de entrenamiento
├── utils.py                      # Métricas, plotting, logging
├── main.py                       # Punto de entrada con config interactiva
│
├── plan_SASQuaTCh.md             # Este plan
├── TFM_2-environment.yml         # Entorno conda
├── .gitignore
│
├── datasets/
│   ├── mc/                       # MC dataset (3 ficheros .txt copiados de DisCoCirc)
│   └── imdb/                     # IMDb (descargado vía datasets.load_dataset)
│
├── circuits/                     # Circuitos generados (pickle por split)
├── results/                      # Resultados de entrenamiento
│   └── YYYYMMDD_HHMMSS_tag/      # Carpeta por ejecución
│       ├── training_log.json
│       ├── curves.png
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
| `SEED` | 42 | Reproducibilidad |
| `V_WORD2VEC` | 4 | Dimensión embedding (fija) |
| `MAX_TOKENS_MC` | 17 | Suficiente para MC (máx palabras en dataset) |
| `MAX_TOKENS_IMDB` | 100 | Truncar reseñas largas |
| `L_KERNEL` | 3 | Capas del kernel ansatz |
| `LR` | 1e-3 | Learning rate inicial |
| `BATCH_SIZE` | 4-8 | Limitado por simulación cuántica |
| `EPOCHS` | 200 | Con early stopping |
| `PATIENCE` | 20 | Épocas sin mejora para parar |
| `DEV_SPLIT` | 0.15 | Fracción de dev |
| `TEST_SPLIT` | 0.15 | Fracción de test (IMDb tiene split propio) |
| `OPTIMIZER` | AdamW | Mismo que DisCoCirc |
| `SCHEDULER` | ReduceLROnPlateau | factor=0.5, patience=5 |
| `DIFF_METHOD` | "backprop" | Fallback parameter-shift |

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

```python
# Patrón adaptado de DisCoCirc/train_model.py (líneas 322-404)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, verbose=True
)

best_dev_loss = float('inf')
patience_counter = 0

for epoch in range(config.EPOCHS):
    train_loss, train_acc = train_epoch(model, train_loader, optimizer)
    dev_loss, dev_acc = evaluate(model, dev_loader)
    scheduler.step(dev_loss)
    
    if dev_loss < best_dev_loss:
        best_dev_loss = dev_loss
        patience_counter = 0
        torch.save(model.state_dict(), best_model_path)
    else:
        patience_counter += 1
        if patience_counter >= config.PATIENCE:
            print(f"Early stopping en época {epoch}")
            break
```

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

| # | Tarea | Archivo | Depende de |
|---|-------|---------|------------|
| 1 | Crear entorno conda `TFM_2` e instalar dependencias | `TFM_2-environment.yml` | — |
| 2 | Inicializar git y `.gitignore` | `SASQuaTCh/` | — |
| 3 | Copiar datasets MC de DisCoCirc | `datasets/mc/` | — |
| 4 | Implementar `config.py` con todas las constantes | `config.py` | — |
| 5 | Implementar `data_utils.py` (carga, tokenización, Word2Vec) | `data_utils.py` | 4 |
| 6 | Implementar `encoding.py` (amplitude encoding) | `encoding.py` | 4 |
| 7 | Implementar `ansatz_kernel.py` (StronglyEntanglingLayers, solo data qubits, 3 params/qubit/layer) | `ansatz_kernel.py` | 4 |
| 8 | Implementar `ansatz_perceptron.py` (readout ancilla: CRX,RX,CRX,RX por data qubit) | `ansatz_perceptron.py` | 4 |
| 9 | Implementar `sasquatch_circuit.py` (circuito completo: QFT→Kernel→IQFT→H→Perceptron→TorchLayer) | `sasquatch_circuit.py` | 4,6,7,8 |
| 10 | Implementar `utils.py` (métricas, plotting, logging) | `utils.py` | 4 |
| 11 | Implementar `train_model.py` (training loop con early stopping) | `train_model.py` | 4,5,9,10 |
| 12 | Implementar `main.py` (entry point interactivo) | `main.py` | 5,9,11 |
| 13 | Probar con MC dataset | — | 1-12 |
| 14 | Probar con IMDb dataset (subsample) | — | 13 |
| 15 | Ajustar hiperparámetros y documentar resultados | — | 13,14 |

---

## 11. Referencias

1. **SASQuaTCh Paper**: "Learning with SASQuaTCh: a Novel Variational Quantum Transformer Architecture with Kernel-Based Self-Attention" (2024) — [`SASQuaTCh/2024 Learning with SASQuaTCh a Novel Variational Quantum Transformer.pdf`](../SASQuaTCh/2024%20Learning%20with%20SASQuaTCh%20a%20Novel%20Variational%20Quantum%20Transformer.pdf)
2. **QSAN Paper**: "Design of a Quantum Self-Attention Neural Network on Quantum Circuits" (2023) — [`QASN/2023 QSAN Design of a Quantum Self-Attention Neural Network on Quantum Circuits.pdf`](../QASN/2023%20QSAN%20Design%20of%20a%20Quantum%20Self-Attention%20Neural%20Network%20on%20Quantum%20Circuits.pdf)
3. **DisCoCirc Codebase**: [`DisCoCirc/train_model.py`](../DisCoCirc/train_model.py) y [`DisCoCirc/generate_circuits.py`](../DisCoCirc/generate_circuits.py) — patrones de entrenamiento y generación de datos
4. **PennyLane Docs**: [PennyLane QML](https://docs.pennylane.ai/)
5. **gensim Word2Vec**: [gensim Word2Vec](https://radimrehurek.com/gensim/models/word2vec.html)
