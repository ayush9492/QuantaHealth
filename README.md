# QuantaHealth

> Hybrid quantum-classical machine learning for drug-drug interaction severity prediction.

A research prototype that benchmarks a variational quantum circuit (PennyLane, 8 qubits) against classical baselines for predicting whether a drug pair has a **Major**, **Moderate**, or **Minor** interaction. Built end-to-end with MLflow experiment tracking, DVC data versioning, a FastAPI prediction service, and a Streamlit dashboard.

> ⚠️ **Research prototype. Not a medical device. Not clinically validated. Do not use for actual prescribing or clinical decisions.**

---

## Headline result

The classical baseline outperformed the quantum hybrid by a wide margin. The dimensionality bottleneck imposed by the 8-qubit quantum circuit which requires PCA-compressing 1024-bit molecular fingerprints down to 8 features was the binding constraint on hybrid performance, not the model's expressiveness.

| Model | Input features | Test macro-F1 | Test accuracy |
|---|---|---|---|
| Classical MLP (PCA-8) | 8 PCA components | 0.299 | 43.6% |
| **Hybrid quantum-classical** | **8 PCA components** | **0.291** | **33.1%** |
| **Classical MLP (full)** | **1024 fingerprint bits** | **0.457** | **65.8%** |

The hybrid did not provide meaningful uplift over the matched classical baseline (0.291 vs 0.299 on identical 8-dim PCA inputs within noise). Scaling the dataset 3× improved the classical full-feature model by +17% F1 while the hybrid stayed flat (+0.7%) demonstrating that the dimensionality reduction step required by the 8-qubit circuit is the binding constraint.

---

## Architecture

```
   Drug A name + Drug B name
        │
        ▼
   PubChem REST API           ── SMILES strings
        │
        ▼
   RDKit Morgan fingerprints  ── 1024-bit binary vector
        │
        ▼
   ┌──────────────────────────────────────────┐
   │  Classical path:                         │
   │     full 1024-dim → 3-layer MLP          │
   │                                          │
   │  Hybrid path:                            │
   │     StandardScaler → PCA-8               │
   │       → Variational quantum circuit      │
   │         (PennyLane, 8 qubits, 3 layers)  │
   │       → Classical head (MLP)             │
   └──────────────────────────────────────────┘
        │
        ▼
   Severity: Major | Moderate | Minor
```

The quantum circuit uses Y-rotation angle embedding (`qml.AngleEmbedding`) followed by three layers of `qml.BasicEntanglerLayers` (parameterised RX rotations + CNOT chain). Pauli-Z expectation values from each qubit feed the classical head.

---

## Stack

- **ML:** PyTorch · PennyLane · scikit-learn
- **Cheminformatics:** RDKit · Morgan/ECFP4 fingerprints
- **Data:** [DDInter 2.0](https://ddinter.scbdd.com) (drug-interaction labels) · PubChem PUG REST (SMILES)
- **MLOps:** MLflow (model registry, experiment tracking, SQLite backend) · DVC
- **Serving:** FastAPI · Uvicorn · Pydantic v2
- **Dashboard:** Streamlit · Plotly
- **Infrastructure:** Docker · Docker Compose

---

## Dataset

DDInter 2.0, all 8 ATC class CSVs combined:

| ATC class | Description |
|---|---|
| A | Alimentary tract and metabolism |
| B | Blood and blood forming organs |
| D | Dermatologicals |
| H | Systemic hormonal preparations |
| L | Antineoplastic and immunomodulating |
| P | Antiparasitic |
| R | Respiratory |
| V | Various |

**After preprocessing:**

| | Count |
|---|---|
| Unique drug pairs (deduplicated) | 160,235 |
| Pairs after dropping "Unknown" severity | ~130,000 |
| Pairs after dropping missing SMILES | ~120,000 |
| Unique drugs | ~3,500 |

**Class distribution (after Unknown filter):**

| Severity | Count | Proportion |
|---|---|---|
| Moderate | 96,675 | 74% |
| Major | 26,914 | 21% |
| Minor | 6,833 | 5% |

**Critical methodology note:** Train/val/test splits are made at the **drug level**, not the pair level. Every drug appears in exactly one split. Pairs that straddle splits are dropped. This prevents the common leakage failure mode where a model memorises a drug's fingerprint by seeing it paired with different partners in train and test.

---

## Per-class results (full-classical model on all 8 CSVs)

```
              precision   recall  f1-score   support
   Major         0.41      0.31      0.35       555
   Minor         0.23      0.25      0.24        75
   Moderate      0.75      0.81      0.78      1491
   ─────────────────────────────────────────────────
   accuracy                          0.66      2121
   macro avg     0.46      0.46      0.46      2121
   weighted avg  0.64      0.66      0.65      2121
```

The model has genuine skill on Moderate (F1 = 0.78), modest skill on Major (F1 = 0.35), and weak skill on Minor (F1 = 0.24). Class imbalance is the dominant remaining limitation: Minor has only 75 test samples and 6,833 training samples versus 96,675 for Moderate.

---

## Setup

### Prerequisites

- Windows 10/11, macOS, or Linux
- Miniforge (https://github.com/conda-forge/miniforge) needed because RDKit installs reliably from conda-forge but is painful via pure pip on Windows

### Install

```powershell
# Create env with RDKit from conda-forge
mamba create -n quantahealth python=3.11 rdkit -c conda-forge -y
mamba activate quantahealth

# Install Python deps
pip install -r requirements.txt

# Verify
python -c "from rdkit import Chem; import pennylane as qml; import torch; print('OK')"
```

### Data

Download all 8 CSVs from https://ddinter.scbdd.com/download/ into `data/raw/`, then merge:

```cmd
python -c "import pandas as pd, glob; files = glob.glob('data/raw/ddinter_downloads_code_*.csv'); df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True); df.drop_duplicates(subset=['Drug_A','Drug_B'], inplace=True); df.to_csv('data/raw/ddinter.csv', index=False); print(f'{len(df)} pairs')"
```

---

## Quickstart

```cmd
# 1. Data preparation (DDInter → SMILES → fingerprints → split)
python -m src.data.prepare

# 2. Train classical baseline (full 1024-dim fingerprints)
python -m src.models.train --model classical

# 3. Train quantum-classical hybrid
python -m src.models.train --model hybrid

# 4. MLflow UI (separate terminal)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 5. API (separate terminal)
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# 6. Dashboard (separate terminal)
streamlit run src/dashboard/app.py
```

Then open:
- http://localhost:5000 - MLflow experiment tracking
- http://localhost:8000/docs - FastAPI Swagger
- http://localhost:8501 - Streamlit pharmacist dashboard

The dashboard has two views: a single-prediction pharmacist interface and an admin A/B comparison that runs both models side-by-side.

---

## API

`POST /predict`

```json
{
  "drug_a": "Aspirin",
  "drug_b": "Warfarin"
}
```

Optional header: `X-Model-Variant: classical | hybrid` (defaults to classical).

Response:

```json
{
  "drug_a": "Aspirin",
  "drug_b": "Warfarin",
  "severity": "Major",
  "confidence": 0.62,
  "probabilities": {"Major": 0.62, "Moderate": 0.31, "Minor": 0.07},
  "model_used": "classical",
  "inference_ms": 2.3
}
```

---

## Project structure

```
quantahealth/
├── configs/config.yaml        # All hyperparameters
├── data/
│   ├── raw/                   # DDInter CSVs, PubChem cache
│   └── processed/             # Featurised dataset (dataset.pkl)
├── src/
│   ├── data/
│   │   ├── download.py        # DDInter fetcher with stub fallback
│   │   ├── pubchem.py         # PubChem REST client + JSON cache
│   │   ├── featurize.py       # SMILES → Morgan fingerprints (RDKit)
│   │   └── prepare.py         # End-to-end prep + drug-level split
│   ├── models/
│   │   ├── classical.py       # 3-layer MLP
│   │   ├── hybrid.py          # PennyLane variational circuit + MLP head
│   │   └── train.py           # Unified training loop + MLflow logging
│   ├── api/
│   │   ├── schemas.py         # Pydantic request/response models
│   │   ├── service.py         # Inference service
│   │   └── main.py            # FastAPI app
│   └── dashboard/
│       └── app.py             # Streamlit pharmacist + admin views
├── tests/                     # Pytest unit tests (drug-level split invariant, etc.)
├── Dockerfile                 # Conda-forge base for reliable RDKit
├── docker-compose.yml         # API + dashboard + MLflow server
└── requirements.txt
```

---

## Discussion

### What worked

- **End-to-end pipeline** runs reliably from raw DDInter download through to a deployed REST API and dashboard, with intermediate artifacts versioned via MLflow and DVC.
- **Drug-level splitting** prevented the common failure mode where pair-level random splits leak drug-specific patterns between train and test.
- **Class-weighted cross-entropy** partially mitigated the severe class imbalance (74:21:5 Moderate:Major:Minor).
- **MLflow registry** with two model variants enables A/B routing via a single header (`X-Model-Variant: classical|hybrid`), making the experimental comparison visible to anyone hitting the API.

### What didn't

- **The quantum hybrid did not beat the classical baseline.** On matched 8-dim PCA inputs, the hybrid scored F1 = 0.291 vs classical 0.299 within statistical noise. The "quantum advantage" hypothesis was not supported.
- **Minor class performance remains weak** (F1 = 0.24). With only 6,833 training samples and 75 test samples, this is a data scarcity problem that more sophisticated loss functions cannot fully solve.
- **Inference latency is dominated by PubChem API calls** (~250 ms) rather than model forward passes (~2-100 ms). Production deployment would need a local SMILES cache or DrugBank mirror.

### Why the hybrid failed

A variational quantum circuit on 8 qubits can only ingest 8 features. To use Morgan fingerprints (1024 bits, ~17% of which are non-zero on average) as input, the pipeline must compress them via PCA to 8 components, retaining only **17.6% of the variance**. The classical model can use the full 1024-bit representation; the hybrid cannot.

This was confirmed by the data-scaling experiment: tripling the dataset improved the full-fingerprint classical model by +17% F1, while the hybrid stayed flat. **The bottleneck is the input representation, not the model.**

### What would fix this

In rough order of expected impact:

1. **Drop the 3-class problem in favour of binary severe vs non-severe.** The Major/Moderate/Minor boundary is clinically fuzzy and labels in DDInter reflect that ambiguity. A binary severe (Major) vs non-severe (Moderate + Minor) classifier on this data should achieve F1 ~0.75-0.85 useful for clinical screening.

2. **Class-balanced sampling or focal loss** to reduce the model's bias toward predicting the majority class.

3. **Graph neural networks** over molecular structure instead of Morgan fingerprints. Captures 3D chemistry that fixed-radius substructure hashing loses. Would also reduce the dimensionality problem since GNN embeddings can be smaller than 1024 while retaining more signal.

4. **Quantum kernels** that operate on classical feature vectors directly rather than requiring angle-embedded inputs. Would let the quantum component see the full 1024-dim fingerprint without PCA.

5. **DrugBank Premium** (academic license) for richer interaction annotations, mechanism descriptions, and additional features beyond severity labels.

---

## Reproducing the results

All experiments are deterministic given the same DDInter snapshot. Random seeds are fixed in `configs/config.yaml` (`random_state: 42`). MLflow runs are stored in `mlflow.db` (SQLite); inspect with `mlflow ui`. The processed dataset (`data/processed/dataset.pkl`) is the exact input fed to every model variant.

Training runtimes on a 6-core laptop CPU:
- Classical (1024-dim, 30 epochs): ~3 minutes
- Hybrid (8-qubit simulator, 15 epochs): ~12 minutes

---

## License

MIT - see [LICENSE](LICENSE).

This software is a research prototype. The authors disclaim all liability for any clinical or medical use.

---

## Citation

```
Bharatiya, A. (2026). QuantaHealth: a hybrid quantum-classical drug interaction classifier. 
GitHub: https://github.com/ayush9492/quantahealth
```