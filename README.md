# TraceFlow

## An Explainable Graph Intelligence Platform for Mule Account Detection and Coordinated Financial Fraud Prevention

**TraceFlow** is a graph-based financial fraud detection and investigation platform designed to identify suspicious mule-account activities and coordinated transaction patterns.

It combines transaction graph analysis, machine learning, explainable risk scoring, suspicious-pattern analysis, and interactive graph visualization to help investigators understand potentially suspicious financial activity.

TraceFlow uses **GraphGuard** as its underlying graph-based detection engine.

> **Important:** TraceFlow currently operates on synthetically generated financial transaction data. Its experimental results do not establish performance on real-world banking transactions. Risk scores are decision-support indicators, not proof of criminal activity.

---

## 1. Problem Statement

Financial fraud involving mule accounts often involves multiple accounts connected through coordinated transactions.

A single account may not appear suspicious when examined independently. However, analyzing relationships between accounts and transaction flows can reveal patterns that are difficult to identify through individual transaction analysis.

Traditional rule-based approaches may struggle to identify these coordinated structures, especially when legitimate and suspicious activities share similar transaction characteristics.

TraceFlow addresses this problem by representing financial activity as a transaction graph and combining graph-derived information with machine learning.

### Key Objectives

- Identify potentially suspicious mule accounts.
- Analyze relationships between accounts and transactions.
- Detect coordinated transaction structures.
- Generate explainable account risk scores.
- Present graph evidence to support investigation.
- Evaluate detection performance using controlled synthetic experiments.

---

## 2. Key Features

### Graph-Based Transaction Analysis

- Represents financial transactions as directed graph relationships.
- Preserves multiple transactions between the same pair of accounts.
- Extracts account-level and graph-derived features.
- Analyzes connected transaction structures.

### Synthetic Financial Data Generation

Generates financial transaction datasets containing suspicious and legitimate activity.

The generator includes four mule-account scenarios:

1. Fan-in collection
2. Layering chain
3. Fan-out distribution
4. Circular flow

It also includes legitimate activity patterns and decoy account types to make detection more challenging.

### Machine Learning-Based Detection

Supports multiple detection approaches:

- Logistic Regression
- Random Forest
- LightGBM
- Isolation Forest
- Near-limit rule baseline

### Explainable Risk Scoring

- Produces account-level risk scores.
- Provides model attribution and supporting evidence.
- Identifies relevant transaction and graph patterns.
- Helps investigators understand why an account was flagged.

### Suspicious Graph Investigation

- Supports graph-based investigation of account relationships.
- Provides neighbourhood and transaction information.
- Supports suspicious community analysis.
- Includes an interactive D3-based graph visualization interface.

### Backend API

Provides REST API endpoints for account risk, explanations, graph information, model information, suspicious clusters, and scoring.

---

## 3. Mule Account Scenarios

TraceFlow's synthetic generator supports four suspicious transaction scenarios.

| Scenario | Description |
|---|---|
| Fan-in collection | Multiple accounts send funds towards a collection account. |
| Layering chain | Funds move through multiple intermediary accounts. |
| Fan-out distribution | Funds from a source account are distributed to multiple accounts. |
| Circular flow | Transactions form a circular movement of funds through accounts. |

### Legitimate Activity and Decoys

The generator also includes legitimate patterns such as:

- Group-bill collectors
- Busy legitimate accounts
- Small businesses
- Legitimate dormant accounts
- High-value person-to-merchant transactions

These patterns help test whether the detection pipeline can distinguish suspicious activity from legitimate activity in the generated datasets.

**Note:** These are synthetic scenarios. They are not a complete representation of real financial crime behaviour.

---

## 4. System Architecture

TraceFlow consists of a synthetic data generation layer, graph processing layer, machine learning pipeline, explanation layer, backend API, and frontend investigation interface.

### High-Level Architecture

```text
                 SYNTHETIC DATA GENERATION
                            |
                            v
                 FINANCIAL TRANSACTIONS
                            |
                            v
                   GRAPH CONSTRUCTION
                            |
                            v
                  FEATURE EXTRACTION
                            |
                            v
                   MACHINE LEARNING
                            |
                            v
                   RISK SCORE OUTPUT
                            |
                +-----------+-----------+
                |                       |
                v                       v
          EXPLAINABILITY           GRAPH ANALYSIS
                |                       |
                +-----------+-----------+
                            |
                            v
                      FASTAPI BACKEND
                            |
                            v
                  INVESTIGATION FRONTEND
                            |
                            v
                  INTERACTIVE GRAPH VIEW
```

### Data Flow

1. Synthetic financial transactions are generated.
2. Transactions are represented using graph structures.
3. Account-level and graph-derived features are extracted.
4. Machine learning models analyze the extracted features.
5. Account-level risk scores are produced.
6. Explanation components provide supporting evidence.
7. The backend exposes the results through REST APIs.
8. The frontend presents information for investigation.

---

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Backend development and machine learning |
| NumPy | Numerical computation |
| Pandas | Data processing |
| SciPy | Scientific computation |
| NetworkX | Transaction graph construction and analysis |
| Scikit-learn | Machine learning algorithms and evaluation |
| LightGBM | Gradient boosting-based detection |
| FastAPI | REST API development |
| Uvicorn | API server |
| PyYAML | Configuration management |
| Neo4j | Graph database integration |
| D3.js | Interactive graph visualization |
| TypeScript | Frontend development |
| Vite | Frontend development and production bundling |
| Vitest | Frontend testing |
| Docker | Container configuration |
| Pytest | Backend testing |

---

## 6. Machine Learning Pipeline

TraceFlow uses a shared feature extraction pipeline for model training, evaluation, and inference.

### Detection Models

| Model | Purpose |
|---|---|
| Logistic Regression | Linear classification baseline |
| Random Forest | Tree-based classification |
| LightGBM | Gradient boosting classification |
| Isolation Forest | Unsupervised anomaly detection |
| Near-limit rule | Rule-based baseline |

### Feature Engineering

The system uses account-level and graph-derived features.

- **Account-level features:** Represent characteristics of individual accounts and their transaction activity.
- **Graph-derived features:** Represent structural information obtained from relationships and transaction connections in the graph.

These features are used to represent account behaviour and structural information from the transaction network.

The operational feature pipeline is designed to avoid using ground-truth labels as model input.

### Model Evaluation

The project uses separate training, validation, and testing stages.

- **Training:** Fits candidate models.
- **Validation:** Supports model selection and threshold selection.
- **Testing:** Evaluates the selected configuration on held-out data.

The held-out evaluation protocol separates the test labels from the model-selection process until the selection is frozen.

---

## 7. Experimental Design

TraceFlow includes an original benchmark experiment, a separate scenario-level held-out experiment, and a temporal-snapshot experiment.

### 7.1 Original Benchmark

The original benchmark uses multiple synthetic transaction scenarios.

Its `test_unseen` split is **partially unseen**, because some scenarios present in that split also appear in training and validation.

Therefore, the original benchmark must not be interpreted as a fully unseen-scenario generalization experiment.

### 7.2 Held-Out Scenario Experiment

A separate experiment was introduced to evaluate transfer to two synthetic scenarios that are excluded from training and validation.

| Split | Scenarios |
|---|---|
| Train | fan_in_collection, fan_out_distribution |
| Validation | fan_in_collection, fan_out_distribution |
| Test Seen | fan_in_collection, fan_out_distribution |
| Test Held-Out | layering_chain, circular_flow |

The experiment uses three replicates:

- Seed 42
- Seed 1042
- Seed 2042

All four splits use the same base generator configuration, while ring structures and transaction patterns follow each scenario's own logic.

The splits use separate seed offsets and account-ID prefixes. Automated tests verify that account IDs do not overlap between the four splits or with the original benchmark graphs, and verify that the seed values and prefixes are distinct.

### 7.3 Evaluation Protocol

The held-out experiment follows these principles:

1. Train candidate models using training data.
2. Use validation data for model and feature-set selection.
3. Select the decision threshold using validation data.
4. Freeze the selected configuration.
5. Reveal the sealed test labels only after selection is frozen.
6. Evaluate the frozen configuration on the seen and held-out test sets.

The test sets are not used for model selection or threshold tuning.

### 7.4 Temporal-Snapshot Experiment

TraceFlow also includes a separate temporal experiment.

The experiment uses three temporal snapshots:

1. **T1:** Model training.
2. **T2:** Validation and threshold selection.
3. **T3:** Final testing.

The experiment focuses on scoring newly emerging mule accounts.

The default script configuration uses:

- Seeds: 77, 78, 79
- Dataset duration: 150 days
- Customers: 2,000
- Merchants: 125
- Landlords: 40
- Rings: 20

The temporal experiment saves its output to `results/temporal.json` by default.

This is a separate experimental workflow from the scenario-level held-out experiment.

---

## 8. Experimental Results

The following results are from the three-replicate synthetic held-out scenario experiment.

### 8.1 LightGBM Account + Graph Results

The following table reports mean values and standard deviations across the three replicates.

| Metric | Test Seen | Test Held-Out |
|---|---:|---:|
| PR-AUC | 0.654 +/- 0.068 | 0.709 +/- 0.090 |
| ROC-AUC | 0.924 +/- 0.019 | 0.936 +/- 0.044 |
| Precision | 0.795 +/- 0.033 | 0.727 +/- 0.025 |
| Recall | 0.456 +/- 0.115 | 0.590 +/- 0.086 |
| F1 Score | 0.572 +/- 0.082 | 0.649 +/- 0.060 |

### 8.2 Held-Out Scenario Results

| Scenario | PR-AUC | Recall |
|---|---:|---:|
| Circular Flow | 0.782 +/- 0.044 | 0.735 +/- 0.062 |
| Layering Chain | 0.521 +/- 0.163 | 0.470 +/- 0.150 |

### 8.3 Interpretation

In these three synthetic replicates, the held-out test results were not lower than the seen-test results for the reported LightGBM configuration.

However, this does not establish that there is no generalization penalty.

The experiment has a limited number of replicates and positive samples. Performance also varies between the two held-out scenarios.

In particular, the layering-chain results are weaker than the circular-flow results.

These results should be interpreted as evidence from a controlled synthetic experiment, not as proof of real-world banking fraud detection performance.

### 8.4 Experiment Output Files

The project stores experiment outputs and reports in the `results/` directory.

Important files include:

- `results/RESULTS.md`
- `results/MOTIF_STATS.md`
- `results/baselines_seed42.json`
- `results/baselines_seed1042.json`
- `results/baselines_seed2042.json`
- `results/heldout_seed42.json`
- `results/heldout_seed1042.json`
- `results/heldout_seed2042.json`
- `results/local_recheck_heldout.json`
- `results/temporal.json`

Some output files are generated by running the corresponding experiment scripts. Their presence depends on which experiments have been executed.

---

## 9. Project Structure

The following is the main source and documentation structure. Generated files, virtual environments, caches, and local backup files are excluded.

```text
TraceFlow-Phase4/
|
|-- backend/
|   `-- graphguard/
|       |-- api/
|       |-- explain/
|       |-- generator/
|       |-- graph/
|       |-- ml/
|       `-- store/
|
|-- config/
|-- data/
|
|-- docs/
|   `-- EXPERIMENTAL_DESIGN.md
|
|-- frontend/
|   |-- bench/
|   |-- src/
|   |   `-- graph/
|   |-- tests/
|   |-- index.html
|   |-- package.json
|   |-- package-lock.json
|   |-- tsconfig.json
|   `-- vitest.config.ts
|
|-- models/
|
|-- results/
|   |-- baselines_seed42.json
|   |-- baselines_seed1042.json
|   |-- baselines_seed2042.json
|   |-- heldout_seed42.json
|   |-- heldout_seed1042.json
|   |-- heldout_seed2042.json
|   |-- local_recheck_heldout.json
|   |-- temporal.json
|   |-- MOTIF_STATS.md
|   `-- RESULTS.md
|
|-- scripts/
|   |-- generate_dataset.py
|   |-- init_neo4j.py
|   |-- motif_stats.py
|   |-- preflight.py
|   |-- run_baselines.py
|   |-- run_heldout.py
|   |-- run_temporal.py
|   |-- summarize_results.py
|   `-- train_model.py
|
|-- tests/
|-- .dockerignore
|-- .env.example
|-- .gitignore
|-- docker-compose.yml
|-- Dockerfile
|-- pytest.ini
|-- requirements.txt
|-- requirements.lock.txt
`-- README.md
```

---

## 10. Installation and Setup

### Prerequisites

Install the following:

- Python 3.12
- Node.js and npm
- Git
- Docker Desktop (optional, for Neo4j)

### Step 1: Obtain the Repository

Clone the repository after it has been published to GitHub:

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd TraceFlow-Phase4
```

Alternatively, if you already have the project downloaded, open the project folder in PowerShell.

### Step 2: Create a Python Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Backend Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Create the Environment File

If `.env` does not already exist, create it from the example file:

```powershell
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
```

This preserves an existing `.env` file and avoids overwriting local configuration.

Configure the required environment variables locally using `.env.example` as a reference.

**Never publish `.env` or expose credentials in the repository.**

### Step 5: Run Preflight Checks

```powershell
python scripts/preflight.py
```

This checks the Python environment, required packages, configuration, demo dataset, model bundle, and environment file.

### Step 6: Install Frontend Dependencies

```powershell
cd frontend
npm ci
```

Return to the project root:

```powershell
cd ..
```

`npm ci` requires a compatible `package-lock.json`.

---

## 11. Dataset Generation

The synthetic dataset generator can be used to create financial transaction data for experiments.

From the project root:

```powershell
python scripts/generate_dataset.py
```

The generated data is used by the graph construction, feature extraction, and model pipeline.

**Important:** Dataset generation may replace existing generated demo data. Back up any data you need to retain before running the generator.

Use the script's supported arguments and configuration when changing dataset generation settings.

---

## 12. Model Training and Experiments

### 12.1 Train the Default Model

Run:

```powershell
python scripts/train_model.py
```

This executes the configured training workflow and saves the resulting model output.

**Note:** The original benchmark's `test_unseen` split is partially unseen. It must not be interpreted as a fully unseen-scenario evaluation.

### 12.2 Run Baseline Experiments

Run:

```powershell
python scripts/run_baselines.py
```

The default configuration uses:

- Seeds: 42, 1042, 2042
- Number of customers: 2,000
- Output file: `results/baselines.json`

To specify different seeds or an output file:

```powershell
python scripts/run_baselines.py --seeds 42 1042 2042 --out results/baselines.json
```

### 12.3 Run Temporal Experiments

Run:

```powershell
python scripts/run_temporal.py
```

The temporal experiment uses three snapshots:

1. T1: Training
2. T2: Validation and threshold selection
3. T3: Final testing

It focuses on scoring newly emerging mule accounts.

Default configuration:

- Seeds: 77, 78, 79
- Dataset duration: 150 days
- Output file: `results/temporal.json`

To specify different seeds:

```powershell
python scripts/run_temporal.py --seeds 77 78 79
```

### 12.4 Run the Held-Out Scenario Experiment

Run:

```powershell
python scripts/run_heldout.py
```

The held-out experiment evaluates the selected configuration on seen and held-out synthetic scenarios.

Its protocol keeps test labels sealed until model and threshold selection are frozen.

### 12.5 Summarize Results

Run:

```powershell
python scripts/summarize_results.py
```

This generates the consolidated report:

`results/RESULTS.md`

**Important:** This script regenerates and overwrites `results/RESULTS.md`. Preserve a copy if you need to retain an earlier report.

### 12.6 Generate Motif Statistics

Run:

```powershell
python scripts/motif_stats.py
```

This produces descriptive motif statistics.

**Important:** Motif parameters were adjusted after examining hit rates on the same synthetic dataset. These statistics are descriptive and should not be treated as an independent evaluation of detection performance.

---

## 13. Running the Backend API

From the project root, activate the virtual environment and run:

```powershell
$env:PYTHONPATH = "backend"
uvicorn graphguard.api.main:create_app --factory --reload
```

The API uses the configured demo dataset and model directory by default.

When the server starts successfully, the API documentation is available at:

`http://127.0.0.1:8000/docs`

Keep the terminal running while using the API. Stop the server with `Ctrl + C`.

---

## 14. API Endpoints

The backend exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health check |
| GET | `/graph/backend` | Graph backend information |
| GET | `/graph/stats` | Graph statistics |
| GET | `/graph/neighbourhood/{account_id}` | Account neighbourhood |
| GET | `/graph/transactions/{account_id}` | Account transactions |
| GET | `/graph/paths` | Graph path information |
| GET | `/model` | Model information |
| GET | `/accounts/{account_id}/risk` | Account risk information |
| GET | `/accounts/{account_id}/explanation` | Account explanation |
| GET | `/clusters/suspicious` | Suspicious cluster information |
| POST | `/score` | Score supplied data |

The API's risk scores are uncalibrated model scores. They must not be interpreted as calibrated probabilities of criminal activity.

---

## 15. Running the Frontend

Open a new PowerShell terminal.

From the project root:

```powershell
cd frontend
npm run dev
```

Vite starts the frontend development server.

Open the local URL printed in the terminal.

### Frontend Verification

Run frontend tests:

```powershell
npm test
```

Run TypeScript type checking:

```powershell
npm run typecheck
```

Create the production build:

```powershell
npm run build
```

Run the graph layout benchmark:

```powershell
npm run bench:layout
```

---

## 16. Neo4j Setup and Data Initialization

TraceFlow supports Neo4j as a graph database backend and includes a Docker Compose configuration.

### Step 1: Start Neo4j

From the project root:

```powershell
docker compose up -d
```

### Step 2: Configure the Connection

Configure the required Neo4j connection details in `.env`, using `.env.example` as a reference.

Do not publish credentials or sensitive environment variables.

### Step 3: Initialize the Graph Database

Run:

```powershell
python scripts/init_neo4j.py
```

The initialization script:

1. Loads the saved dataset from `data/demo` by default.
2. Attempts to connect to Neo4j.
3. Checks whether Neo4j is the active graph backend.
4. Detects communities in the transaction data.
5. Initializes the graph schema.
6. Ingests accounts and transactions.
7. Verifies the number of nodes and edges against the loaded dataset.

If Neo4j is unreachable, the script exits without ingesting data.

### Optional Arguments

Use a different dataset directory:

```powershell
python scripts/init_neo4j.py --data data/demo
```

Clear the existing graph before initializing and ingesting:

```powershell
python scripts/init_neo4j.py --clear
```

**Warning:** The `--clear` option removes existing graph data. Use it only when you intentionally want to replace the current graph contents.

### Step 4: Verify Initialization

A successful initialization should display:

- Neo4j backend status
- Ingestion information
- Graph node and edge counts
- `OK` after the count verification succeeds

Starting the Docker container alone does not establish that database ingestion has succeeded.

---

## 17. Running Backend Tests

From the project root:

```powershell
python -m pytest -q
```

The test suite covers areas including:

- Synthetic data generation
- Graph construction
- Multi-transaction graph handling
- Feature extraction
- Temporal constraints
- Data leakage checks
- Machine learning workflows
- Held-out scenario evaluation
- Model bundle handling
- Explainability
- API behaviour
- Data store operations

### Frontend Tests

From the frontend directory:

```powershell
npm test
```

Additional verification:

```powershell
npm run typecheck
npm run build
```

### Previously Verified Test Results

The following results were obtained during project verification:

| Verification | Result |
|---|---|
| Backend test suite | 144 passed, 1 skipped |
| Focused held-out tests | 19 passed |
| Frontend tests | 15 passed |
| Frontend TypeScript type checking | Passed |
| Frontend production build | Passed |
| Three-replicate held-out experiment | Completed |

These are previously recorded verification results. They should not be interpreted as a guarantee that every environment or future code version will produce identical results.

---

## 18. Responsible Use

TraceFlow is an experimental research and development project.

Its results are based on synthetic financial transaction data. Synthetic transaction patterns cannot fully represent the complexity, diversity, and changing behaviour of real financial networks.

A high risk score does not prove that an account is involved in fraud.

The platform should not be used to automatically block accounts, accuse individuals, or make consequential financial decisions without appropriate independent investigation, validation, and human oversight.

---

## 19. Current Limitations

The following limitations should be considered when interpreting the project:

- The experiments use synthetic data rather than real banking transaction datasets.
- The original benchmark's `test_unseen` split is only partially unseen.
- The separate held-out experiment covers two unseen synthetic scenarios and only three replicates.
- The results do not establish real-world generalization.
- Performance varies across synthetic mule-account scenarios.
- Model scores are not calibrated probabilities.
- No external Elliptic, IEEE-CIS, PaySim, or NPCI dataset benchmark is claimed.
- No full neural graph-learning model such as GraphSAGE, GCN, or GAT is claimed.
- Neo4j and browser-level frontend behaviour require separate live verification.
- The platform is not presented as a production-ready banking fraud prevention system.

---

## 20. Future Improvements

Potential future research and development directions include:

- Evaluation using suitable real-world financial transaction datasets.
- More diverse and realistic synthetic fraud behaviours.
- Further investigation of weak-performing held-out scenarios.
- Calibration of model scores.
- Evaluation of graph neural network approaches.
- Further temporal experiments across additional datasets, scenarios, and time windows.
- Improved investigator workflows and visualization.
- Additional security, authentication, monitoring, and deployment hardening.

These are future directions and should not be interpreted as already implemented features.

---

## 21. Project Identity

**Project Name:** TraceFlow

**Full Title:** An Explainable Graph Intelligence Platform for Mule Account Detection and Coordinated Financial Fraud Prevention

**Underlying Detection Engine:** GraphGuard

**Tagline:**

> Understand the Network. Detect the Pattern. Trace the Flow.

---

## 22. Disclaimer

TraceFlow is intended for educational, research, and experimental purposes.

The project does not provide financial, legal, or law-enforcement determinations. Its synthetic evaluation results should not be treated as evidence of effectiveness in real banking environments.

All risk indicators require independent verification and appropriate human judgment.

---

**TraceFlow - Understand the Network. Detect the Pattern. Trace the Flow.**