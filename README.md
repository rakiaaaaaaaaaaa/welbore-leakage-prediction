# ENERGY // RISK — Machine Learning Framework for Wellbore Leakage Prediction

<p align="center">
  <strong>An end-to-end machine learning framework for predicting wellbore leakage occurrence, timing, and severity using Alberta Energy Regulator (AER) data.</strong>
  <br/>
  Integrating feature engineering, temporal representation learning, gradient boosting, explainable AI, and web-based decision support.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine_Learning-XGBoost-green" />
  <img src="https://img.shields.io/badge/Deep_Learning-LSTM%20%7C%20Transformer-purple" />
  <img src="https://img.shields.io/badge/Explainable_AI-SHAP-orange" />
  <img src="https://img.shields.io/badge/Backend-Django%20%7C%20Flask-teal" />
  <img src="https://img.shields.io/badge/Database-SQLite-lightgrey" />
</p>

---

## 📌 Overview

**ENERGY // RISK** is a machine learning-based decision-support system developed to investigate and predict wellbore leakage in Alberta's oil and gas sector.

The project focuses on two important well-integrity phenomena:

- **Surface Casing Vent Flow (SCVF):** The flow of gas or fluids through the surface casing annulus to the surface.
- **Gas Migration (GM):** The movement of gas outside the well casing through surrounding geological formations or wellbore pathways.

Traditional well-integrity monitoring relies on regulatory testing, pressure measurements, field inspections, and specialized engineering assessments. Applying the same testing intensity to every well across a large well population is resource-intensive.

This project explores how historical regulatory records and machine learning can support risk-based well prioritization.

The proposed framework combines static well characteristics, including geometry and cementing information, with historical operational activities to investigate three complementary prediction problems:

1. **Occurrence:** Is the well likely to experience leakage?
2. **Timing:** When is leakage expected to occur?
3. **Severity:** Given that leakage occurs, what flow rate can be expected?

The selected models are incorporated into a web application that allows users to submit well data, examine predictions, explore influential features, and export results.

### 🎯 Project Objectives

- Construct a directive-aware dataset from Alberta Energy Regulator records.
- Integrate static well characteristics and historical operational information.
- Engineer physically meaningful features related to casing, cementing, geography, and well operations.
- Investigate learned and engineered representations of operational histories.
- Compare classical machine learning, gradient boosting, and deep learning architectures.
- Formulate leakage occurrence, timing, and severity as distinct predictive tasks.
- Apply SHAP to investigate the factors influencing model predictions.
- Develop a web-based interface for accessible prediction and decision support.

---

# 📊 1. Dataset Overview

## Data Source

The research uses well and operational records from the **Alberta Energy Regulator (AER)**, the regulatory authority responsible for maintaining well-related records in Alberta, Canada.

The original dataset contains multiple event records per well. Therefore, an individual row represents a reported well event rather than necessarily a unique well.

### Dataset Statistics

| Characteristic | Value |
|---|---:|
| Raw event records | 510,469 |
| Raw features | 75 |
| Distinct wells | 408,864 |
| Average records per well | 1.249 |
| Reported leakage rate | 7.21% |
| Records after row-level cleaning | 510,397 |

The data contain five major information families.

### Information Schema

```mermaid
flowchart TD
    A["AER Regulatory Dataset<br/>510,469 rows × 75 columns"]

    A --> B["Administrative & Temporal"]
    A --> C["Well Construction"]
    A --> D["Operational History"]
    A --> E["Spatial Information"]
    A --> F["Response Variables"]

    B --> B1["UWI, licence,<br/>dates, well age"]
    C --> C1["Casing geometry,<br/>cementing, dimensions"]
    D --> D1["Operations, depths,<br/>status changes"]
    E --> E1["Latitude, longitude,<br/>UTM coordinates"]
    F --> F1["Leakage occurrence,<br/>timing, flow rate"]
```

### Raw Data Schema

| Information family | Example variables | Purpose |
|---|---|---|
| Administrative | `License`, `UWI`, `well_status_id` | Well identification and status |
| Temporal | `spud_date`, `event_date`, `age_days`, `anchor_time` | Temporal alignment and well age |
| Operational | `op_hist_tokens`, `op_hist_ages_days` | Historical operational activity |
| Geometry | `Total_Depth_(m)`, casing depths | Well geometry |
| Cementing | `surface_cement_amount_m3_equiv` | Cementing characteristics |
| Spatial | UTM coordinates, latitude, longitude | Geographic and trajectory features |
| Targets | `leakage_exist`, `time_to_leak`, `inferred_flow_rate` | Prediction objectives |

---

# 🧠 2. Research Framework: Three Prediction Tasks

The framework decomposes wellbore leakage prediction into three related but statistically distinct problems.

```mermaid
flowchart TD
    A["Well Characteristics<br/>+ Operational History"]

    A --> Q1["Q1 — Occurrence"]
    A --> Q2["Q2 — Timing"]
    A --> Q3["Q3 — Severity"]

    Q1 --> O1["Binary Classification"]
    Q2 --> O2["Survival Analysis"]
    Q3 --> O3["Conditional Regression"]

    O1 --> R1["Leakage Probability"]
    O2 --> R2["Time-to-Event Estimate"]
    O3 --> R3["Expected Flow Rate (m³/day)"]

    R1 --> FINAL["Risk Assessment<br/>and Decision Support"]
    R2 --> FINAL
    R3 --> FINAL
```

## Q1 — Leakage Occurrence

**Research question:** Is the well likely to experience leakage?

A binary classification problem designed to estimate the probability of a reported leakage event.

- Target: `leakage_exist`
- Problem type: Binary classification
- Main challenge: Severe class imbalance.
- Positive-class prevalence in the original event records: 7.21%.
- Primary evaluation metric: AUPRC.
- Secondary metric: AUROC.

The objective is to identify wells with higher predicted leakage risk despite the relatively rare positive class.

## Q2 — Leakage Timing

**Research question:** When is the well expected to experience leakage?

A time-to-event problem investigated using survival analysis.

- Target: `time_to_leak`
- Problem type: Survival analysis.
- Main challenge: Incomplete follow-up and right-censored observations.
- Primary evaluation metric: Concordance Index (C-index).
- Secondary metric: Integrated Brier Score (IBS).

Survival analysis was investigated because observations without a recorded leakage event should not automatically be interpreted as exact event times.

## Q3 — Leakage Severity

**Research question:** Given that leakage occurs, what level of leakage can be expected?

A regression problem designed to estimate leakage flow rate conditionally on leakage occurrence.

- Target: `inferred_flow_rate`
- Problem type: Conditional regression.
- Main challenge: Zero-inflation and highly skewed flow-rate measurements.
- Primary evaluation metric: R².
- Secondary metrics: RMSE and MAE.
- Output unit: m³/day.

The conditional formulation separates leakage occurrence from the magnitude of the observed leakage.

---

# 🏗️ 3. Overall Machine Learning Architecture

The framework consists of four principal stages:

1. Data preprocessing and feature engineering.
2. Static and dynamic representation construction.
3. Task-specific predictive modeling.
4. Explainability and prediction delivery.

```mermaid
flowchart TB
    A["Raw AER Records"]

    subgraph P["1. Data Preparation"]
        B["Data Cleaning"]
        C["Temporal Alignment"]
        D["Feature Engineering"]
        E["Feature Selection"]
    end

    subgraph R["2. Representation Learning"]
        F["Static Features<br/>129 dimensions"]
        G["Operational History"]

        G --> H["Engineered Descriptors<br/>15 features"]
        G --> I["LSTM Encoder"]
        G --> J["Transformer Encoder"]
    end

    subgraph M["3. Predictive Modeling"]
        K["Q1: Classification"]
        L["Q2: Survival Analysis"]
        N["Q3: Regression"]
    end

    subgraph X["4. Explainability"]
        O["SHAP Analysis"]
        Q["Global Feature Importance"]
        S["Local Prediction Explanations"]
    end

    A --> B --> C --> D --> E
    E --> F
    E --> G
    F --> K
    F --> L
    F --> N
    H --> K
    H --> L
    H --> N
    I --> K
    I --> L
    I --> N
    J --> K
    J --> L
    J --> N

    K --> O
    L --> O
    N --> O
    O --> Q
    O --> S
```

---

# ⚙️ 4. Data Preprocessing and Feature Engineering

The preprocessing stage transforms heterogeneous regulatory records into model-ready features.

## 4.1 Data Cleaning

The cleaning procedure addresses four categories of data defects:

| Data issue | Observations | Treatment |
|---|---:|---|
| Duplicate `(UWI, event_date)` pairs | 54 | Removed |
| Negative `age_days` | 18 | Removed |
| Physically inconsistent casing depths | 12 | Invalid fields set to missing |
| Positive leakage flag with zero recorded flow | Retained | Kept for Q1 and Q2; excluded from Q3 |
| Different leakage labels across events of the same well | Present | Retained as separate event-level observations |

After row-level removals, the dataset contains **510,397 event records**.

The cleaning process preserves unusual but potentially meaningful observations instead of indiscriminately removing them.

## 4.2 Feature Engineering

The feature-construction stage generates 163 candidate variables, including identifiers.

These features are organized into four thematic blocks.

```mermaid
flowchart TD
    A["Raw Well Attributes"]

    A --> B["Cement Physics"]
    A --> C["Geography"]
    A --> D["Construction Era"]
    A --> E["Operational Activity"]

    B --> B1["Annular Cement Thickness<br/>per casing string"]
    C --> C1["Horizontal Displacement"]
    D --> D1["Spud Decade"]
    E --> E1["Operation Counts<br/>Complexity and Status Changes"]

    B1 --> F["Engineered Feature Set"]
    C1 --> F
    D1 --> F
    E1 --> F
```

### Main Engineered Features

| Feature group | Examples | Purpose |
|---|---|---|
| Cement physics | Cement sheath thickness | Represent sealing characteristics |
| Geography | Horizontal displacement | Capture well trajectory |
| Construction era | Spud decade | Represent historical construction differences |
| Operational history | Operation counts and complexity | Summarize historical activities |
| Status trajectory | Number of unique statuses and changes | Represent changes in operational status |

### Cement Thickness

Cement sheath thickness is estimated from cement volume and casing geometry.

The annular-cylinder approximation is:

\[
r_{\mathrm{outer}} =
\sqrt{\frac{V}{\pi L}+r_{\mathrm{OD}}^2}
\]

\[
t_{\mathrm{cement}} =
(r_{\mathrm{outer}}-r_{\mathrm{OD}})\times 1000
\]

Where:

- \(V\): Cemented volume in m³.
- \(L\): Cemented interval length in metres.
- \(r_{\mathrm{OD}}\): Outer casing radius in metres.
- \(t_{\mathrm{cement}}\): Estimated cement sheath thickness in millimetres.

The calculation is applied independently to the five casing strings.

### Horizontal Displacement

Well deviation is represented through the horizontal displacement between surface and bottom-hole locations:

\[
d=\sqrt{(\Delta E)^2+(\Delta N)^2}
\]

Where \(\Delta E\) and \(\Delta N\) represent differences in UTM Easting and Northing.

## 4.3 Missing Data Treatment

Missingness is analyzed at the casing-string and feature levels.

A major challenge is structural missingness: some wells do not contain certain casing configurations.

Instead of automatically replacing missing measurements with arbitrary values, the preprocessing approach:

- Retains missing values as NaN.
- Adds explicit missingness indicators.
- Preserves information about well configuration.

## 4.4 Feature Selection

The feature selection procedure reduces the candidate set through three stages:

```mermaid
flowchart LR
    A["163 Candidate<br/>Features"]
    B["Identifier Removal"]
    C["Correlation Pruning<br/>|ρ| ≥ 0.95"]
    D["VIF Pruning<br/>VIF ≥ 10"]
    E["129 Static<br/>Features"]
    F["+ 15 Operational<br/>Descriptors"]
    G["144-D Final<br/>Engineered Representation"]

    A --> B --> C --> D --> E --> F --> G
```

| Stage | Features |
|---|---:|
| Candidate engineered features | 163 |
| After correlation pruning | 150 |
| After VIF pruning | 129 |
| Engineered operational-history descriptors | 15 |
| Final tabular representation | **144** |

Identifiers are removed to reduce the risk of well-specific memorization.

---

# 🔬 5. Static and Dynamic Representation Learning

One of the main methodological contributions is the comparison between explicit operational-history feature engineering and learned temporal representations.

The dataset contains two fundamentally different types of information:

- **Static information:** Well geometry, cementing, geography, and construction characteristics.
- **Dynamic information:** Ordered operational events and changes in well status.

## 5.1 Engineered Representation

The final tabular representation contains:

\[
X_{\mathrm{engineered}} =
[X_{\mathrm{static}},X_{\mathrm{operational}}]
\]

\[
144 = 129 + 15
\]

Where:

- 129 dimensions describe static well characteristics.
- 15 dimensions summarize operational history.

### The 15 Operational-History Features

| Feature | Description |
|---|---|
| `n_operations` | Total number of recorded operations |
| `n_op_acid` | Number of acid operations |
| `n_op_perf` | Number of perforation operations |
| `n_op_squeeze` | Number of squeeze operations |
| `n_op_frac` | Number of fracturing operations |
| `n_op_plug_packer` | Number of plug/packer operations |
| `n_unique_op_types` | Number of distinct operation types |
| `max_repeat_count` | Maximum repetition of an operation type |
| `total_perf_shots` | Total perforation shots |
| `op_timespan_days` | Time span covered by the operational history |
| `last_op_age_days` | Age of the most recent operation |
| `op_depth_range_m` | Range of operational depths |
| `op_hist_n_unique_well_statuses` | Number of distinct well statuses |
| `op_hist_n_status_changes` | Number of changes in well status |
| `op_hist_last_status_id` | Most recent recorded well status |

## 5.2 Sequential Representation

The neural approach processes operational history as a variable-length sequence.

Each timestep contains eight attributes:

| Attribute | Type | Description |
|---|---|---|
| Operation identifier | Categorical | Operation identity |
| Operation type | Categorical | Type of activity |
| Elapsed time | Numerical | Operation age relative to the anchor date |
| Upper depth | Numerical | Upper operation interval |
| Lower depth | Numerical | Lower operation interval |
| Shots per metre | Numerical | Perforation intensity |
| Formation | Categorical | Geological formation information |
| Well status | Categorical | Status at the operation timestep |

The sequence is represented as:

\[
X_{\mathrm{sequence}}\in\mathbb{R}^{\ell\times 8}
\]

Where:

\[
1\leq \ell\leq 64
\]

The maximum sequence length is 64 timesteps, with padding masks used to prevent padded positions from contributing to the learned representation.

## 5.3 LSTM Encoder

The LSTM architecture captures sequential dependencies between operational events.

- Two-layer unidirectional LSTM.
- Hidden dimension: 64.
- Additive attention over the encoded timesteps.
- Fixed-size output: 64-dimensional sequence embedding.

## 5.4 Transformer Encoder

The Transformer architecture models relationships between operational events through self-attention.

- Two Transformer layers.
- Model dimension: 64.
- Eight attention heads.
- Sinusoidal positional encoding.
- Mean pooling over valid timesteps.
- Fixed-size output: 64-dimensional sequence embedding.

## 5.5 Static-Dynamic Fusion

For the neural configurations, the static and sequence encoders produce separate embeddings.

```mermaid
flowchart TD
    A["129 Static Features"] --> B["MLP Encoder"]
    B --> C["64-D Static Embedding"]

    D["Operational History<br/>Up to 64 × 8"] --> E["LSTM / Transformer"]
    E --> F["64-D Sequence Embedding"]

    C --> G["Concatenation"]
    F --> G

    G --> H["128-D Joint Embedding"]

    H --> I["Neural Prediction Head"]
    H --> J["Gradient Boosting Head"]

    I --> K["Q1 / Q2 / Q3"]
    J --> K
```

The static encoder follows:

\[
129\rightarrow128\rightarrow64
\]

The two 64-dimensional representations are concatenated:

\[
64+64=128
\]

The resulting 128-dimensional embedding is supplied to either a neural prediction head or a gradient-boosting model.

---

# 🧪 6. Experimental Design

The experimental study compares four configurations across the three prediction tasks.

| Configuration | Representation | Prediction head |
|---|---|---|
| E — Engineered | 144-D static + operational features | Classical ML and gradient boosting |
| A — LSTM | 128-D learned embedding | Neural prediction head |
| B — Transformer | 128-D learned embedding | Neural prediction head |
| C — Hybrid | 128-D learned embedding | Gradient boosting |

A total of 39 configurations were investigated:

- 14 for Q1.
- 9 for Q2.
- 16 for Q3.

### Experimental Protocol

The experimental design uses licence-level grouping to reduce information leakage between related well records.

```mermaid
flowchart TD
    A["Complete Dataset"]
    B["Licence-Level Split"]
    C["80% Development Set"]
    D["20% Untouched Test Set"]

    E["5-Fold GroupKFold"]
    F["Outer Training Fold"]
    G["Outer Validation Fold"]

    H["Nested 3-Fold Group CV"]
    I["Optuna Hyperparameter Search<br/>10 trials per model class"]

    J["Refit Selected Configuration"]
    K["Out-of-Fold Predictions"]
    L["Final Test Evaluation"]

    A --> B
    B --> C
    B --> D
    C --> E
    E --> F
    E --> G
    F --> H --> I
    I --> J
    J --> K
    K --> L
    D --> L
```

### Main Experimental Components

| Component | Configuration |
|---|---|
| Data partitioning | 80/20 licence-level split |
| Outer validation | 5-fold GroupKFold |
| Inner validation | 3-fold grouped cross-validation |
| Hyperparameter optimization | Optuna |
| Optimization trials | 10 per model class |
| Prediction evaluation | Out-of-fold predictions |
| Explainability | SHAP |

### Evaluation Metrics

| Research Task | Primary Metric | Additional Metric |
|---|---|---|
| Q1 — Occurrence | AUPRC | AUROC |
| Q2 — Timing | C-index | Integrated Brier Score |
| Q3 — Severity | R² | RMSE, MAE |

The metrics are selected according to the statistical characteristics of each prediction problem.

---

# 📈 7. Experimental Results — Historical Thesis Results

The original thesis reports the following selected configurations.

**Important:** These are historical, pre-validity-audit experimental results. They are retained here to document the research development and model-selection process, not as verified estimates of prospective predictive performance.

## Selected Model Comparison

| Task | Selected model | Representation | Originally reported metric |
|---|---|---|---:|
| Q1 — Occurrence | XGBoost | Engineered 144-D | AUPRC: 0.7886 |
| Q2 — Timing | XGBoost Survival | Engineered 144-D | C-index: 0.8125 |
| Q3 — Severity | LightGBM | Engineered 144-D | R²: 0.7379 |

### Q1 — Occurrence

The original experiment selected XGBoost based on AUPRC.

| Model | AUPRC | AUROC |
|---|---:|---:|
| Logistic Regression | 0.5055 | 0.9349 |
| Decision Tree | 0.6554 | 0.9638 |
| Random Forest | 0.7529 | 0.9811 |
| HistGradientBoosting | 0.7690 | 0.9819 |
| XGBoost | 0.7886 | 0.9831 |
| LightGBM | 0.7835 | 0.9830 |
| CatBoost | 0.7743 | 0.9822 |

### Q2 — Timing

The original experiment selected XGBoost Survival.

| Model | C-index | IBS |
|---|---:|---:|
| Cox Proportional Hazards | 0.6918 | 0.1764 |
| Weibull AFT | 0.7046 | 0.1719 |
| Random Survival Forest | 0.6635 | 0.1938 |
| Gradient Boosting Survival | 0.7864 | 0.1326 |
| XGBoost Survival | 0.8125 | 0.1218 |

### Q3 — Severity

The original experiment selected LightGBM.

| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| Ridge | 0.5011 | 0.606 | 0.560 |
| Decision Tree | 0.5143 | 0.697 | 0.552 |
| Random Forest | 0.4755 | 0.524 | 0.495 |
| HistGradientBoosting | 0.5629 | 0.661 | 0.523 |
| XGBoost | 0.7186 | 0.493 | 0.320 |
| LightGBM | 0.7379 | 0.313 | 0.205 |

### Operational History Ablation

The original Q1 ablation investigated the contribution of the 15 engineered operational-history features.

| Feature configuration | Dimensions | Reported AUPRC |
|---|---:|---:|
| Static + operational descriptors | 144 | 0.7652 |
| Static features only | 129 | 0.3694 |

This experiment motivated further investigation into the contribution of operational history.

---

# 🔍 8. Explainable AI with SHAP

Explainability is an important component of the framework because well-integrity predictions should be interpretable in terms of relevant well characteristics and operational information.

The project uses SHAP (SHapley Additive exPlanations) to investigate the contribution of individual features to model predictions.

### Explainability Workflow

```mermaid
flowchart TD
    A["Selected Predictive Model"]
    B["Well Feature Vector"]
    C["SHAP Value Computation"]

    D["Global Explanation"]
    E["Local Explanation"]

    F["Feature Importance Ranking"]
    G["Individual Feature Contributions"]

    H["Interpretable Prediction Results"]

    A --> C
    B --> C
    C --> D
    C --> E
    D --> F
    E --> G
    F --> H
    G --> H
```

### Investigated Influential Features

The original SHAP analysis identified several relevant feature groups:

| Feature | Interpretation |
|---|---|
| Conductor cement thickness | Cementing and sealing characteristics |
| Horizontal displacement | Well trajectory |
| Operational status changes | Historical well activity |
| Spud decade | Construction period |
| Well age | Well lifecycle |

Other influential factors included operational history and location in the severity analysis.

SHAP supports two complementary forms of interpretation:

- **Global explainability:** Identifies features that contribute most across a population of predictions.
- **Local explainability:** Explains the feature contributions associated with an individual prediction.

---

# 🌐 9. ENERGY // RISK Web Application

The research models are incorporated into a web-based application called **ENERGY // RISK**.

The application separates user-facing functionality from machine-learning inference.

## 9.1 System Architecture

The implemented system contains three principal layers.

```mermaid
flowchart TB
    U["User"]

    subgraph CLIENT["Client Layer"]
        B["Web Browser"]
        UI["HTML / CSS / JavaScript"]
    end

    subgraph DJANGO["Django Web Server"]
        AUTH["Authentication"]
        DASH["Dashboard & Overview"]
        UPLOAD["CSV Upload"]
        RESULTS["Results Presentation"]
        DB[("SQLite3")]
    end

    subgraph FLASK["Flask Prediction Service"]
        API["REST API"]
        PRE["Preprocessing"]
        MODELS["Prediction Models"]
        EXPLAIN["Feature Importance"]
    end

    U --> B
    B --> UI
    UI --> AUTH
    AUTH <--> DB
    AUTH --> DASH
    DASH --> UPLOAD
    UPLOAD --> API
    API --> PRE
    PRE --> MODELS
    MODELS --> EXPLAIN
    EXPLAIN --> RESULTS
    RESULTS --> B
```

### Responsibilities

| Component | Responsibility |
|---|---|
| Browser | User interaction and visualization |
| Django | Routing, authentication, sessions, dashboards, CSV uploads, and result presentation |
| SQLite3 | User account and session-related persistence |
| Flask | Prediction API and preprocessing |
| ML Models | Q1, Q2, and Q3 inference |
| Flask-CORS | Communication between Django and Flask |

The two backend services communicate through HTTP requests using JSON.

## 9.2 Prediction Workflow

```mermaid
sequenceDiagram
    actor User
    participant Browser
    participant Django
    participant Flask
    participant Models

    User->>Browser: Log in
    Browser->>Django: Authentication request
    Django-->>Browser: Dashboard

    User->>Browser: Upload CSV
    Browser->>Django: Submit well data

    Django->>Django: Validate CSV
    Django->>Flask: HTTP JSON request

    Flask->>Flask: Preprocess input
    Flask->>Models: Generate predictions

    Models-->>Flask: Q1, Q2, Q3 outputs
    Flask->>Flask: Prepare feature importance
    Flask-->>Django: JSON response

    Django-->>Browser: Render results
    Browser-->>User: Display predictions
```

## 9.3 Main Application Features

- User registration and authentication.
- Public informational pages about well integrity and the Alberta energy context.
- CSV upload with client-side validation.
- Batch prediction through the Flask API.
- Separate Q1, Q2, and Q3 result presentation.
- Feature-importance visualization.
- Recommended-action panel.
- Browser-based PDF report export.

---

# 🗂️ 10. Input and Output Schemas

The following schemas are based on the technical appendix of the thesis.

An important distinction is that the research dataset contains a 144-dimensional engineered representation, while Appendix A.4 documents a simplified CSV preprocessing interface for the demonstration service. These should not be treated as interchangeable input specifications.

## 10.1 Demonstration CSV Input Schema

The Flask service documents the following input fields:

| CSV Column | Type | Preprocessing |
|---|---|---|
| `depth_m` | Numeric | Normalized using a 5,000 m reference depth |
| `pressure_mpa` | Numeric | Normalized using a 60 MPa reference pressure |
| `temperature_c` | Numeric | Converted to numeric |
| `well_age_years` | Numeric | Normalized using a 15-year reference lifecycle |
| `sealing_quality` | Categorical | Mapped to a numerical score |
| `casing_type` | Categorical | Read by the service |
| `operational_status` | Categorical | Read by the service |
| `location` | Categorical | Read by the service |

The documented sealing-quality mapping is:

```python
sealing_quality_mapping = {
    "excellent": 0.8,
    "good": 0.6,
    "fair": 0.4,
    "poor": 0.2
}
```

An unrecognized value receives a default score of 0.5.

The appendix notes that `casing_type`, `operational_status`, and `location` are read by the service but are not yet incorporated into the demonstration scoring functions.

## 10.2 API Response Schema

The documented `/api/predict-batch` endpoint returns a JSON object containing predictions, feature importance, and model information.

### Example Response

```json
{
  "results": [
    {
      "well_name": "Alberta-North-001",
      "q1_probability": 0.725,
      "q1_label": "HIGH_RISK",
      "q2_days": 245,
      "q3_severity": 3.85,
      "confidence": 0.873
    }
  ],
  "feature_importance": {
    "well_age_years": 0.114,
    "pressure_mpa": 0.121,
    "sealing_quality": 0.189,
    "depth_m": 0.167,
    "temperature_c": 0.139
  },
  "total_wells": 1,
  "models": {
    "q1": "XGBoost",
    "q2": "XGBoost Survival",
    "q3": "LightGBM"
  }
}
```

*The values above reproduce the illustrative response structure documented in the thesis; they are not a benchmark result or a validated real-well prediction.*

### Response Field Explanation

| Field | Type | Description |
|---|---|---|
| `well_name` | String | Well identifier or display name |
| `q1_probability` | Float | Leakage occurrence score |
| `q1_label` | String | Risk category |
| `q2_days` | Numeric | Timing estimate in days |
| `q3_severity` | Float | Estimated leakage flow rate |
| `confidence` | Float | Demonstration confidence indicator |
| `feature_importance` | Object | Feature contribution or importance values |
| `total_wells` | Integer | Number of processed wells |
| `models` | Object | Model names associated with each task |

**Implementation note:** The simplified service input and response contract documented in Appendix A.4 should be verified against the actual deployed model artifacts before claiming that it reproduces the complete research inference pipeline.

---

# 🔌 11. API Endpoints

The thesis documents the following Flask endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/predict-batch` | POST | Process well records and return predictions |
| `/api/explain` | As implemented | Provide feature-explanation functionality |

The Django application manages user-facing functionality and communicates with the Flask prediction service.

---

# 🛠️ 12. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Programming Language | Python | Data processing, modeling, backend |
| Data Manipulation | Pandas, NumPy | Cleaning and numerical computation |
| Machine Learning | Scikit-learn | Classical ML and preprocessing |
| Gradient Boosting | XGBoost | Leakage occurrence and survival modeling |
| Gradient Boosting | LightGBM | Leakage severity modeling |
| Survival Analysis | XGBoost Survival | Time-to-event prediction |
| Deep Learning | PyTorch | Neural representation experiments |
| Sequence Modeling | LSTM | Operational-history encoding |
| Sequence Modeling | Transformer | Temporal representation learning |
| Hyperparameter Optimization | Optuna | Model tuning |
| Explainable AI | SHAP | Feature attribution |
| Frontend Framework | Django | Authentication and web application |
| Prediction Backend | Flask | Model-serving API |
| API Communication | Flask-CORS | Cross-origin communication |
| Frontend Styling | Tailwind CSS | Responsive interface |
| Database | SQLite3 | User account and session persistence |
| Report Export | Browser Print | PDF report generation |

---

# 🖥️ 13. Application Screenshots

The application includes public information pages, authentication, a prediction dashboard, CSV upload, and prediction results.

Add screenshots from the actual application to the repository using the following suggested organization.

### Landing Page

![ENERGY RISK landing page](docs/images/landing-page.png)

### User Dashboard

![ENERGY RISK dashboard](docs/images/dashboard.png)

### CSV Upload

![CSV upload interface](docs/images/csv-upload.png)

### Prediction Results

![Prediction results and feature importance](docs/images/prediction-results.png)

### PDF Report

![Prediction report](docs/images/pdf-report.png)

*The image paths above are suggested repository asset locations. Replace them with screenshots from the actual application.*

---

# 📁 14. Project Organization

The thesis describes the logical separation of the application into Django, Flask, data-processing, and machine-learning components.

A repository could organize these responsibilities as follows; adapt the structure to the actual source code.

```text
energy-risk/
│
├── frontend/
│   ├── authentication/
│   ├── overview/
│   ├── predictions/
│   ├── templates/
│   └── static/
│
├── prediction_service/
│   ├── api/
│   ├── preprocessing/
│   ├── models/
│   └── explainability/
│
├── machine_learning/
│   ├── data_preprocessing/
│   ├── feature_engineering/
│   ├── representation_learning/
│   ├── experiments/
│   ├── evaluation/
│   └── shap_analysis/
│
├── artifacts/
│   ├── q1/
│   ├── q2/
│   └── q3/
│
├── data/
│   └── README.md
│
├── docs/
│   └── images/
│
├── requirements.txt
└── README.md
```

This is a proposed documentation structure, not a verified listing of the original repository.

---

# ⚠️ 15. Experimental Validity, Limitations and Research Status

Predicting leakage from regulatory records presents methodological challenges that must be distinguished from ordinary model-performance optimization.

The thesis identifies several limitations:

- Proxy negatives cannot be fully verified using public regulatory records alone.
- Administrative timestamps may differ from the physical onset of leakage.
- Flow-rate measurements are highly variable and heavy-tailed.
- Testing records represent only a subset of the total well population.
- Construction information is missing for many casing configurations.
- Historical observations may contain label noise.

In addition, a subsequent validity review identified target-leakage concerns in the original experimental pipeline:

1. **Q1:** `high_flow_observed` introduced information related to the leakage outcome into the occurrence prediction features.
2. **Q2:** The original timing experiment requires reinterpretation because its target was derived from age at observed leakage rather than a fully validated prospective survival target.
3. **Q3:** The original severity metrics require a target-safe rerun before being presented as valid predictive performance.

Consequently, the metrics in Section 7 are retained only as historical experimental results.

They should not be interpreted as validated prospective model performance.

### Recommended Research Improvements

| Area | Proposed Improvement |
|---|---|
| Target construction | Rebuild targets using strictly prediction-time-available information |
| Leakage prevention | Conduct automated target-leakage and feature-availability audits |
| Q1 | Re-evaluate occurrence prediction with target-safe features |
| Q2 | Reconstruct survival time and censoring definitions using valid observation windows |
| Q3 | Re-evaluate severity with a leakage-free conditional target |
| Validation | Introduce temporal and licence-level external validation |
| Calibration | Evaluate probability calibration and uncertainty |
| Explainability | Recompute SHAP using validated models |
| Deployment | Ensure consistency between research preprocessing and serving preprocessing |
| Evaluation | Test on independently validated field observations |

The intended application is a research demonstrator and decision-support prototype, not a replacement for regulatory testing or professional well-integrity assessments.

---

# 🔮 16. Future Research Directions

Several directions could extend this framework:

- **Uncertainty Quantification:** Estimate prediction uncertainty, especially for time-to-event and heavy-tailed severity outputs.
- **Temporal Modeling:** Explore more robust event-history representations and time-aware sequence architectures.
- **Advanced Feature Engineering:** Investigate additional cementing, construction, and operational descriptors.
- **Domain Adaptation:** Examine generalization across geographical regions and regulatory datasets.
- **Model Calibration:** Improve the reliability of predicted leakage probabilities.
- **External Validation:** Evaluate models against independently verified field measurements.
- **Decision Optimization:** Develop risk-based well-prioritization strategies under inspection-resource constraints.
- **Production Deployment:** Introduce model monitoring, versioning, and reproducible inference pipelines.

---

# 📚 17. Scientific References

The research draws on literature related to wellbore integrity, gas migration, leakage prediction, survival analysis, and explainable machine learning.

Selected references:

1. Lackey, G., & Rajaram, H. (2019). *Modeling gas migration, sustained casing pressure, and surface casing vent flow in onshore oil and gas wells.* Water Resources Research.
2. Bachu, S. (2017). *Analysis of gas leakage occurrence along wells in Alberta, Canada, from a GHG perspective.*
3. Rezvandehy, M., & Mayer, B. (2023). *Machine learning approaches for the prediction of serious fluid leakage from hydrocarbon wells.* Data-Centric Engineering.
4. Cox, D. R. (1972). *Regression models and life-tables.* Journal of the Royal Statistical Society.
5. Ishwaran, H., et al. (2008). *Random Survival Forests.* The Annals of Applied Statistics.
6. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.*
7. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.*
8. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.*

---

# ⚠️ Disclaimer

ENERGY // RISK is an experimental machine learning research project.

Predictions are based on historical regulatory data and are subject to data quality, modeling, and validation limitations.

The system does not replace physical well-integrity testing, regulatory inspections, or professional engineering assessments. Predictions should not be used as the sole basis for operational or safety-critical decisions.

---

<p align="center">
  <strong>ENERGY // RISK</strong>
  <br/>
  <em>Machine Learning for Well Integrity, Risk Assessment, and Decision Support.</em>
</p>
