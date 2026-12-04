```markdown
# Women's Clothing E-Commerce — End-to-End ML, NLP & Streamlit Studio

An end-to-end Machine Learning, Natural Language Processing (NLP), Explainable AI (SHAP), and interactive Streamlit dashboard project built on the **Women's Clothing E-Commerce** dataset (`womens_clothing.csv`, $N = 1,500$) to predict customer recommendations (`recommended_ind`), model spending patterns, analyze review sentiment and topics, and serve interactive predictions locally.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [End-to-End Project Explanation](#end-to-end-project-explanation)
3. [Repository Structure](#repository-structure)
4. [Model Benchmarks & Key Findings](#model-benchmarks--key-findings)
5. [Interactive Dashboard & App Features](#interactive-dashboard--app-features)
6. [Installation & Setup](#installation--setup)
7. [Running the Streamlit Dashboard](#running-the-streamlit-dashboard)
8. [Saved Artifacts & Exported Pipelines](#saved-artifacts--exported-pipelines)

---

## Project Overview

- **Primary Classification Target:** `recommended_ind` (`1` = Recommended, `0` = Not Recommended)
- **Secondary Regression Target:** `yearly_amount_spent` (modeled with polynomial/interaction features, feature selection, and cross-validation)
- **Core Features:**
  - **Tabular & Engineered Features:** `rating`, `age`, `positive_feedback_count`, `department_name`, `division_name`, `high_rating` (`rating >= 4`), `log_feedback` ($\log(1 + \text{positive\_feedback\_count})$), and `rating_x_age` ($\text{rating} \times \text{age}$).
  - **NLP & Text Features:** Domain-cleaned clothing fit cues (`true_to_size`, `runs_small`, `size_down`, `no_stretch`), negation-aware tokens, differential TF-IDF `1-3`-grams with neutral-term filtering, Word2Vec embeddings, LDA topics, and fine-tuned Transformer (`DistilBERT` / `RoBERTa` / `BERT`) sentiment scores.

---

## End-to-End Project Explanation

### 1. Data Cleaning, Preprocessing & Feature Engineering
- **Schema Normalization & Validation:** Column names are standardized to `snake_case`, data types are parsed safely, duplicates are removed, and missing or out-of-range values are handled via imputation (such as KNN/MICE or median/mean/domain fallbacks) and bounding/capping.
- **Leak-Free Pipelines:** Scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, power transforms), one-hot/ordinal encoding, feature selection, and model fitting are placed inside `ColumnTransformer` and `Pipeline` objects so preprocessing occurs strictly inside cross-validation folds.
- **Domain Feature Engineering:** Because `recommended_ind` jumps sharply around ratings of `4` and above, features such as `high_rating` (`rating >= 4`), `log_feedback`, and `rating_x_age` help linear and tree models capture non-linear rating thresholds and age-rating interactions.

### 2. Exploratory Data Analysis, Segmentation & Regression
- **EDA & Customer Segmentation:** Combines univariate and bivariate analysis across ratings, departments, and divisions with correlation analysis, clustering/segmentation (such as Gaussian Mixture Models and age grouping), and review verbosity/sentiment checks.
- **Spending Regression (`yearly_amount_spent`):** Evaluates linear regression with polynomial and interaction terms alongside `SelectKBest` and `RFE` inside `KFold` cross-validation, paired with residual and normal Q-Q diagnostics.

### 3. Classification Modeling, Dimensionality Reduction & SHAP Explainability
- **Multi-Model Benchmarking:** Compares Logistic Regression (`L1`/`L2`), Random Forest, Gradient Boosting, HistGradientBoosting/XGBoost, and Linear/Polynomial SVM using Stratified K-Fold cross-validation across Accuracy, Precision, Recall, F1-score, ROC-AUC, and fit latency.
- **Feature Selection & PCA:** Tests `RFE` and `PCA` inside pipelines to balance predictive accuracy, ROC-AUC, and training speed.
- **Global & Local Interpretability:** Uses SHAP (`TreeExplainer` / `LinearExplainer`) and local probability-shift explanations to show which features drive a recommendation overall and how individual inputs shift a single prediction toward `Recommended (1)` or `Not Recommended (0)`.

### 4. Review NLP, Topic Modeling & Transformer Sentiment
- **Differential N-Grams & LDA:** Extracts sentiment-distinctive `1-3`-grams (`recommended_ind = 1` vs. `0`), filters neutral terms dynamically, and clusters review themes with Latent Dirichlet Allocation (LDA).
- **Transformer Sentiment Analysis:** Supports fine-tuning and real-time inference with pre-trained Transformers (`DistilBERT`, `RoBERTa`, `BERT`) to score custom review text and visualize sentiment trends across star ratings and departments.

---

## Repository Structure

```text
womens_clothing_project/
├── app.py                                   # Streamlit entry point: page config, responsive CSS & sidebar nav
├── train_transformer_sentiment.py           # Fine-tuning script for DistilBERT / RoBERTa / BERT sentiment
├── run_app.bat                              # One-click Windows launcher (.venv setup, deps & Streamlit)
├── run_app.sh                               # One-click macOS / Linux launcher
├── pages/
│   ├── 1_overview_and_eda.py                # Dataset upload, KPIs, fragment filters & Plotly/Altair charts
│   ├── 2_model_benchmarks.py                # 5-fold Stratified CV metrics, heatmap & fold stability curves
│   ├── 3_nlp_and_topics.py                  # Differential TF-IDF 1-3-grams, neutral filter & LDA topics
│   ├── 4_live_scorer.py                     # Multi-model real-time & batch CSV scorer with SHAP/local shifts
│   └── 5_transformer_sentiment.py           # Real-time custom review sentiment & trend charts
├── models/
│   ├── best_recommended_rf_pipeline.joblib  # Exported leak-free inference pipeline
│   └── sentiment_transformer/               # Saved fine-tuned Transformer checkpoint & tokenizer
├── womens_clothing.csv                      # E-commerce dataset (place in project root or data/)
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation
```

---

## Model Benchmarks & Key Findings

5-fold Stratified K-Fold cross-validation results on `recommended_ind`:

| Rank | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Mean Fit Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **SVM (Linear, `C=0.1`)** | 0.9227 | **0.9500** | 0.9499 | 0.9499 | **0.8992** | 0.0859 |
| **2** | **Logistic Regression (`L2, C=1.0`)** | 0.9227 | **0.9500** | 0.9499 | 0.9499 | 0.8817 | **0.0284** |
| **3** | **SVM (Polynomial `deg=3`)** | 0.9207 | 0.9499 | 0.9473 | 0.9485 | 0.8922 | 0.2817 |
| **4** | **Gradient Boosting (Early Stopping)** | 0.9227 | 0.9477 | **0.9525** | **0.9500** | 0.8791 | 0.1139 |
| **5** | **Random Forest (Tuned)** | 0.9227 | 0.9477 | **0.9525** | **0.9500** | 0.8825 | 0.5064 |
| **6** | **HistGradientBoosting / XGBoost Tuned** | 0.9153 | 0.9397 | 0.9516 | 0.9455 | 0.8834 | 0.3219 |

---

## Interactive Dashboard & App Features

- **Cached File Upload & Session Sharing:** Upload `.csv` or `.xlsx` files cached via `@st.cache_data`, stored in `st.session_state["active_df"]`, and shared across pages with safe fallback data.
- **Fragment-Isolated Dynamic Filtering (`@st.fragment`):** Filter charts and review corpora via multi-select dropdowns, range sliders, and search boxes with one-click reset callbacks without full-app reloads.
- **Interactive Visualizations & Tooltips:** Dynamic **Plotly** and **Altair** charts with custom hover tooltips and responsive styling across screen sizes.
- **Multi-Model Prediction, Batch CSV Validation & Explainability:** Switch across models, validate and repair batch CSVs with pre-prediction summary charts, inspect confidence scores and SHAP/local attributions, and analyze custom review text with Transformer sentiment models.

---

## Installation & Setup

1. **Navigate to the project directory:**
   ```bash
   cd womens_clothing_project
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies from `requirements.txt`:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Optional Transformer packages:**
   ```bash
   pip install torch transformers
   ```

---

## Running the Streamlit Dashboard

### Option A: Streamlined Launcher Script

- **Windows (Command Prompt / PowerShell):**
  ```bat
  run_app.bat
  ```
- **macOS / Linux:**
  ```bash
  chmod +x run_app.sh && ./run_app.sh
  ```

### Option B: Direct Streamlit Command

```bash
streamlit run app.py
```

### Dashboard Pages

- **Overview & EDA (`pages/1_overview_and_eda.py`):** File upload, KPI summary cards, fragment-powered filters, and interactive Plotly & Altair visualizations.
- **Model Benchmarks (`pages/2_model_benchmarks.py`):** 5-fold Stratified CV comparison table, composite trade-off ranking, metric/speed heatmap, and fold-by-fold F1 stability curves.
- **NLP & Topics (`pages/3_nlp_and_topics.py`):** Fragment-filtered review explorer, interactive neutral-term filter slider, positive vs. negative TF-IDF `1-3`-gram bar charts, and dynamic LDA topic cluster exploration.
- **Live Predictor (`pages/4_live_scorer.py`):** Multi-model selector, single-customer and validated batch CSV scorer, confidence scores, and SHAP / local feature attribution visuals.
- **Transformer Sentiment (`pages/5_transformer_sentiment.py`):** Real-time custom review sentiment scoring and sentiment trend charts across ratings and departments.

---

## Saved Artifacts & Exported Pipelines

Export your trained scikit-learn pipeline for live scoring in `pages/4_live_scorer.py`:

```python
from pathlib import Path
import joblib

Path("models").mkdir(parents=True, exist_ok=True)
best_rf_pipe.fit(X_lr, y_lr)
joblib.dump(best_rf_pipe, "models/best_recommended_rf_pipeline.joblib")
```

Fine-tune and save a Transformer sentiment model locally for `pages/5_transformer_sentiment.py`:

```bash
python train_transformer_sentiment.py
```

```
