# Blood Glucose Forecasting with Hormones, Stress & Daily Rhythms

[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-14%20Passed-success?style=flat-square)](tests/)
[![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-orange?style=flat-square)](https://xgboost.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13.0-red?style=flat-square)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Status-Active%20ML%20Research-blueviolet?style=flat-square)](#whats-next-research-roadmap)

## Overview & Research Goal

Most blood sugar forecasting models only look at **past glucose readings**. In Type 1 Diabetes (T1D), glucose levels are also strongly influenced by **menstrual cycle phases**, **stress**, and **time of day**.

This **machine learning research project** tests whether adding those signals helps models predict blood glucose **30, 60, and 120 minutes ahead** more accurately than using glucose history alone.

* **Initial Study Cohort:** Conducted first on the author's personal longitudinal dataset (Type 1 Diabetic since age 6; currently age 20, 14 years with T1D).

---

## How the Pipeline Works

```text
  1. Input Signals              2. Clean & Split               3. Train & Compare Models
┌───────────────────────┐    ┌──────────────────────────┐    ┌──────────────────────────────┐
│ • CGM Glucose (5-min) │    │ • No guessed/fake points │    │ • Persistence Baseline       │
│ • Menstrual Cycle Log │ ─▶ │ • Never crosses sensor   │ ─▶ │ • Ridge Regression           │
│ • Stress Event Log    │    │   disconnect gaps        │    │ • XGBoost (Done)             │
│ • Smartwatch HR / HRV │    │ • Strict time-ordered    │    │ • PyTorch LSTM (Next)        │
└───────────────────────┘    │   train / val / test     │    │ • Temporal Fusion Transformer│
                             └──────────────────────────┘    └──────────────────────────────┘
```

---

## What Is Done

1. **Data Pipeline ([`src/build_datasets.py`](src/build_datasets.py)):** Parsed raw health exports into 5 clean CSV tables (CGM glucose, cycle events, stress events, smartwatch HR/HRV, and aligned features) with zero synthetic data imputation. All personal data and plots stay local and ignored via [`.gitignore`](.gitignore).
2. **Exploratory Analysis ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)):** Mapped 24-hour daily rhythms, menstrual cycle phases, and annotated stress periods against CGM trends.
3. **Leakage-Safe ML Infrastructure (`src/forecasting/` & `tests/`):**
   * Built 60-, 120-, and 360-minute lookback sequence generation ([`sequence_builder.py`](src/forecasting/sequence_builder.py)) isolated from sensor gaps.
   * Split data chronologically across natural sensor gaps (**Train 72.1% → Val 15.1% → Test 12.8%**) with training-only scaling.
   * Verified with **14 passing unit tests** (`tests/`).
4. **Baselines, XGBoost & Feature Ablation ([`notebooks/02_baseline_lstm.ipynb`](notebooks/02_baseline_lstm.ipynb)):**

| Horizon | Best Model | Best Features | Test MAE | Clinical Accuracy (±20%) | vs. Baseline |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **30 min** | **XGBoost** | Glucose history | **14.06 mg/dL** | **90.85%** | **−17.2% error** |
| **60 min** | **XGBoost** | **Glucose + Time + Cycle** | **24.09 mg/dL** | **74.79%** | **−18.8% error** |
| **120 min** | **XGBoost** | **Glucose + Time of Day** | **37.28 mg/dL** | **57.87%** | **−22.3% error** |

**Key Takeaway:** Recent glucose momentum drives 30-minute forecasts, **menstrual cycle features improve 60-minute forecasts**, and **time-of-day features drive 120-minute forecasts**.

---

## What's Next (Research Roadmap)

1. **PyTorch LSTM ([`notebooks/02_baseline_lstm.ipynb`](notebooks/02_baseline_lstm.ipynb)) — *Next Step*:** Train sequence neural networks on the same splits to test if they beat XGBoost's errors (`14.06` / `24.09` / `37.28 mg/dL`).
2. **Temporal Fusion Transformer ([`notebooks/03_tft_model.ipynb`](notebooks/03_tft_model.ipynb)):** Train an attention-based time-series transformer and inspect feature importance weights across cycle, stress, and glucose history.
3. **Uncertainty & Safety Evaluation:** Add quantile prediction intervals and Clarke Error Grid Analysis.
4. **Research Write-Up:** Summarize methodology and ablation findings for publication.

---

## Project Structure

```text
bg-forecasting/
├── data/
│   ├── raw/                        # [Private / Ignored] Raw health exports
│   └── processed/                  # [Private / Ignored] Cleaned CSV tables
├── models/
│   ├── metadata.json               # [Tracked] Model metrics & feature config
│   ├── xgboost_h*.json             # [Tracked] Trained XGBoost models (30m, 60m, 120m)
│   └── *.pkl                       # [Private / Ignored] Scalers & Ridge weights
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory analysis (daily, cycle, stress)
│   ├── 02_baseline_lstm.ipynb      # Baselines, XGBoost ablation & upcoming LSTM
│   └── 03_tft_model.ipynb          # Upcoming Temporal Fusion Transformer
├── results/
│   ├── forecasting_experiments.csv # [Tracked] Model comparison metrics
│   ├── feature_ablation_study.csv  # [Tracked] Feature ablation metrics
│   ├── sequence_generation_audit.csv # [Tracked] Window & gap audit counts
│   └── *.png                       # [Private / Ignored] Personal charts
├── src/
│   ├── build_datasets.py           # Dataset extraction & cleaning script
│   └── forecasting/                # Splits, sequence builder, models & evaluation
├── tests/                          # 14 unit tests for data & leakage safety
├── DATA_DICTIONARY.md              # Column schemas & audit notes
└── README.md                       # This file
```

---

## Quick Start

```bash
# 1. Setup environment
python3 -m venv venv
source venv/bin/activate
pip install numpy pandas scikit-learn xgboost torch matplotlib seaborn

# 2. Run unit tests
PYTHONPATH=. python -m unittest discover -s tests -p "test_*.py" -v

# 3. Run baseline & feature ablation benchmarks
PYTHONPATH=. python src/forecasting/run_experiments.py
PYTHONPATH=. python src/forecasting/run_ablation_study.py
```
