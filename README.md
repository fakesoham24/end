# Bank Marketing — Term Deposit Prediction

End-to-end machine learning project predicting whether a bank client will subscribe to a **term deposit**, using the **UCI Bank Marketing** dataset. Includes training pipelines, evaluation, hyperparameter tuning, persisted models, and a **Streamlit** demo UI.

## Project overview

| Item | Description |
|------|-------------|
| **Problem** | Binary classification: `y` ∈ {yes, no} |
| **Data** | Portuguese bank telemarketing campaigns (tabular) |
| **Approach** | Preprocessing in `sklearn.Pipeline`, multiple models, `RandomizedSearchCV`, ROC-AUC–driven selection |

## Dataset

- **Source:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)
- **Local path:** `data/bank-full.csv` (semicolon `;` delimiter)
- **Rows / features:** ~45k contacts; 16 inputs + target `y`

Place `bank-full.csv` under `data/` (this repo ships a copy derived from the standard UCI file).

## Tech stack

- Python 3.10+
- `pandas`, `numpy`
- `scikit-learn` (pipelines, metrics, `RandomizedSearchCV`)
- `xgboost` (optional tree model)
- `matplotlib`, `seaborn` (EDA notebook)
- `streamlit` (app)
- `joblib` (model persistence)

## Project structure

```
curcus/
├── data/
│   └── bank-full.csv          # Dataset
├── notebooks/
│   └── 01_eda_bank_marketing.ipynb
├── src/
│   ├── config.py              # Paths & feature lists
│   ├── data_loader.py
│   ├── preprocessing.py       # QuantileClip, OHE, scaling
│   ├── evaluate.py
│   ├── feature_importance_utils.py
│   ├── train.py               # CLI training
│   └── predict.py
├── models/                    # Saved artifacts (gitignored except .gitkeep)
│   ├── best_model.joblib
│   ├── training_metrics.json
│   ├── roc_curve_best.png
│   └── feature_importance.png
├── app/
│   └── streamlit_app.py
├── docs/
│   └── 01_problem_understanding.md
├── requirements.txt
└── README.md
```

## How to run

### 1. Environment

```bash
cd /path/to/curcus
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train models

```bash
python -m src.train
```

Options:

- `--skip-tuning` — skip `RandomizedSearchCV` (faster smoke test).
- `--tuning-iterations N` — `n_iter` for search (default 25).

Artifacts are written to `models/`: `best_model.joblib`, `training_metrics.json`, ROC and feature-importance plots.

### 3. Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Open the URL shown in the terminal, fill the form, and click **Predict subscription**.

### 4. EDA notebook

```bash
jupyter notebook notebooks/01_eda_bank_marketing.ipynb
```

## Results (example — your numbers may vary slightly)

After training on the full split, typical **holdout** metrics cluster around:

| Model | Test ROC-AUC (indicative) |
|-------|---------------------------|
| XGBoost | ~0.93 |
| Gradient Boosting | ~0.93 |
| Random Forest | ~0.93 |
| Logistic Regression | ~0.91 |
| Decision Tree | ~0.90 |

The training script selects the **best test ROC-AUC** among candidates, then optionally **tunes** that family with `RandomizedSearchCV`. **Final model choice** balances ranking power (ROC-AUC) with stability; tree ensembles often win on this dataset.

**Interpretation (simple):** ROC-AUC near **0.93** means the model ranks positives above negatives well; precision/recall trade-offs depend on the decision threshold and business cost of false positives vs false negatives.

## Screenshots

| Location | Placeholder |
|----------|-------------|
| Streamlit main form | `![Streamlit form](docs/images/streamlit_form.png)` — add after capture |
| Sample prediction | `![Prediction](docs/images/streamlit_result.png)` |

Create `docs/images/` and drop PNGs there, then uncomment or update the links above.

## Problem framing & metrics

See **`docs/01_problem_understanding.md`** for objective, business context, and definitions of accuracy, precision, recall, F1, and ROC-AUC.

## Bonus features included

- **Feature importance** plot + CSV (`models/feature_importance.png`, `feature_importance.csv`)
- **`sklearn.Pipeline`** end-to-end (preprocess + classifier)
- **Logging** in `src.train` and the Streamlit app
- **Error handling** in prediction and UI

## License / usage

Educational and portfolio use. Dataset citation: see UCI Bank Marketing page.
