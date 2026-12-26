# Fake-Hotel-Reviews-Detection

# Detection of AI-Generated Hotel Reviews

Code for our Data Mining assignment: classifying English hotel reviews as human-written
(Booking.com, label `0`) or AI-generated (GPT-4, label `1`) with five classifiers:
multinomial naive Bayes, lasso logistic regression, a single classification tree,
random forest, and gradient boosting.

## Requirements

- Python 3.12 (the exact version is pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/) for installing the environment

All package versions are pinned in `pyproject.toml` and `uv.lock`. A `requirements.txt`
is also included for use with plain `pip`.

Main libraries: `numpy`, `pandas`, `scikit-learn`, `nltk`, `regex`, `scipy`,
`matplotlib`, `joblib`, `statsmodels`.

## Setup

**With uv (recommended)**, from the project root:

```bash
uv sync
```

This creates a virtual environment with the exact package versions we used.

**With pip**, as an alternative:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The NLTK English stop-word list is downloaded automatically the first time a script runs.

## Data

The dataset is included as `data/all_data.csv`. It comes from
[MichiganNLP/multilingual_reviews_deception](https://github.com/MichiganNLP/multilingual_reviews_deception).

The scripts write to the `data/` and `models/` folders, which are also included. If either
folder is missing, create it from the project root:

```bash
mkdir data models        # macOS/Linux, Windows cmd
mkdir data, models       # Windows PowerShell
```

## How to run

Run the scripts **in this order** from the project root. If you installed with pip,
replace `uv run python` with `python`.

```bash
# 1. Preprocessing: filter English reviews, clean text, stratified 75/25 split
uv run python preprocessing.py

# 2. Models: tune with 5-fold stratified CV, refit on the training set, evaluate on the test set
uv run python mnb.py
uv run python logistic__regression.py
uv run python classification_tree.py
uv run python tree_ensemble_models.py

# 3. Statistical tests 
uv run python q1_stat.py
uv run python q2_stat.py
```

The preprocessing step must run first, because all model scripts read `train.csv` and
`test.csv`. The statistical tests must run last, because they read the saved predictions.

## What each script produces

| Script | Output | Used in the report |
|---|---|---|
| `preprocessing.py` | `train.csv`, `test.csv`, review-length and vocabulary figures | Data and Preprocessing sections, Figures 1–2 |
| `mnb.py` | test metrics, top-5 features per class, `models/mnb.joblib`, `models/mnb_cv_results.csv`, `data/y_pred_mnb.csv` | Model performance table, Q1, Q4 |
| `logistic__regression.py` | test metrics, top-5 features per class, `models/lg_from_py.joblib`, `models/lr_cv_results.csv`, `data/y_pred_lg.csv` | Model performance table, Q1, Q4 |
| `classification_tree.py` | test metrics, top-5 features, `models/ct.joblib`, `models/cf.csv`, `data/y_pred_ct.csv` | Model performance table, Q2, Q4 |
| `tree_ensemble_models.py` | test metrics and top-5 features for random forest and gradient boosting, `models/rf_tree.joblib`, `models/gb_tree.joblib`, `models/rf_cv_results.csv`, `models/gb_ct_cv.csv`, `data/y_pred_rf.csv`, `data/y_pred_gb_ct.csv` | Model performance table, Q2, Q3, Q4 |
| `q1_stat.py` | McNemar 2×2 table and p-value for naive Bayes vs logistic regression | Q1 |
| `q2_stat.py` | McNemar 2×2 tables and p-values for the tree vs each ensemble; random forest results for positive vs negative reviews with a chi-squared test | Q2, Q3 |

The cross-validation results contain all 60 sampled configurations per model. The search spaces
and selected settings are reported in the appendix. The files are `models/mnb_cv_results.csv`,
`models/lr_cv_results.csv`, `models/cf.csv` (classification tree), `models/rf_cv_results.csv`
and `models/gb_ct_cv.csv` (gradient boosting).

## Reproducibility

- All randomness is fixed with `random_state=42`: the train/test split, the CV folds,
  and every model.
- The test set is used only once per model, for the final evaluation.
- Running the scripts in the order above reproduces all numbers in the report.

## Project structure

```
.
├── data/
│   └── all_data.csv          # input data (see "Data")
├── models/                   # saved models and CV results (created by the scripts)
├── notebooks/                # original exploration, not needed to reproduce the results
├── preprocessing.py
├── mnb.py
├── logistic__regression.py
├── classification_tree.py
├── tree_ensemble_models.py
├── q1_stat.py
├── q2_stat.py
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```