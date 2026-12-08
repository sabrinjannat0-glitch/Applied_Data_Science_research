"""
Cost-Aware Prediction of CVSS Base Scores
Improved Experimental Script

Preserves the original seven models:
1. Mean-score baseline
2. Ridge (structured features)
3. Random Forest
4. XGBoost (structured features)
5. TF-IDF + Ridge
6. TF-IDF + structured features + Ridge
7. XGBoost + text (SVD)

Additional analysis:
- Dataset and data-quality audit
- Temporal validation using 2023
- Final test on 2024 onwards
- Hyperparameter selection using validation data
- Bootstrap confidence intervals
- Paired bootstrap model comparison
- Severity-wise performance
- Residual analysis
- Feature ablation
- Attack-type association analysis
- Repeated timing measurements
- Additional publication figures
- Zero-score check (are 0.0 scores really unscored?)
- Text-model explainability (top TF-IDF terms)
- Adjusted attack-type regression with robust confidence intervals

IMPORTANT:
Change DATA_PATH before running.
"""

# ============================================================
# 0. IMPORTS AND CONFIGURATION
# ============================================================

import os
import sys
import time
import json
import hashlib
import warnings
import platform
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import scipy
import scipy.stats
import sklearn
import xgboost

from scipy.sparse import hstack, csr_matrix

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ---------------- USER SETTINGS ----------------

DATA_PATH = "NVD_Cybersecurity_Dataset.csv"

OUTPUT_DIR = "improved_results"

TARGET = "CVSS_Base_Score"
TEXT_COL_CANDIDATES = ["Clean_Description", "Description"]
YEAR_COL = "Publish_Year"

VALIDATION_YEAR = 2023
FINAL_TEST_START_YEAR = 2024

SEED = 42

# Bootstrap repetitions.
# Increase to 2000 or 5000 for final publication analysis.
BOOTSTRAP_REPS = 1000

# Number of repeated timing measurements.
TIMING_REPEATS = 3

# Set True if your dataset uses 0.0 to indicate unscored CVEs.
# This follows the original paper's assumption.
# Verify this assumption against the original NVD records.
DROP_ZERO_SCORES = True

# Set True to run feature ablation experiments.
RUN_ABLATION = True

# Set True to run the more computationally expensive
# bootstrap confidence interval calculations.
RUN_BOOTSTRAP = True

os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(SEED)

def save_csv(data, filename, index=False):
    path = os.path.join(OUTPUT_DIR, filename)
    data.to_csv(path, index=index)
    print("Saved:", path)


def save_figure(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved figure:", path)


print("\n========== SOFTWARE ENVIRONMENT ==========")
print("Python:", sys.version)
print("Platform:", platform.platform())
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place the CSV in the same folder as this script "
        "or update DATA_PATH."
    )

df_original = pd.read_csv(DATA_PATH)

print("Original shape:", df_original.shape)
print("Columns:")
print(df_original.columns.tolist())

print("\nFirst five rows:")
print(df_original.head())

# Dataset fingerprint for reproducibility.
file_hash = hashlib.sha256()

with open(DATA_PATH, "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        file_hash.update(chunk)

dataset_hash = file_hash.hexdigest()

print("\nDataset SHA-256:", dataset_hash)

with open(
    os.path.join(OUTPUT_DIR, "dataset_metadata.json"),
    "w"
) as f:
    json.dump(
        {
            "dataset_file": DATA_PATH,
            "dataset_sha256": dataset_hash,
            "original_rows": int(len(df_original)),
            "original_columns": int(len(df_original.columns)),
            "validation_year": VALIDATION_YEAR,
            "test_start_year": FINAL_TEST_START_YEAR,
            "random_seed": SEED
        },
        f,
        indent=4
    )


# ============================================================
# 2. DATASET AUDIT
# ============================================================

print("\n========== DATASET AUDIT ==========")

audit = []

audit.append({
    "Check": "Original rows",
    "Value": len(df_original)
})

audit.append({
    "Check": "Original columns",
    "Value": len(df_original.columns)
})

audit.append({
    "Check": "Duplicate rows",
    "Value": int(df_original.duplicated().sum())
})

audit.append({
    "Check": "Total missing values",
    "Value": int(df_original.isna().sum().sum())
})

if TARGET not in df_original.columns:
    raise ValueError(
        f"Target column '{TARGET}' not found. "
        "Check the actual CSV column names."
    )

print("\nMissing values by column:")
print(df_original.isna().sum())

print("\nTarget distribution before cleaning:")
print(df_original[TARGET].describe())

zero_count = int((df_original[TARGET] == 0).sum())

negative_count = int((df_original[TARGET] < 0).sum())

audit.extend([
    {
        "Check": "Zero-score records",
        "Value": zero_count
    },
    {
        "Check": "Negative-score records",
        "Value": negative_count
    }
])

print("\nZero-score records:", zero_count)
print("Negative-score records:", negative_count)

# Check possible CVSS version columns.
possible_version_columns = [
    c for c in df_original.columns
    if any(
        word in c.lower()
        for word in ["cvss_version", "version", "cvss_ver"]
    )
]

print("\nPossible CVSS version columns:")
print(possible_version_columns)

if possible_version_columns:
    for col in possible_version_columns:
        print("\n", col)
        print(df_original[col].value_counts(dropna=False).head(20))
else:
    print(
        "WARNING: No obvious CVSS version column was found. "
        "The script cannot separate CVSS versions automatically."
    )

# Save audit.
save_csv(pd.DataFrame(audit), "dataset_audit.csv")

# Save missing-value report.
missing_report = (
    df_original.isna()
    .sum()
    .reset_index()
)

missing_report.columns = ["Column", "Missing_Count"]

save_csv(missing_report, "missing_values_report.csv")


# ============================================================
# 3. CLEAN DATA
# ============================================================

print("\n========== DATA CLEANING ==========")

df = df_original.copy()

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(subset=[TARGET])

# Remove invalid scores outside the CVSS range.
df = df[
    (df[TARGET] >= 0) &
    (df[TARGET] <= 10)
].copy()

if DROP_ZERO_SCORES:
    before = len(df)

    df = df[df[TARGET] > 0].copy()

    print(
        "Removed zero-score records:",
        before - len(df)
    )
else:
    print(
        "Zero-score records retained. "
        "Confirm that they are valid scored observations."
    )

# Remove duplicate records if present.
before = len(df)

df = df.drop_duplicates().copy()

print("Duplicate rows removed:", before - len(df))

# Remove columns that may directly leak the target.
leaky_columns = [
    c for c in df.columns
    if any(
        term in c.lower()
        for term in [
            "severity",
            "exploitability_score",
            "impact_score"
        ]
    )
]

leaky_columns += [
    c for c in df.columns
    if c.lower() in ["split", "set", "is_train"]
]

leaky_columns = list(set(leaky_columns))

print("Columns removed as potential leakage:")
print(leaky_columns)

df = df.drop(
    columns=leaky_columns,
    errors="ignore"
)

# Check year.
if YEAR_COL not in df.columns:
    raise ValueError(
        f"Year column '{YEAR_COL}' not found."
    )

df[YEAR_COL] = pd.to_numeric(
    df[YEAR_COL],
    errors="coerce"
)

df = df.dropna(subset=[YEAR_COL]).copy()

df[YEAR_COL] = df[YEAR_COL].astype(int)

# Find text column.
TEXT_COL = None

for col in TEXT_COL_CANDIDATES:
    if col in df.columns:
        TEXT_COL = col
        break

if TEXT_COL is None:
    raise ValueError(
        "No description column found. "
        "Expected Clean_Description or Description."
    )

df[TEXT_COL] = (
    df[TEXT_COL]
    .fillna("")
    .astype(str)
)

print("\nCleaned dataset shape:", df.shape)
print("\nTarget statistics:")
print(df[TARGET].describe())

print("\nPublication year range:")
print(df[YEAR_COL].min(), "-", df[YEAR_COL].max())

print("\nTarget mean:", round(df[TARGET].mean(), 3))


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

print("\n========== FEATURE ENGINEERING ==========")

flag_cols = [
    c for c in df.columns
    if c.lower().startswith(("flag_", "fl_"))
]

# Ensure binary flags are numeric.
for col in flag_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    ).fillna(0)

# Use original numeric features where available.
num_cols = [
    c for c in [
        "Word_Count",
        "Char_Length",
        "Publish_Year",
        "Publish_Month"
    ]
    if c in df.columns
]

for col in num_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Replace missing numeric values with training-independent
# neutral values. Scalers are still fitted only on training data.
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Derive word count and character length only if absent.
if "Word_Count" not in df.columns:
    df["Word_Count"] = (
        df[TEXT_COL].str.split().str.len()
    )
    num_cols.append("Word_Count")

if "Char_Length" not in df.columns:
    df["Char_Length"] = (
        df[TEXT_COL].str.len()
    )
    num_cols.append("Char_Length")

# If publication month is missing, do not invent it.
# The models use the columns that actually exist.
structured_cols = list(dict.fromkeys(flag_cols + num_cols))

if not structured_cols:
    raise ValueError(
        "No structured feature columns were found."
    )

print("Text column:", TEXT_COL)
print("Flag columns:", flag_cols)
print("Numeric columns:", num_cols)
print("Structured features:", structured_cols)

# Attack-type frequency table.
if flag_cols:
    flag_frequency = (
        df[flag_cols]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .reset_index()
    )

    flag_frequency.columns = [
        "Attack_Type",
        "Percentage"
    ]

    save_csv(
        flag_frequency,
        "attack_type_frequency.csv"
    )


# ============================================================
# 5. TEMPORAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n========== TEMPORAL SPLIT ==========")

train_dev = df[
    df[YEAR_COL] < VALIDATION_YEAR
].copy()

validation = df[
    df[YEAR_COL] == VALIDATION_YEAR
].copy()

final_train = df[
    df[YEAR_COL] < FINAL_TEST_START_YEAR
].copy()

test = df[
    df[YEAR_COL] >= FINAL_TEST_START_YEAR
].copy()

if train_dev.empty or validation.empty or test.empty:
    raise ValueError(
        "One of the temporal partitions is empty. "
        "Check the publication years and split settings."
    )

print("Development training:", len(train_dev))
print("Validation:", len(validation))
print("Final training:", len(final_train))
print("Final test:", len(test))

print("\nYear ranges:")
print(
    "Development training:",
    train_dev[YEAR_COL].min(),
    "-",
    train_dev[YEAR_COL].max()
)

print(
    "Validation:",
    validation[YEAR_COL].min(),
    "-",
    validation[YEAR_COL].max()
)

print(
    "Final training:",
    final_train[YEAR_COL].min(),
    "-",
    final_train[YEAR_COL].max()
)

print(
    "Final test:",
    test[YEAR_COL].min(),
    "-",
    test[YEAR_COL].max()
)

split_summary = pd.DataFrame([
    {
        "Partition": "Development training",
        "Rows": len(train_dev),
        "Mean_CVSS": train_dev[TARGET].mean()
    },
    {
        "Partition": "Validation",
        "Rows": len(validation),
        "Mean_CVSS": validation[TARGET].mean()
    },
    {
        "Partition": "Final training",
        "Rows": len(final_train),
        "Mean_CVSS": final_train[TARGET].mean()
    },
    {
        "Partition": "Final test",
        "Rows": len(test),
        "Mean_CVSS": test[TARGET].mean()
    }
])

save_csv(split_summary, "temporal_split_summary.csv")

X_dev = train_dev[structured_cols]
y_dev = train_dev[TARGET].values

X_val = validation[structured_cols]
y_val = validation[TARGET].values

X_train = final_train[structured_cols]
y_train = final_train[TARGET].values

X_test = test[structured_cols]
y_test = test[TARGET].values


# ============================================================
# 6. VALIDATION-BASED HYPERPARAMETER SELECTION
# ============================================================

print("\n========== HYPERPARAMETER SELECTION ==========")

# Ridge structured model.
ridge_candidates = [0.1, 1.0, 10.0, 100.0]

best_ridge_alpha = 1.0
best_ridge_mae = np.inf

for alpha in ridge_candidates:

    scaler = StandardScaler()

    Xd = scaler.fit_transform(X_dev)
    Xv = scaler.transform(X_val)

    model = Ridge(alpha=alpha)

    model.fit(Xd, y_dev)

    pred = np.clip(model.predict(Xv), 0, 10)

    score = mean_absolute_error(y_val, pred)

    if score < best_ridge_mae:
        best_ridge_mae = score
        best_ridge_alpha = alpha

print(
    "Best structured Ridge alpha:",
    best_ridge_alpha,
    "| Validation MAE:",
    round(best_ridge_mae, 4)
)

# Text vectorizer is fitted on development training only.
tfidf_dev = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=5,
    sublinear_tf=True
)

Xt_dev = tfidf_dev.fit_transform(
    train_dev[TEXT_COL]
)

Xt_val = tfidf_dev.transform(
    validation[TEXT_COL]
)

text_ridge_candidates = [0.1, 1.0, 10.0, 100.0]

best_text_alpha = 1.0
best_text_mae = np.inf

for alpha in text_ridge_candidates:

    model = Ridge(alpha=alpha)

    model.fit(Xt_dev, y_dev)

    pred = np.clip(
        model.predict(Xt_val),
        0,
        10
    )

    score = mean_absolute_error(y_val, pred)

    if score < best_text_mae:
        best_text_mae = score
        best_text_alpha = alpha

print(
    "Best text Ridge alpha:",
    best_text_alpha,
    "| Validation MAE:",
    round(best_text_mae, 4)
)

# Validation choices for tree models.
# A small grid is used to keep the experiment manageable.

rf_candidates = [
    {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_leaf": 5
    },
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_leaf": 5
    }
]

best_rf_params = rf_candidates[0]
best_rf_mae = np.inf

for params in rf_candidates:

    model = RandomForestRegressor(
        **params,
        n_jobs=-1,
        random_state=SEED
    )

    model.fit(X_dev, y_dev)

    pred = np.clip(
        model.predict(X_val),
        0,
        10
    )

    score = mean_absolute_error(y_val, pred)

    if score < best_rf_mae:
        best_rf_mae = score
        best_rf_params = params

print("Best Random Forest parameters:", best_rf_params)

xgb_candidates = [
    {
        "n_estimators": 400,
        "max_depth": 6,
        "learning_rate": 0.1
    },
    {
        "n_estimators": 400,
        "max_depth": 8,
        "learning_rate": 0.1
    }
]

best_xgb_params = xgb_candidates[0]
best_xgb_mae = np.inf

for params in xgb_candidates:

    model = XGBRegressor(
        **params,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror"
    )

    model.fit(X_dev, y_dev)

    pred = np.clip(
        model.predict(X_val),
        0,
        10
    )

    score = mean_absolute_error(y_val, pred)

    if score < best_xgb_mae:
        best_xgb_mae = score
        best_xgb_params = params

print("Best XGBoost parameters:", best_xgb_params)

# Save selected parameters.
selected_parameters = {
    "structured_ridge_alpha": best_ridge_alpha,
    "text_ridge_alpha": best_text_alpha,
    "random_forest": best_rf_params,
    "xgboost": best_xgb_params
}

with open(
    os.path.join(OUTPUT_DIR, "selected_parameters.json"),
    "w"
) as f:
    json.dump(selected_parameters, f, indent=4)


# ============================================================
# 7. PREPARE FINAL TEXT FEATURES
# ============================================================

print("\n========== FINAL TEXT FEATURE BUILDING ==========")

# Refit the vectorizer on all data available before the final
# test period. Test descriptions are only transformed.
tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=5,
    sublinear_tf=True
)

t0 = time.perf_counter()

Xt_train = tfidf.fit_transform(
    final_train[TEXT_COL]
)

tfidf_train_time = time.perf_counter() - t0

t0 = time.perf_counter()

Xt_test = tfidf.transform(
    test[TEXT_COL]
)

tfidf_test_time = time.perf_counter() - t0

print("TF-IDF training build time:", tfidf_train_time)
print("TF-IDF test transform time:", tfidf_test_time)

# Scale structured data using final training data only.
scaler = StandardScaler()

Xn_train = scaler.fit_transform(X_train)
Xn_test = scaler.transform(X_test)

# Combined sparse matrices.
X_combined_train = hstack([
    Xt_train,
    csr_matrix(Xn_train)
]).tocsr()

X_combined_test = hstack([
    Xt_test,
    csr_matrix(Xn_test)
]).tocsr()


# ============================================================
# 8. MODEL EVALUATION HELPERS
# ============================================================

results = []
predictions = {}
timing_results = []

def record_model(
    name,
    y_true,
    pred,
    train_time,
    predict_time
):

    pred = np.clip(
        np.asarray(pred),
        0,
        10
    )

    predictions[name] = pred

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_true, pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, pred)
        ),
        "R2": r2_score(y_true, pred),
        "Train_Time_Seconds": train_time,
        "Predict_Time_Seconds": predict_time
    })

    print(
        f"{name:28s}",
        f"MAE={mean_absolute_error(y_true, pred):.4f}",
        f"RMSE={np.sqrt(mean_squared_error(y_true, pred)):.4f}",
        f"R2={r2_score(y_true, pred):.4f}"
    )


def timed_fit_predict(
    name,
    build_and_fit,
    predict_function
):
    """
    Measures a single final fit and prediction.
    Additional timing repetitions are performed separately
    for the final timing report.
    """

    t0 = time.perf_counter()

    model_object = build_and_fit()

    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()

    pred = predict_function(model_object)

    predict_time = time.perf_counter() - t0

    return model_object, pred, train_time, predict_time


# ============================================================
# 9. MODEL 1: MEAN-SCORE BASELINE
# ============================================================

print("\n========== TRAINING SEVEN MODELS ==========")

mean_score = y_train.mean()

mean_pred = np.full(
    len(y_test),
    mean_score
)

record_model(
    "Mean-score baseline",
    y_test,
    mean_pred,
    0.0,
    0.0
)


# ============================================================
# 10. MODEL 2: RIDGE STRUCTURED FEATURES
# ============================================================

def fit_structured_ridge():

    model = Ridge(
        alpha=best_ridge_alpha
    )

    model.fit(
        Xn_train,
        y_train
    )

    return model


ridge_model, ridge_pred, ridge_train_time, ridge_predict_time = (
    timed_fit_predict(
        "Ridge (flags)",
        fit_structured_ridge,
        lambda m: m.predict(Xn_test)
    )
)

record_model(
    "Ridge (flags)",
    y_test,
    ridge_pred,
    ridge_train_time,
    ridge_predict_time
)


# ============================================================
# 11. MODEL 3: RANDOM FOREST
# ============================================================

def fit_random_forest():

    model = RandomForestRegressor(
        **best_rf_params,
        n_jobs=-1,
        random_state=SEED
    )

    model.fit(
        X_train,
        y_train
    )

    return model


rf_model, rf_pred, rf_train_time, rf_predict_time = (
    timed_fit_predict(
        "Random Forest",
        fit_random_forest,
        lambda m: m.predict(X_test)
    )
)

record_model(
    "Random Forest",
    y_test,
    rf_pred,
    rf_train_time,
    rf_predict_time
)


# ============================================================
# 12. MODEL 4: XGBOOST STRUCTURED FEATURES
# ============================================================

def fit_xgboost():

    model = XGBRegressor(
        **best_xgb_params,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror"
    )

    model.fit(
        X_train,
        y_train
    )

    return model


xgb_model, xgb_pred, xgb_train_time, xgb_predict_time = (
    timed_fit_predict(
        "XGBoost",
        fit_xgboost,
        lambda m: m.predict(X_test)
    )
)

record_model(
    "XGBoost",
    y_test,
    xgb_pred,
    xgb_train_time,
    xgb_predict_time
)


# ============================================================
# 13. MODEL 5: TF-IDF + RIDGE
# ============================================================

def fit_text_ridge():

    model = Ridge(
        alpha=best_text_alpha
    )

    model.fit(
        Xt_train,
        y_train
    )

    return model


text_model, text_pred, text_train_time, text_predict_time = (
    timed_fit_predict(
        "TF-IDF + Ridge",
        fit_text_ridge,
        lambda m: m.predict(Xt_test)
    )
)

# Include vectorizer build time in total cost.
record_model(
    "TF-IDF + Ridge",
    y_test,
    text_pred,
    text_train_time + tfidf_train_time,
    text_predict_time + tfidf_test_time
)


# ============================================================
# 14. MODEL 6: TF-IDF + STRUCTURED + RIDGE
# ============================================================

def fit_combined_ridge():

    model = Ridge(
        alpha=best_text_alpha
    )

    model.fit(
        X_combined_train,
        y_train
    )

    return model


combined_model, combined_pred, combined_train_time, combined_predict_time = (
    timed_fit_predict(
        "TF-IDF+flags Ridge",
        fit_combined_ridge,
        lambda m: m.predict(X_combined_test)
    )
)

record_model(
    "TF-IDF+flags Ridge",
    y_test,
    combined_pred,
    combined_train_time + tfidf_train_time,
    combined_predict_time + tfidf_test_time
)


# ============================================================
# 15. MODEL 7: XGBOOST + TEXT (SVD)
# ============================================================

svd = TruncatedSVD(
    n_components=100,
    random_state=SEED
)

t0 = time.perf_counter()

Xs_train = svd.fit_transform(
    Xt_train
)

svd_train_time = time.perf_counter() - t0

t0 = time.perf_counter()

Xs_test = svd.transform(
    Xt_test
)

svd_test_time = time.perf_counter() - t0

X_svd_train = np.hstack([
    Xs_train,
    X_train.values
])

X_svd_test = np.hstack([
    Xs_test,
    X_test.values
])


def fit_xgb_text():

    model = XGBRegressor(
        **best_xgb_params,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror"
    )

    model.fit(
        X_svd_train,
        y_train
    )

    return model


xgb_text_model, xgb_text_pred, xgb_text_train_time, xgb_text_predict_time = (
    timed_fit_predict(
        "XGBoost + text (SVD)",
        fit_xgb_text,
        lambda m: m.predict(X_svd_test)
    )
)

record_model(
    "XGBoost + text (SVD)",
    y_test,
    xgb_text_pred,
    xgb_text_train_time + tfidf_train_time + svd_train_time,
    xgb_text_predict_time + tfidf_test_time + svd_test_time
)


# ============================================================
# 16. SAVE FINAL MODEL RESULTS
# ============================================================

print("\n========== FINAL MODEL RESULTS ==========")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
)

save_csv(
    results_df,
    "final_model_results.csv"
)

print(results_df.to_string(index=False))


# ============================================================
# 17. BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

print("\n========== BOOTSTRAP CONFIDENCE INTERVALS ==========")

if RUN_BOOTSTRAP:

    rng = np.random.default_rng(SEED)

    bootstrap_rows = []

    n = len(y_test)

    for model_name, pred in predictions.items():

        mae_values = []
        rmse_values = []

        for _ in range(BOOTSTRAP_REPS):

            idx = rng.integers(
                0,
                n,
                size=n
            )

            yt = y_test[idx]
            yp = pred[idx]

            mae_values.append(
                mean_absolute_error(yt, yp)
            )

            rmse_values.append(
                np.sqrt(
                    mean_squared_error(yt, yp)
                )
            )

        bootstrap_rows.append({
            "Model": model_name,
            "MAE": mean_absolute_error(y_test, pred),
            "MAE_CI_Lower": np.percentile(mae_values, 2.5),
            "MAE_CI_Upper": np.percentile(mae_values, 97.5),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, pred)
            ),
            "RMSE_CI_Lower": np.percentile(rmse_values, 2.5),
            "RMSE_CI_Upper": np.percentile(rmse_values, 97.5)
        })

    bootstrap_df = pd.DataFrame(bootstrap_rows)

    save_csv(
        bootstrap_df,
        "bootstrap_confidence_intervals.csv"
    )

    print(bootstrap_df.to_string(index=False))


# ============================================================
# 18. PAIRED BOOTSTRAP COMPARISON
# ============================================================

print("\n========== PAIRED BOOTSTRAP COMPARISON ==========")

if RUN_BOOTSTRAP:

    comparison_rows = []

    best_model_name = results_df.iloc[0]["Model"]

    best_prediction = predictions[best_model_name]

    rng = np.random.default_rng(SEED + 1)

    for model_name, pred in predictions.items():

        if model_name == best_model_name:
            continue

        differences = []

        for _ in range(BOOTSTRAP_REPS):

            idx = rng.integers(
                0,
                len(y_test),
                size=len(y_test)
            )

            best_error = np.abs(
                y_test[idx] - best_prediction[idx]
            )

            other_error = np.abs(
                y_test[idx] - pred[idx]
            )

            # Positive difference means the other model
            # has greater error than the best model.
            differences.append(
                np.mean(other_error - best_error)
            )

        comparison_rows.append({
            "Best_Model": best_model_name,
            "Compared_Model": model_name,
            "Mean_MAE_Difference": np.mean(differences),
            "CI_Lower": np.percentile(differences, 2.5),
            "CI_Upper": np.percentile(differences, 97.5)
        })

    comparison_df = pd.DataFrame(comparison_rows)

    save_csv(
        comparison_df,
        "paired_bootstrap_comparison.csv"
    )

    print(comparison_df.to_string(index=False))


# ============================================================
# 19. SEVERITY-WISE PERFORMANCE
# ============================================================

print("\n========== SEVERITY-WISE PERFORMANCE ==========")

# Conventional CVSS v3.x severity boundaries.
# Because the dataset may mix CVSS versions, these groups
# should be treated as score bands, not verified version-
# specific severity labels.

def severity_group(score):

    if score == 0:
        return "None (0.0)"
    elif score < 4.0:
        return "Low"
    elif score < 7.0:
        return "Medium"
    elif score < 9.0:
        return "High"
    else:
        return "Critical"


# "None (0.0)" is not listed: all 0.0 records were removed during cleaning,
# so that group would always be empty.
severity_labels = [
    "Low",
    "Medium",
    "High",
    "Critical"
]

severity = pd.Series(
    y_test
).apply(severity_group)

severity_rows = []

for model_name, pred in predictions.items():

    for group in severity_labels:

        mask = severity.values == group

        if mask.sum() == 0:
            continue

        severity_rows.append({
            "Model": model_name,
            "Severity_Group": group,
            "Records": int(mask.sum()),
            "MAE": mean_absolute_error(
                y_test[mask],
                pred[mask]
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test[mask],
                    pred[mask]
                )
            )
        })

severity_df = pd.DataFrame(severity_rows)

save_csv(
    severity_df,
    "severity_wise_results.csv"
)


# ============================================================
# 20. YEAR-WISE PERFORMANCE
# ============================================================

print("\n========== YEAR-WISE PERFORMANCE ==========")

year_rows = []

test_years = sorted(
    test[YEAR_COL].unique()
)

test_year_values = test[YEAR_COL].values

for model_name, pred in predictions.items():

    for year in test_years:

        mask = test_year_values == year

        if mask.sum() == 0:
            continue

        year_rows.append({
            "Model": model_name,
            "Year": int(year),
            "Records": int(mask.sum()),
            "MAE": mean_absolute_error(
                y_test[mask],
                pred[mask]
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test[mask],
                    pred[mask]
                )
            )
        })

year_df = pd.DataFrame(year_rows)

save_csv(
    year_df,
    "year_wise_performance.csv"
)


# ============================================================
# 21. RESIDUAL ANALYSIS
# ============================================================

print("\n========== RESIDUAL ANALYSIS ==========")

residual_rows = []

for model_name, pred in predictions.items():

    residual = y_test - pred

    residual_rows.append({
        "Model": model_name,
        "Mean_Residual": np.mean(residual),
        "Residual_Std": np.std(residual),
        "Mean_Absolute_Residual": np.mean(np.abs(residual)),
        "Maximum_Absolute_Residual": np.max(np.abs(residual))
    })

residual_df = pd.DataFrame(residual_rows)

save_csv(
    residual_df,
    "residual_summary.csv"
)


# ============================================================
# 22. ATTACK-TYPE ASSOCIATION ANALYSIS
# ============================================================

print("\n========== ATTACK-TYPE ANALYSIS ==========")

attack_rows = []

for flag in flag_cols:

    has = df[flag] == 1

    if has.sum() == 0 or (~has).sum() == 0:
        continue

    mean_with = df.loc[has, TARGET].mean()
    mean_without = df.loc[~has, TARGET].mean()

    attack_rows.append({
        "Attack_Type": flag,
        "Records_With_Flag": int(has.sum()),
        "Records_Without_Flag": int((~has).sum()),
        "Mean_Score_With": mean_with,
        "Mean_Score_Without": mean_without,
        "Difference": mean_with - mean_without
    })

attack_df = pd.DataFrame(attack_rows)

if not attack_df.empty:

    attack_df = attack_df.sort_values(
        "Difference"
    )

    save_csv(
        attack_df,
        "attack_type_analysis.csv"
    )


# ============================================================
# 23. FEATURE ABLATION
# ============================================================

print("\n========== FEATURE ABLATION ==========")

if RUN_ABLATION:

    ablation_rows = []

    # Structured-only features.
    scaler_ab = StandardScaler()

    Xtr_struct = scaler_ab.fit_transform(X_train)
    Xte_struct = scaler_ab.transform(X_test)

    # 1. Structured features only.
    ab_model = XGBRegressor(
        **best_xgb_params,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror"
    )

    ab_model.fit(Xtr_struct, y_train)

    ab_pred = np.clip(
        ab_model.predict(Xte_struct),
        0,
        10
    )

    ablation_rows.append({
        "Feature_Set": "Structured features only",
        "MAE": mean_absolute_error(y_test, ab_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, ab_pred)
        ),
        "R2": r2_score(y_test, ab_pred)
    })

    # 2. TF-IDF only.
    ab_model = Ridge(
        alpha=best_text_alpha
    )

    ab_model.fit(Xt_train, y_train)

    ab_pred = np.clip(
        ab_model.predict(Xt_test),
        0,
        10
    )

    ablation_rows.append({
        "Feature_Set": "TF-IDF only",
        "MAE": mean_absolute_error(y_test, ab_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, ab_pred)
        ),
        "R2": r2_score(y_test, ab_pred)
    })

    # 3. TF-IDF plus structured features.
    ab_model = Ridge(
        alpha=best_text_alpha
    )

    ab_model.fit(
        X_combined_train,
        y_train
    )

    ab_pred = np.clip(
        ab_model.predict(X_combined_test),
        0,
        10
    )

    ablation_rows.append({
        "Feature_Set": "TF-IDF + structured features",
        "MAE": mean_absolute_error(y_test, ab_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, ab_pred)
        ),
        "R2": r2_score(y_test, ab_pred)
    })

    # 4. TF-IDF plus description length and date.
    # This is a separate feature set using only available
    # length/date columns, not attack-type flags.
    length_date_cols = [
        c for c in [
            "Word_Count",
            "Char_Length",
            "Publish_Year",
            "Publish_Month"
        ]
        if c in X_train.columns
    ]

    if length_date_cols:

        scaler_ld = StandardScaler()

        Xtr_ld = scaler_ld.fit_transform(
            X_train[length_date_cols]
        )

        Xte_ld = scaler_ld.transform(
            X_test[length_date_cols]
        )

        Xtr_ld_combined = hstack([
            Xt_train,
            csr_matrix(Xtr_ld)
        ]).tocsr()

        Xte_ld_combined = hstack([
            Xt_test,
            csr_matrix(Xte_ld)
        ]).tocsr()

        ab_model = Ridge(
            alpha=best_text_alpha
        )

        ab_model.fit(
            Xtr_ld_combined,
            y_train
        )

        ab_pred = np.clip(
            ab_model.predict(Xte_ld_combined),
            0,
            10
        )

        ablation_rows.append({
            "Feature_Set": "TF-IDF + length/date",
            "MAE": mean_absolute_error(y_test, ab_pred),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, ab_pred)
            ),
            "R2": r2_score(y_test, ab_pred)
        })

    ablation_df = pd.DataFrame(ablation_rows)

    save_csv(
        ablation_df,
        "feature_ablation_results.csv"
    )


# ============================================================
# 24. REPEATED TIMING MEASUREMENTS
# ============================================================

print("\n========== REPEATED TIMING MEASUREMENTS ==========")

# These measurements repeat fitting and prediction on the
# same final training and test partitions.
# They are intended as practical runtime estimates, not
# hardware-independent benchmarks.

timing_factories = {
    "Ridge (flags)": lambda: Ridge(
        alpha=best_ridge_alpha
    ),
    "Random Forest": lambda: RandomForestRegressor(
        **best_rf_params,
        n_jobs=-1,
        random_state=SEED
    ),
    "XGBoost": lambda: XGBRegressor(
        **best_xgb_params,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror"
    ),
    "TF-IDF + Ridge": lambda: Ridge(
        alpha=best_text_alpha
    ),
    "TF-IDF+flags Ridge": lambda: Ridge(
        alpha=best_text_alpha
    ),
    "XGBoost + text (SVD)": lambda: XGBRegressor(
        **best_xgb_params,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror"
    )
}

timing_data = {
    "Ridge (flags)": (Xn_train, Xn_test),
    "Random Forest": (X_train, X_test),
    "XGBoost": (X_train, X_test),
    "TF-IDF + Ridge": (Xt_train, Xt_test),
    "TF-IDF+flags Ridge": (
        X_combined_train,
        X_combined_test
    ),
    "XGBoost + text (SVD)": (
        X_svd_train,
        X_svd_test
    )
}

for name, factory in timing_factories.items():

    train_times = []
    predict_times = []

    Xtr, Xte = timing_data[name]

    for repeat in range(TIMING_REPEATS):

        model = factory()

        t0 = time.perf_counter()
        model.fit(Xtr, y_train)
        train_times.append(
            time.perf_counter() - t0
        )

        t0 = time.perf_counter()
        model.predict(Xte)
        predict_times.append(
            time.perf_counter() - t0
        )

    timing_rows = {
        "Model": name,
        "Train_Time_Mean": np.mean(train_times),
        "Train_Time_Std": np.std(train_times, ddof=1)
            if len(train_times) > 1 else 0,
        "Predict_Time_Mean": np.mean(predict_times),
        "Predict_Time_Std": np.std(predict_times, ddof=1)
            if len(predict_times) > 1 else 0
    }

    timing_results.append(timing_rows)

timing_df = pd.DataFrame(timing_results)

# The loop above times only the model fit. For a fair comparison with the
# main results table, add the time to build the text features:
# TF-IDF for all three text models, and SVD as well for XGBoost + text.
text_models = ["TF-IDF + Ridge", "TF-IDF+flags Ridge", "XGBoost + text (SVD)"]
is_text = timing_df["Model"].isin(text_models)
is_svd = timing_df["Model"] == "XGBoost + text (SVD)"

timing_df["Train_Time_Total_Mean"] = timing_df["Train_Time_Mean"]
timing_df["Predict_Time_Total_Mean"] = timing_df["Predict_Time_Mean"]

timing_df.loc[is_text, "Train_Time_Total_Mean"] += tfidf_train_time
timing_df.loc[is_text, "Predict_Time_Total_Mean"] += tfidf_test_time
timing_df.loc[is_svd, "Train_Time_Total_Mean"] += svd_train_time
timing_df.loc[is_svd, "Predict_Time_Total_Mean"] += svd_test_time

print(timing_df.to_string(index=False))

save_csv(
    timing_df,
    "repeated_timing_results.csv"
)


# ============================================================
# 25. SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "Actual_CVSS": y_test,
    "Publication_Year": test[YEAR_COL].values
})

for name, pred in predictions.items():

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("(", "")
        .replace(")", "")
    )

    prediction_df[safe_name] = pred

save_csv(
    prediction_df,
    "test_predictions.csv"
)


# ============================================================
# 26. FIGURE 1: MODEL MAE COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plot_df = results_df.sort_values("MAE")

plt.barh(
    plot_df["Model"],
    plot_df["MAE"]
)

plt.xlabel("Mean Absolute Error")
plt.ylabel("Model")
plt.title("Model Comparison: Test MAE")
plt.gca().invert_yaxis()

save_figure("figure_01_model_mae.png")


# ============================================================
# 27. FIGURE 2: ERROR VERSUS TRAINING TIME
# ============================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    results_df["Train_Time_Seconds"],
    results_df["MAE"],
    s=100
)

for _, row in results_df.iterrows():

    plt.annotate(
        row["Model"],
        (
            row["Train_Time_Seconds"],
            row["MAE"]
        ),
        fontsize=8,
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.xlabel("Training Time (seconds)")
plt.ylabel("MAE")
plt.title("Accuracy versus Computational Cost")
plt.grid(alpha=0.3)

save_figure("figure_02_accuracy_vs_cost.png")


# ============================================================
# 28. FIGURE 3: YEAR-WISE MAE
# ============================================================

plt.figure(figsize=(11, 6))

for model_name in predictions:

    subset = year_df[
        year_df["Model"] == model_name
    ]

    plt.plot(
        subset["Year"],
        subset["MAE"],
        marker="o",
        label=model_name
    )

plt.xticks(test_years)   # show 2024, 2025, 2026 instead of 2024.25 etc.
plt.xlabel("Publication Year")
plt.ylabel("MAE")
plt.title("Prediction Error by Publication Year")
plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.grid(alpha=0.3)

save_figure("figure_03_year_wise_mae.png")


# ============================================================
# 29. FIGURE 4: ACTUAL VERSUS PREDICTED
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

best_pred = predictions[best_model_name]

plt.figure(figsize=(7, 7))

plt.scatter(
    y_test,
    best_pred,
    alpha=0.2,
    s=10
)

plt.plot(
    [0, 10],
    [0, 10],
    linestyle="--"
)

plt.xlabel("Actual CVSS Score")
plt.ylabel("Predicted CVSS Score")

plt.title(
    f"Actual versus Predicted: {best_model_name}"
)

save_figure("figure_04_actual_vs_predicted.png")


# ============================================================
# 30. FIGURE 5: RESIDUAL DISTRIBUTION
# ============================================================

residual = y_test - best_pred

plt.figure(figsize=(9, 5))

plt.hist(
    residual,
    bins=50,
    edgecolor="black"
)

plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")

plt.title(
    f"Residual Distribution: {best_model_name}"
)

save_figure("figure_05_residual_distribution.png")


# ============================================================
# 31. FIGURE 6: SEVERITY-WISE MAE
# ============================================================

plt.figure(figsize=(11, 6))

severity_plot = severity_df.pivot(
    index="Severity_Group",
    columns="Model",
    values="MAE"
)

severity_plot = severity_plot.reindex(
    severity_labels
)

severity_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.xlabel("Actual Score Group")
plt.ylabel("MAE")
plt.title("Model Performance by Actual CVSS Score Group")
plt.xticks(rotation=20)

save_figure("figure_06_severity_wise_mae.png")


# ============================================================
# 32. FIGURE 7: ATTACK-TYPE ASSOCIATIONS
# ============================================================

if not attack_df.empty:

    plt.figure(figsize=(10, 6))

    colors = [
        "firebrick" if x > 0 else "steelblue"
        for x in attack_df["Difference"]
    ]

    plt.barh(
        attack_df["Attack_Type"],
        attack_df["Difference"],
        color=colors
    )

    plt.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.xlabel(
        "Mean CVSS Difference (With Flag - Without Flag)"
    )

    plt.ylabel("Attack Type")

    plt.title(
        "Attack-Type Associations with CVSS Score"
    )

    save_figure("figure_07_attack_type_associations.png")


# ============================================================
# 33. FIGURE 8: FEATURE ABLATION
# ============================================================

if RUN_ABLATION:

    plt.figure(figsize=(10, 6))

    plt.barh(
        ablation_df["Feature_Set"],
        ablation_df["MAE"]
    )

    plt.xlabel("MAE")
    plt.title("Feature Ablation: Test MAE")
    plt.gca().invert_yaxis()

    save_figure("figure_08_feature_ablation.png")


# ============================================================
# 34. FIGURE 9: RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

importance = pd.Series(
    rf_model.feature_importances_,
    index=structured_cols
).sort_values()

plt.figure(figsize=(9, 6))

importance.plot(
    kind="barh"
)

plt.xlabel("Feature Importance")
plt.ylabel("Feature")

plt.title(
    "Random Forest Feature Importance"
)

save_figure("figure_09_random_forest_importance.png")


# ============================================================
# 35. FIGURE 10: MODEL ERROR DISTRIBUTIONS
# ============================================================

plt.figure(figsize=(11, 6))

error_data = [
    np.abs(y_test - pred)
    for pred in predictions.values()
]

plt.boxplot(
    error_data,
    tick_labels=list(predictions.keys()),
    showfliers=False
)

plt.ylabel("Absolute Prediction Error")
plt.title("Absolute Error Distribution Across Models")
plt.xticks(rotation=30, ha="right")

save_figure("figure_10_error_distributions.png")


# ============================================================
# 36. ZERO-SCORE CHECK: ARE 0.0 SCORES REALLY "UNSCORED"?
# ============================================================

print("\n========== ZERO-SCORE CHECK ==========")

# If almost all records with a 0.0 score have Severity = UNKNOWN (or similar),
# the 0.0 is a placeholder for a missing score, not a genuine CVSS 0.0 rating.
zero_rows = df_original[df_original[TARGET] == 0]

if "Severity" in df_original.columns:

    zero_check = (
        zero_rows["Severity"]
        .value_counts(dropna=False)
        .reset_index()
    )

    zero_check.columns = [
        "Severity_Label_Of_Zero_Score_Records",
        "Count"
    ]

    zero_check["Percent"] = (
        zero_check["Count"] / len(zero_rows) * 100
    )

    print(zero_check.to_string(index=False))

    save_csv(zero_check, "zero_score_check.csv")

    # For comparison: which Severity labels appear on NON-zero records?
    nonzero_labels = (
        df_original.loc[df_original[TARGET] > 0, "Severity"]
        .value_counts(dropna=False)
        .reset_index()
    )

    nonzero_labels.columns = ["Severity_Label_Of_Scored_Records", "Count"]

    save_csv(nonzero_labels, "severity_labels_scored_records.csv")

else:
    print("No Severity column found; zero-score check skipped.")


# ============================================================
# 37. TEXT-MODEL EXPLAINABILITY: TOP TF-IDF TERMS
# ============================================================

print("\n========== TOP TF-IDF TERMS ==========")

# The TF-IDF + Ridge model gives each word or word pair a weight.
# Positive weight = associated with HIGHER predicted scores,
# negative weight = associated with LOWER predicted scores.
# These are learned associations, not causes.
TOP_N = 20

terms = tfidf.get_feature_names_out()
coefs = text_model.coef_

order = np.argsort(coefs)

lowest = order[:TOP_N]
highest = order[::-1][:TOP_N]

top_terms = pd.DataFrame({
    "Rank": np.arange(1, TOP_N + 1),
    "Raises_Score_Term": terms[highest],
    "Raises_Score_Coefficient": coefs[highest],
    "Lowers_Score_Term": terms[lowest],
    "Lowers_Score_Coefficient": coefs[lowest]
})

print(top_terms.to_string(index=False))

save_csv(top_terms, "tfidf_top_terms.csv")

# Figure 11: the strongest terms in both directions.
plot_terms = pd.concat([
    pd.Series(coefs[lowest], index=terms[lowest]),
    pd.Series(coefs[highest], index=terms[highest])
]).sort_values()

plt.figure(figsize=(9, 10))

plt.barh(
    plot_terms.index,
    plot_terms.values,
    color=[
        "firebrick" if v > 0 else "steelblue"
        for v in plot_terms.values
    ]
)

plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Ridge coefficient (TF-IDF + Ridge)")
plt.title("Terms most associated with higher and lower CVSS scores")

save_figure("figure_11_tfidf_top_terms.png")


# ============================================================
# 38. ADJUSTED ATTACK-TYPE EFFECTS (MULTIVARIABLE REGRESSION)
# ============================================================

print("\n========== ADJUSTED ATTACK-TYPE REGRESSION ==========")

# Section 22 compares CVEs with and without ONE flag at a time.
# Because a CVE can have several flags, this section fits ONE linear
# regression with all seven flags together:
#     score = b0 + b1*flag1 + ... + b7*flag7
# Each coefficient is the change in mean score for that attack type,
# holding the other flags fixed. Standard errors are HC3 (robust to
# unequal variance), computed with NumPy so no extra library is needed.
if flag_cols:

    X_reg = np.column_stack([
        np.ones(len(df)),
        df[flag_cols].values.astype(float)
    ])

    y_reg = df[TARGET].values.astype(float)

    XtX_inv = np.linalg.inv(X_reg.T @ X_reg)
    beta = XtX_inv @ X_reg.T @ y_reg

    residual_reg = y_reg - X_reg @ beta

    # Leverage of each record (diagonal of the hat matrix).
    leverage = np.sum((X_reg @ XtX_inv) * X_reg, axis=1)

    # HC3 robust covariance matrix.
    weights = (residual_reg / (1 - leverage)) ** 2
    meat = (X_reg * weights[:, None]).T @ X_reg
    cov_hc3 = XtX_inv @ meat @ XtX_inv

    se = np.sqrt(np.diag(cov_hc3))
    z = beta / se
    p_values = 2 * scipy.stats.norm.sf(np.abs(z))

    r2_reg = 1 - np.sum(residual_reg ** 2) / np.sum(
        (y_reg - y_reg.mean()) ** 2
    )

    adjusted = pd.DataFrame({
        "Term": ["Intercept (no flags)"] + flag_cols,
        "Coefficient": beta,
        "Std_Error_HC3": se,
        "CI_Lower": beta - 1.96 * se,
        "CI_Upper": beta + 1.96 * se,
        "p_value": p_values
    })

    print(adjusted.to_string(index=False))
    print("R2 of flags-only regression:", round(r2_reg, 4))

    save_csv(adjusted, "attack_type_adjusted_regression.csv")

    # How often do flags overlap? (share of CVEs with 2+ flags)
    flag_count = df[flag_cols].sum(axis=1)

    overlap = (
        flag_count.value_counts()
        .sort_index()
        .reset_index()
    )

    overlap.columns = ["Number_Of_Flags", "Records"]

    save_csv(overlap, "attack_flag_overlap.csv")

    # Figure 12: adjusted effects with 95% confidence intervals.
    plot_adj = adjusted.iloc[1:].sort_values("Coefficient")

    plt.figure(figsize=(10, 6))

    plt.barh(
        plot_adj["Term"],
        plot_adj["Coefficient"],
        xerr=[
            plot_adj["Coefficient"] - plot_adj["CI_Lower"],
            plot_adj["CI_Upper"] - plot_adj["Coefficient"]
        ],
        color=[
            "firebrick" if v > 0 else "steelblue"
            for v in plot_adj["Coefficient"]
        ],
        capsize=4
    )

    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Adjusted change in mean CVSS score (95% CI)")
    plt.title("Attack-type effects adjusted for the other flags")

    save_figure("figure_12_adjusted_attack_effects.png")


# ============================================================
# 38b. ROBUSTNESS CHECK: DO DESCRIPTIONS LEAK THE CVSS SCORE?
# ============================================================
# Some vendors (Oracle in particular) copy CVSS results into the
# CVE description, e.g. "CVSS 3.1 Base Score 4.9" or the templated
# sentence "Easily exploitable vulnerability allows high privileged
# attacker ...". If such text is common, the text models could be
# partly reading the answer. This section:
#   1. counts descriptions that contain CVSS wording,
#   2. checks whether a score written in the text equals the target,
#   3. re-scores every model on test CVEs WITHOUT that wording,
#   4. retrains the two main text models with those CVEs removed.

print("\n========== DESCRIPTION LEAKAGE CHECK ==========")

# Search the raw description when it exists, because the cleaned
# column may have lost numbers or punctuation.
LEAK_TEXT_COL = "Description" if "Description" in df.columns else TEXT_COL

LEAK_PATTERN = (
    r"cvss"
    r"|base\s*score"
    r"|easily exploitable"
    r"|difficult to exploit"
    r"|successful attacks of this vulnerability"
)

def leak_mask(frame):
    """True where the description contains CVSS-style wording."""
    return (
        frame[LEAK_TEXT_COL]
        .fillna("")
        .astype(str)
        .str.contains(LEAK_PATTERN, case=False, regex=True)
        .values
    )

leak_train = leak_mask(final_train)
leak_test = leak_mask(test)
leak_all = leak_mask(df)

# 1. How common is the wording, and how do those CVEs score?
leak_summary = pd.DataFrame([
    {
        "Set": name,
        "Records": len(mask),
        "With_CVSS_wording": int(mask.sum()),
        "Percent": round(100 * mask.mean(), 2),
        "Mean_score_with": round(frame.loc[mask, TARGET].mean(), 3) if mask.any() else np.nan,
        "Mean_score_without": round(frame.loc[~mask, TARGET].mean(), 3)
    }
    for name, frame, mask in [
        ("All scored CVEs", df, leak_all),
        ("Final training (<=2023)", final_train, leak_train),
        ("Test (2024-2026)", test, leak_test)
    ]
])

print(leak_summary.to_string(index=False))
save_csv(leak_summary, "leakage_wording_counts.csv")

# 2. Does a score written in the text match the target exactly?
written = (
    df[LEAK_TEXT_COL]
    .fillna("")
    .astype(str)
    .str.extract(r"base\s*score[:\s]*(?:of\s*)?(\d{1,2}\.\d)", flags=re.IGNORECASE)[0]
    .astype(float)
)
has_written = written.notna()
match_share = (
    (written[has_written] - df.loc[has_written, TARGET]).abs().lt(0.05).mean()
    if has_written.any() else np.nan
)
print(
    f"\nDescriptions with a written base score: {int(has_written.sum()):,}"
    f" | equal to the target: {100 * match_share:.1f}%"
)

# 3. Re-score the existing models on test CVEs without the wording.
#    The models are unchanged; only the evaluation rows differ.
clean = ~leak_test
rows = []
for name, pred in predictions.items():
    rows.append({
        "Model": name,
        "Evaluation": "Existing model, clean test rows",
        "Test_records": int(clean.sum()),
        "MAE": mean_absolute_error(y_test[clean], pred[clean]),
        "RMSE": np.sqrt(mean_squared_error(y_test[clean], pred[clean])),
        "R2": r2_score(y_test[clean], pred[clean])
    })
    if leak_test.any():
        rows.append({
            "Model": name,
            "Evaluation": "Existing model, rows WITH wording",
            "Test_records": int(leak_test.sum()),
            "MAE": mean_absolute_error(y_test[leak_test], pred[leak_test]),
            "RMSE": np.sqrt(mean_squared_error(y_test[leak_test], pred[leak_test])),
            "R2": r2_score(y_test[leak_test], pred[leak_test]) if leak_test.sum() > 1 else np.nan
        })

# 4. Retrain the two main text models without any CVSS-worded CVEs,
#    so they never see that wording during training.
tr_c = final_train.loc[~leak_train]
te_c = test.loc[clean]
y_tr_c, y_te_c = tr_c[TARGET].values, te_c[TARGET].values

tfidf_c = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
Xt_tr_c = tfidf_c.fit_transform(tr_c[TEXT_COL])
Xt_te_c = tfidf_c.transform(te_c[TEXT_COL])

ridge_c = Ridge(alpha=best_text_alpha).fit(Xt_tr_c, y_tr_c)
pred_ridge_c = np.clip(ridge_c.predict(Xt_te_c), 0, 10)

svd_c = TruncatedSVD(n_components=100, random_state=SEED)
Xs_tr_c = np.hstack([svd_c.fit_transform(Xt_tr_c), tr_c[structured_cols].values])
Xs_te_c = np.hstack([svd_c.transform(Xt_te_c), te_c[structured_cols].values])
xgb_c = XGBRegressor(
    **best_xgb_params, subsample=0.8, colsample_bytree=0.8,
    n_jobs=-1, random_state=SEED, tree_method="hist", objective="reg:squarederror"
).fit(Xs_tr_c, y_tr_c)
pred_xgb_c = np.clip(xgb_c.predict(Xs_te_c), 0, 10)

for name, pred in [("TF-IDF + Ridge", pred_ridge_c), ("XGBoost + text (SVD)", pred_xgb_c)]:
    rows.append({
        "Model": name,
        "Evaluation": "Retrained without CVSS wording",
        "Test_records": len(y_te_c),
        "MAE": mean_absolute_error(y_te_c, pred),
        "RMSE": np.sqrt(mean_squared_error(y_te_c, pred)),
        "R2": r2_score(y_te_c, pred)
    })

leak_results = pd.DataFrame(rows).round(4)
print("\n", leak_results.to_string(index=False))
save_csv(leak_results, "leakage_robustness_results.csv")

# Short verdict for the best model, on the SAME clean test rows:
#   original model (trained with all CVEs) vs retrained without wording,
#   plus the original full-test MAE for reference.
orig_mae = results_df.loc[results_df["Model"] == "XGBoost + text (SVD)", "MAE"].iloc[0]
orig_clean_mae = mean_absolute_error(y_test[clean], predictions["XGBoost + text (SVD)"][clean])
retrained_mae = mean_absolute_error(y_te_c, pred_xgb_c)
print(
    f"\nXGBoost + text MAE | full test: {orig_mae:.4f}"
    f" | clean test rows: {orig_clean_mae:.4f}"
    f" | retrained without wording: {retrained_mae:.4f}"
)


# ============================================================
# 39. FINAL SUMMARY
# ============================================================

print("\n============================================")
print("EXPERIMENT COMPLETED")
print("============================================")

print("\nBest model based on test MAE:")
print(results_df.iloc[0])

print("\nAll output files saved in:")
print(os.path.abspath(OUTPUT_DIR))

print("\nImportant output files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)

print("\nRemember:")
print(
    "1. Verify zero-score records against original NVD records."
)
print(
    "2. Check CVSS version differences before interpreting scores."
)
print(
    "3. Verify whether descriptions match publication-time text."
)
print(
    "4. Report the hardware and software environment."
)
print(
    "5. Do not describe attack-type differences as causal effects."
)

print("\nDone.")