
"""Part 3: Compare three models with 3-fold cross-validated AUC.
Run from the repo root: python src/train.py
"""

import time
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from tabicl import TabICLClassifier
from cleaning import clean, load_raw

SEED = 314

# Load and clean the data
df = clean(load_raw())

# Step 1: Prepare features and target

# Exclude identifiers, target, and data leakage
X = df.drop(
    ["customer_id", "churn", "cancellation_reason"]
).to_pandas()

y = df["churn"].to_pandas()

# Identify numerical and categorical features
numeric_features = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges"
]

categorical_features = [
    "gender",
    "contract_type",
    "payment_method",
    "paperless_billing",
    "internet_service",
    "phone_service",
    "online_security",
    "tech_support"
]

# Verify the modeling data
print("\nFeature dataset shape:", X.shape)
print("Target shape:", y.shape)

print("\nNumerical features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)

print("\nMissing values:")
print(X.isna().sum())

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget percentages:")
print((y.value_counts(normalize=True) * 100).round(2))



# Step 2: Stratified cross-validation

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)

# Numerical preprocessing for logistic regression
numeric_scaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Numerical preprocessing for tree-based model and TabICL
numeric_unscaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# Preprocessing for logistic regression
preprocessor_scaled = ColumnTransformer([
    ("numeric", numeric_scaled, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Preprocessing for gradient boosting and TabICL
preprocessor_unscaled = ColumnTransformer([
    ("numeric", numeric_unscaled, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])




# Step 3: Compare the three models

models = {
    "Logistic regression": Pipeline([
        ("preprocessor", preprocessor_scaled),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ))
    ]),

    "Gradient boosting": Pipeline([
        ("preprocessor", preprocessor_unscaled),
        ("model", HistGradientBoostingClassifier(
            random_state=SEED
        ))
    ]),

    "TabICL": Pipeline([
        ("preprocessor", preprocessor_unscaled),
        ("model", TabICLClassifier(
            random_state=SEED
        ))
    ])
}

results = []

print("\nModel Comparison")
print("-" * 60)

for name, model in models.items():

    print(f"\nEvaluating {name}...", flush=True)

    start = time.perf_counter()

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc",
        error_score="raise"
    )

    elapsed = time.perf_counter() - start

    results.append({
        "model": name,
        "mean_auc": scores.mean(),
        "std_auc": scores.std(),
        "time_seconds": elapsed
    })

    print("Fold AUC scores:", scores.round(4))
    print(f"Mean AUC: {scores.mean():.4f}")
    print(f"Standard deviation: {scores.std():.4f}")
    print(f"Time: {elapsed:.2f} seconds")

# Print final comparison table
print("\nFinal Model Comparison")
print("-" * 65)

print(f"{'Model':<25}{'AUC (mean +/- sd)':<25}{'Time (s)':>10}")

for result in results:

    auc = (
        f"{result['mean_auc']:.4f} +/- "
        f"{result['std_auc']:.4f}"
    )

    print(
        f"{result['model']:<25}"
        f"{auc:<25}"
        f"{result['time_seconds']:>10.2f}"
    )




# Step 4: Train and save the selected model

selected_model = models["Logistic regression"]

print("\nSelected Model: Logistic regression")

# Train the final model using all cleaned records
selected_model.fit(X, y)

# Save the model pipeline and feature columns
joblib.dump(
    {
        "model": selected_model,
        "columns": list(X.columns)
    },
    "models/churn_model.joblib"
)

print("Final model trained successfully.")
print("Model saved to models/churn_model.joblib")

# Verify that the saved model can be loaded
saved_model = joblib.load("models/churn_model.joblib")

print("\nSaved feature columns:")
print(saved_model["columns"])

# Test a prediction using the first customer
sample_customer = X.iloc[[0]]

probability = saved_model["model"].predict_proba(
    sample_customer
)[0, 1]

print(f"\nSample churn probability: {probability:.2%}")

