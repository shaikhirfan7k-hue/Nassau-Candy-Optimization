
from pathlib import Path
import inspect

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
OUTPUTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

input_file = DATA / "shipping_distances.csv"
if not input_file.exists():
    raise FileNotFoundError(
        "data/shipping_distances.csv is missing. Run validate_distances.py first."
    )

df = pd.read_csv(input_file, dtype={"Postal Code": "string"})
target = "Current Straight-Line Distance (km)"
categories = ["Product Name", "Factory", "Region", "Ship Mode", "Country/Region"]
numbers = [
    "Units", "Destination Latitude", "Destination Longitude",
    "Factory Latitude", "Factory Longitude"
]
needed = [target, "Postal Code"] + categories + numbers
missing = [x for x in needed if x not in df.columns]
if missing:
    raise ValueError(f"Required columns missing from shipping_distances.csv: {missing}")

for c in [target] + numbers:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=[target, "Destination Latitude", "Destination Longitude"])
df = df[df[target].ge(0)].copy()
if len(df) < 100:
    raise ValueError("Not enough valid rows for model evaluation.")

X = df[categories + numbers].copy()
y = df[target]
# Split by destination postal area: no postal area appears in both train and test.
groups = df["Country/Region"].astype(str) + ":" + df["Postal Code"].fillna("unknown").astype(str)
if groups.nunique() < 10:
    raise ValueError("Too few distinct postal destinations to create an honest test split.")
train_idx, test_idx = next(
    GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, groups)
)
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
else:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

preprocess = ColumnTransformer([
    ("categorical", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", encoder),
    ]), categories),
    ("numeric", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numbers),
])

algorithms = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1, min_samples_leaf=2
    ),
    "Gradient Boosting Regressor": GradientBoostingRegressor(
        n_estimators=100, random_state=42
    ),
}

rows = []
best_pipe = None
best_mae = float("inf")
best_name = None

print("Target: APPROXIMATE STRAIGHT-LINE DISTANCE (km), NOT LEAD TIME")
print(f"Data rows: {len(df)}; train: {len(train_idx)}; test: {len(test_idx)}")
print(f"Distinct postal destinations: {groups.nunique()}")

for name, estimator in algorithms.items():
    model = Pipeline([
        ("preprocess", preprocess),
        ("regressor", estimator),
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    mae = mean_absolute_error(y_test, predicted)
    rmse = np.sqrt(mean_squared_error(y_test, predicted))
    r2 = r2_score(y_test, predicted)
    rows.append({"Model": name, "MAE_km": mae, "RMSE_km": rmse, "R2": r2})
    print(f"{name}: MAE={mae:.2f} km | RMSE={rmse:.2f} km | R2={r2:.3f}")
    if mae < best_mae:
        best_mae, best_name, best_pipe = mae, name, model

report = pd.DataFrame(rows).sort_values("MAE_km")
report.to_csv(OUTPUTS / "distance_proxy_model_comparison.csv", index=False)

plt.figure(figsize=(9, 5))
plt.barh(report["Model"], report["MAE_km"])
plt.xlabel("Holdout MAE (kilometres) — lower is better")
plt.title("Three ML Models: Geographical Distance Proxy Only")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(OUTPUTS / "distance_proxy_model_comparison.png", dpi=150)
plt.close()

joblib.dump(best_pipe, MODELS / "distance_proxy_best_model.joblib")

(OUTPUTS / "distance_proxy_model_notes.txt").write_text(
    "This model predicts calculated straight-line geographical distance, not shipping lead time.\n"
    "Data source: shipping_distances.csv, with postal-code estimated coordinates.\n"
    "A group split prevents the same postal destination appearing in both training and test sets.\n"
    "This is a supplemental machine-learning demonstration; it does NOT satisfy validated\n"
    "lead-time prediction, actual freight-cost, production feasibility, or profit optimization.\n"
    "Training on the original 904–1642-day date differences would produce misleading lead-time results.\n"
    "No model accuracy for actual lead time is claimed.\n",
    encoding="utf-8",
)

print(f"\nBest DISTANCE-PROXY model: {best_name}")
print("Saved: outputs/distance_proxy_model_comparison.csv")
print("Saved: outputs/distance_proxy_model_comparison.png")
print("Saved: models/distance_proxy_best_model.joblib")
print("IMPORTANT: Lead-time prediction still requires validated shipment dates.")
