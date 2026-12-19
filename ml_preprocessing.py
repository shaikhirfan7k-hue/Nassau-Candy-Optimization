
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Project folder
project = Path(__file__).resolve().parent

# Load factory-mapped dataset
df = pd.read_csv(
    project / "data" / "factory_mapped_nassau.csv"
)

print("Dataset Shape:", df.shape)

# Features used for prediction
categorical_features = [
    "Product Name",
    "Factory",
    "Region",
    "Ship Mode"
]

numerical_features = ["Units"]

X = df[
    categorical_features + numerical_features
].copy()

# Fill missing values
for col in categorical_features:
    X[col] = X[col].fillna("Unknown")

for col in numerical_features:
    X[col] = X[col].fillna(X[col].median())

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

# Preliminary preprocessing test
X_processed = preprocessor.fit_transform(X)

print("\nOriginal Feature Shape:", X.shape)
print("Encoded Feature Shape:", X_processed.shape)

print("\nCategorical encoding completed!")
print("Numerical scaling completed!")
print("\nML feature preparation successful!")

# Note:
# For actual ML model evaluation, fit the
# preprocessor only on training data using
# a Pipeline after splitting the dataset.
