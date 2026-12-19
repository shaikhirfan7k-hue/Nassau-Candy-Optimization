
import pandas as pd
from pathlib import Path

# Step 1: Load dataset
project_folder = Path(__file__).resolve().parent
file_path = project_folder / "data" / "Nassau Candy Distributor.csv"

df = pd.read_csv(file_path)

print("Dataset Shape:", df.shape)

# Step 2: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Step 4: Convert dates
df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    format="%d-%m-%Y",
    errors="coerce"
)

df["Ship Date"] = pd.to_datetime(
    df["Ship Date"],
    format="%d-%m-%Y",
    errors="coerce"
)

# Step 5: Calculate shipping lead time
df["Lead Time"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

# Step 6: Flag suspicious shipping durations
# 30 days is an initial review threshold,
# not a confirmed business rule.
df["Date Review Required"] = (
    df["Lead Time"].isna()
    | (df["Lead Time"] < 0)
    | (df["Lead Time"] > 30)
)

print("\nShipping Lead Time Summary:")
print(df["Lead Time"].describe())

print("\nRecords needing date review:")
print(df["Date Review Required"].sum())

# Step 7: Calculate profit margin
df["Profit Margin"] = (
    df["Gross Profit"] / df["Sales"].where(df["Sales"] != 0)
) * 100

# Step 8: Save prepared dataset
output_path = project_folder / "data" / "cleaned_nassau.csv"

df.to_csv(output_path, index=False)

print("\nData preprocessing completed!")
print("Prepared dataset saved successfully!")
