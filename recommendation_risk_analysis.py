
from pathlib import Path
import pandas as pd
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "outputs" / "geographical_reallocation_candidates.csv"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

# Load existing recommendations
df = pd.read_csv(INPUT)

print("Total recommendations:", len(df))
print("Available columns:", df.columns.tolist())
required = [
    "Product Name",
    "Current Factory",
    "Alternative Factory",
    "Order_Lines",
    "Avg_Current_Distance_km",
    "Avg_Scenario_Distance_km",
    "Avg_Potential_Distance_Change_km"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Convert numerical values
numeric_cols = [
    "Order_Lines",
    "Avg_Current_Distance_km",
    "Avg_Scenario_Distance_km",
    "Avg_Potential_Distance_Change_km"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Calculate percentage distance reduction
df["Distance_Reduction_Pct"] = np.where(
    df["Avg_Current_Distance_km"] > 0,
    df["Avg_Potential_Distance_Change_km"]
    / df["Avg_Current_Distance_km"] * 100,
    np.nan
)

# Flag evidence limitations
df["Data_Evidence_Risk"] = np.select(
    [
        df["Order_Lines"] < 10,
        df["Order_Lines"] < 100
    ],
    [
        "High - Very few historical order lines",
        "Medium - Limited historical order lines"
    ],
    default="Lower - More historical order lines"
)

# These are not verified in the dataset
df["Factory_Feasibility"] = "Unverified"
df["Capacity_Risk"] = "Unknown"
df["Profit_Impact"] = "Not verified"
df["Lead_Time_Impact"] = "Not verified"

# Ranking: geographical improvement only
df["Geographical_Priority_Score"] = (
    df["Distance_Reduction_Pct"]
)

# Sort recommendations
df = df.sort_values(
    by="Geographical_Priority_Score",
    ascending=False,
    na_position="last"
).reset_index(drop=True)

df.insert(0, "Geographical_Rank", range(1, len(df) + 1))

# Save the report
output_file = OUTPUT / "recommendation_risk_analysis.csv"
df.to_csv(output_file, index=False)

print("\nRECOMMENDATION AND RISK ANALYSIS")
print(
    df[
        [
            "Geographical_Rank",
            "Product Name",
            "Alternative Factory",
            "Distance_Reduction_Pct",
            "Data_Evidence_Risk"
        ]
    ].to_string(index=False)
)

print("\nSaved:", output_file)
print("NOTE: Rankings are geographical only.")
print("Factory feasibility, lead time and profit remain unverified.")
