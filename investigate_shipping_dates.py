
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Nassau Candy Distributor.csv"

print("Nassau Candy - Shipping Date Investigation")
print("=" * 50)

if not DATA.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA}")

df = pd.read_csv(DATA, dtype={"Postal Code": "string"})

for col in ["Order Date", "Ship Date"]:
    df[col] = pd.to_datetime(
        df[col], format="%d-%m-%Y", errors="coerce"
    )

df["Lead Time Days"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

print("\nTotal records:", len(df))

print("\nOrder date years:")
print(df["Order Date"].dt.year.value_counts().sort_index())

print("\nShipping date years:")
print(df["Ship Date"].dt.year.value_counts().sort_index())

print("\nLead time statistics (days):")
print(df["Lead Time Days"].describe())

print("\nLead time by shipping mode:")
print(
    df.groupby("Ship Mode")["Lead Time Days"]
    .agg(["count", "min", "median", "max"])
)

print("\nFirst 10 records:")
print(
    df[[
        "Order ID", "Order Date", "Ship Date",
        "Ship Mode", "Lead Time Days"
    ]].head(10).to_string(index=False)
)

print("\nInvestigation completed.")
print("Original dataset has NOT been modified.")
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

report = OUTPUTS / "shipping_date_investigation.txt"

with open(report, "w", encoding="utf-8") as f:
    f.write("NASSAU CANDY SHIPPING DATE INVESTIGATION\n")
    f.write("=" * 45 + "\n")
    f.write(f"Total records: {len(df)}\n")
    f.write(f"Minimum lead time: {df['Lead Time Days'].min()} days\n")
    f.write(f"Median lead time: {df['Lead Time Days'].median()} days\n")
    f.write(f"Maximum lead time: {df['Lead Time Days'].max()} days\n")
    f.write("\nFinding: Shipping dates require source validation.\n")
    f.write("Original dataset was not modified.\n")
    f.write("Actual shipping lead-time modeling remains unverified.\n")

print(f"\nReport saved: {report}")
