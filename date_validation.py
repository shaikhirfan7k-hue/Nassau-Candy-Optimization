from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Nassau Candy Distributor.csv"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

if not DATA.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA}. Put 'Nassau Candy Distributor.csv' inside your data folder."
    )

orders = pd.read_csv(DATA, dtype={"Postal Code": "string"})
for date_field in ("Order Date", "Ship Date"):
    orders[date_field] = pd.to_datetime(
        orders[date_field], format="%d-%m-%Y", errors="coerce"
    )

orders["Lead Time Days"] = (orders["Ship Date"] - orders["Order Date"]).dt.days
orders["Order ID Year"] = pd.to_numeric(
    orders["Order ID"].astype(str).str.extract(r"^[A-Z]{2}-(\d{4})-")[0],
    errors="coerce",
)
orders["Date Review Required"] = (
    orders["Lead Time Days"].isna()
    | (orders["Lead Time Days"] < 0)
    | (orders["Lead Time Days"] > 30)
)

summary = (
    orders.groupby(["Order ID Year", "Ship Mode"], dropna=False)["Lead Time Days"]
    .agg(Order_Lines="count", Min_Days="min", Median_Days="median", Max_Days="max")
    .reset_index()
)
summary.to_csv(OUTPUT / "date_diagnostics_by_year_and_mode.csv", index=False)

by_year = (
    orders.groupby("Order ID Year", dropna=False)["Lead Time Days"]
    .agg(Order_Lines="count", Min_Days="min", Median_Days="median", Max_Days="max")
    .reset_index()
)
by_year.to_csv(OUTPUT / "date_diagnostics_by_year.csv", index=False)

plt.figure(figsize=(10, 5))
orders["Lead Time Days"].dropna().hist(bins=60, edgecolor="white")
plt.title("Reported Shipping Lead Times — Date Quality Review")
plt.xlabel("Ship Date minus Order Date (days)")
plt.ylabel("Order lines")
plt.tight_layout()
plt.savefig(OUTPUT / "date_quality_lead_time.png", dpi=150)
plt.close()

order_years = orders["Order Date"].dt.year.dropna()
ship_years = orders["Ship Date"].dt.year.dropna()
valid = orders["Lead Time Days"].dropna()

lines = [
    "NASSAU CANDY - DATE QUALITY REVIEW",
    "===============================",
    f"Records: {len(orders):,}",
    f"Unparseable Order Date: {orders['Order Date'].isna().sum():,}",
    f"Unparseable Ship Date: {orders['Ship Date'].isna().sum():,}",
    f"Records flagged for review (negative, missing or over 30 days): {orders['Date Review Required'].sum():,}",
    f"Order Date years: {sorted(order_years.unique().astype(int).tolist())}",
    f"Ship Date years: {sorted(ship_years.unique().astype(int).tolist())}",
    f"Lead time minimum / median / maximum (days): {valid.min():.0f} / {valid.median():.0f} / {valid.max():.0f}",
    "",
    "LEAD TIME BY YEAR EMBEDDED IN ORDER ID:",
    by_year.to_string(index=False),
    "",
    "INTERPRETATION:",
    "The dates exhibit very large and structured year-level offsets.",
    "The original timestamps and target lead times must be validated with the dataset owner",
    "before training a model to predict real-world shipping days.",
    "The 30-day flag is a review threshold, NOT a verified company SLA.",
    "Do not subtract assumed offsets or replace the source dates without validation.",
    "Meanwhile, a separate geography-based factory comparison can be developed.",
]
(OUTPUT / "date_quality_report.txt").write_text("\n".join(lines), encoding="utf-8")

print("\nDate quality check complete!")
print(f"Total order lines: {len(orders):,}")
print(f"Records requiring date review: {orders['Date Review Required'].sum():,}")
print("\nLead time by Order ID year:")
print(by_year.to_string(index=False))
print("\nSaved: outputs/date_diagnostics_by_year.csv")
print("Saved: outputs/date_diagnostics_by_year_and_mode.csv")
print("Saved: outputs/date_quality_lead_time.png")
print("Saved: outputs/date_quality_report.txt")
print("\nIMPORTANT: The report is diagnostic only. No dates were modified.")
