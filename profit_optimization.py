from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

# Load existing project data
orders = pd.read_csv(DATA / "shipping_distances.csv")

scenarios = pd.read_csv(
    OUTPUT / "product_factory_scenarios.csv"
)

# Illustrative assumptions, NOT actual company costs
COST_PER_KM = 0.02
EXTRA_COST_PER_UNIT = 0.50
CONSERVATIVE_COST_PER_UNIT = 1.00

# Standard Class simulation assumptions
SPEED_KM_PER_DAY = 350
PROCESSING_DAYS = 2

# Optimization weights
SPEED_WEIGHT = 0.60
PROFIT_WEIGHT = 0.40

# Select orders with valid geographic information
valid = (
    orders["Destination Latitude"].between(-90, 90)
    & orders["Destination Longitude"].between(-180, 180)
    & orders["Current Straight-Line Distance (km)"].ge(0)
    & orders["Region"].notna()
    & orders["Factory"].notna()
    & orders["Product Name"].notna()
)

clean = orders.loc[valid].copy()

# Historical financial performance
financial = clean.groupby("Product Name").agg(
    Historical_Sales=("Sales", "sum"),
    Historical_Profit=("Gross Profit", "sum"),
    Total_Units=("Units", "sum"),
    Historical_Lines=("Row ID", "size")
).reset_index()

total_lines = orders.groupby("Product Name").size()

df = scenarios.merge(financial, on="Product Name")

if not df["Order_Lines"].eq(df["Historical_Lines"]).all():
    raise ValueError("Scenario and financial data counts differ.")

# Historical profit margin
df["Profit_Margin_Pct"] = (
    df["Historical_Profit"]
    / df["Historical_Sales"].replace(0, np.nan)
) * 100

changed = df["Current Factory"] != df["Alternative Factory"]

# Estimated shipping days
df["Current_Estimated_Days"] = (
    df["Avg_Current_Distance_km"] / SPEED_KM_PER_DAY
    + PROCESSING_DAYS
)

df["Proposed_Estimated_Days"] = (
    df["Avg_Scenario_Distance_km"] / SPEED_KM_PER_DAY
    + PROCESSING_DAYS
)

df["Estimated_Days_Saved"] = (
    df["Current_Estimated_Days"]
    - df["Proposed_Estimated_Days"]
)

df["Lead_Time_Reduction_Pct"] = (
    df["Estimated_Days_Saved"]
    / df["Current_Estimated_Days"]
) * 100

# Hypothetical logistics savings
df["Estimated_Logistics_Savings"] = np.where(
    changed,
    df["Avg_Potential_Distance_Change_km"]
    * df["Order_Lines"]
    * COST_PER_KM,
    0
)

# Additional manufacturing costs
df["Additional_Cost"] = np.where(
    changed,
    df["Total_Units"] * EXTRA_COST_PER_UNIT,
    0
)

# Hypothetical net financial impact
df["Estimated_Profit_Impact"] = (
    df["Estimated_Logistics_Savings"]
    - df["Additional_Cost"]
)

df["Conservative_Profit_Impact"] = (
    df["Estimated_Logistics_Savings"]
    - np.where(
        changed,
        df["Total_Units"] * CONSERVATIVE_COST_PER_UNIT,
        0
    )
)

df["Adjusted_Profit_Proxy"] = (
    df["Historical_Profit"]
    + df["Estimated_Profit_Impact"]
)

# Profit impact as percentage of historical sales
df["Profit_Impact_Pct"] = (
    df["Estimated_Profit_Impact"]
    / df["Historical_Sales"].replace(0, np.nan)
) * 100

# Heuristic evidence score, not statistical confidence
df["Geographic_Coverage"] = (
    df["Order_Lines"]
    / df["Product Name"].map(total_lines)
)

df["Scenario_Evidence_Score"] = (
    np.minimum(df["Order_Lines"] / 100, 1)
    * df["Geographic_Coverage"]
    * 100
).round(2)

# Financial sensitivity risk
df["Financial_Risk"] = np.select(
    [
        ~changed,
        df["Estimated_Profit_Impact"] < 0,
        df["Conservative_Profit_Impact"] < 0
    ],
    [
        "Current assignment",
        "High",
        "Medium"
    ],
    default="Lower under assumptions"
)

# Optimization score
df["Optimization_Score"] = (
    SPEED_WEIGHT * df["Lead_Time_Reduction_Pct"]
    + PROFIT_WEIGHT * df["Profit_Impact_Pct"]
)

# Rank all scenarios, including current factories
df = df.sort_values(
    "Optimization_Score",
    ascending=False
)

# Select potential reallocation candidates
eligible = df[
    (df["Current Factory"] != df["Alternative Factory"])
    & (df["Estimated_Days_Saved"] > 0)
    & (df["Conservative_Profit_Impact"] >= 0)
    & (df["Optimization_Score"] > 0)
].copy()

recommendations = eligible.drop_duplicates(
    subset="Product Name"
).copy()

recommendations.insert(
    0, "Rank", range(1, len(recommendations) + 1)
)

recommendations["Factory_Feasibility"] = "Unverified"

# Recommendation coverage KPI
coverage = (
    recommendations["Product Name"].nunique()
    / orders["Product Name"].nunique()
) * 100

# Save results
df.round(2).to_csv(
    OUTPUT / "profit_optimization_scenarios.csv",
    index=False
)

recommendations.round(2).to_csv(
    OUTPUT / "profit_aware_recommendations.csv",
    index=False
)

print("\nPROFIT-AWARE FACTORY OPTIMIZATION")
print("=" * 50)

print("\nTotal scenarios:", len(df))
print("Potential recommendations:", len(recommendations))
print(f"Recommendation Coverage: {coverage:.2f}%")

columns = [
    "Product Name",
    "Alternative Factory",
    "Lead_Time_Reduction_Pct",
    "Estimated_Profit_Impact",
    "Scenario_Evidence_Score",
    "Financial_Risk"
]

print("\nTOP RECOMMENDATIONS:\n")
print(
    recommendations[columns]
    .head(10)
    .round(2)
    .to_string(index=False)
)

print("\nProfit optimization completed successfully!")
print("Results saved in outputs folder.")

print("\nIMPORTANT:")
print("Shipping time and costs are simulated assumptions.")
print("Evidence score is not statistical confidence.")
print("Factory feasibility remains unverified.")