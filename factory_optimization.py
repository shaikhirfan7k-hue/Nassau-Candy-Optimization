from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

orders_file = DATA / "shipping_distances.csv"
factories_file = DATA / "factory_locations.csv"
for path in (orders_file, factories_file):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. Run Step 4 and Step 8 first.")

orders = pd.read_csv(orders_file, dtype={"Postal Code": "string"})
factories = pd.read_csv(factories_file)

required = ["Row ID", "Product Name", "Factory", "Region",
            "Destination Latitude", "Destination Longitude",
            "Current Straight-Line Distance (km)"]
missing = [col for col in required if col not in orders.columns]
if missing:
    raise ValueError(f"Missing columns in shipping_distances.csv: {missing}")
if not {"Factory", "Latitude", "Longitude"}.issubset(factories.columns):
    raise ValueError("factory_locations.csv must contain Factory, Latitude and Longitude")
if factories["Factory"].duplicated().any():
    raise ValueError("Duplicate factory names in factory_locations.csv")

for col in ["Destination Latitude", "Destination Longitude", "Current Straight-Line Distance (km)"]:
    orders[col] = pd.to_numeric(orders[col], errors="coerce")
for col in ["Latitude", "Longitude"]:
    factories[col] = pd.to_numeric(factories[col], errors="coerce")

if factories[["Latitude", "Longitude"]].isna().any().any():
    raise ValueError("Invalid factory coordinates")
valid = (orders["Destination Latitude"].between(-90, 90) &
         orders["Destination Longitude"].between(-180, 180) &
         orders["Current Straight-Line Distance (km)"].ge(0) &
         orders["Product Name"].notna() & orders["Factory"].notna() &
         orders["Region"].notna())
clean = orders.loc[valid].copy()
if clean.empty:
    raise ValueError("No valid customer coordinates. Recheck Step 8.")
if clean["Row ID"].duplicated().any():
    raise ValueError("Duplicate Row ID values found")

# A product currently has a single assigned factory in the supplied mapping.
current_per_product = clean.groupby("Product Name")["Factory"].nunique()
if (current_per_product > 1).any():
    raise ValueError("A product has multiple historical factories; review the mapping first.")
if not set(clean["Factory"]).issubset(set(factories["Factory"])):
    raise ValueError("Some current factory names are missing from factory_locations.csv")


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2.0) ** 2 +
         np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2)
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# Check that historical current distances agree with the factory coordinates.
factory_lat = clean["Factory"].map(factories.set_index("Factory")["Latitude"])
factory_lon = clean["Factory"].map(factories.set_index("Factory")["Longitude"])
recomputed = haversine_km(
    factory_lat.to_numpy(dtype=float), factory_lon.to_numpy(dtype=float),
    clean["Destination Latitude"].to_numpy(dtype=float),
    clean["Destination Longitude"].to_numpy(dtype=float),
)
max_difference = np.max(np.abs(recomputed - clean["Current Straight-Line Distance (km)"].to_numpy()))
if max_difference > 1.0:
    raise ValueError(
        f"Current distance differs from recalculated distance by up to {max_difference:.1f} km. "
        "Run python validate_distances.py to refresh shipping_distances.csv."
    )

scenario_tables = []
regional_tables = []
for factory in factories.itertuples(index=False):
    temp = clean[["Row ID", "Product Name", "Region", "Factory",
                  "Current Straight-Line Distance (km)"]].copy()
    temp["Alternative Factory"] = factory.Factory
    temp["Alternative Distance (km)"] = haversine_km(
        float(factory.Latitude), float(factory.Longitude),
        clean["Destination Latitude"].to_numpy(dtype=float),
        clean["Destination Longitude"].to_numpy(dtype=float)
    )
    temp["Current Factory"] = temp.pop("Factory")

    agg = temp.groupby(["Product Name", "Current Factory", "Alternative Factory"], as_index=False).agg(
        Order_Lines=("Row ID", "size"),
        Avg_Current_Distance_km=("Current Straight-Line Distance (km)", "mean"),
        Avg_Scenario_Distance_km=("Alternative Distance (km)", "mean"),
    )
    scenario_tables.append(agg)
    reg = temp.groupby(["Product Name", "Region", "Current Factory", "Alternative Factory"], as_index=False).agg(
        Order_Lines=("Row ID", "size"),
        Avg_Current_Distance_km=("Current Straight-Line Distance (km)", "mean"),
        Avg_Scenario_Distance_km=("Alternative Distance (km)", "mean"),
    )
    regional_tables.append(reg)


def finalize_scenarios(df):
    df["Avg_Potential_Distance_Change_km"] = (
        df["Avg_Current_Distance_km"] - df["Avg_Scenario_Distance_km"]
    )
    df["Potential_Distance_Reduction_pct"] = np.where(
        df["Avg_Current_Distance_km"] > 0,
        100.0 * df["Avg_Potential_Distance_Change_km"] / df["Avg_Current_Distance_km"],
        np.nan,
    )
    df["Assignment Status"] = np.where(
        df["Current Factory"] == df["Alternative Factory"],
        "Current historical assignment", "Hypothetical - feasibility unverified"
    )
    return df


all_scenarios = finalize_scenarios(pd.concat(scenario_tables, ignore_index=True))
regional_scenarios = finalize_scenarios(pd.concat(regional_tables, ignore_index=True))

# Include only DIFFERENT factories with a positive geographical improvement.
beneficial = all_scenarios.loc[
    (all_scenarios["Alternative Factory"] != all_scenarios["Current Factory"]) &
    (all_scenarios["Avg_Potential_Distance_Change_km"] > 0)
].copy()
recommendations = (
    beneficial.sort_values(["Product Name", "Avg_Potential_Distance_Change_km"],
                           ascending=[True, False])
    .drop_duplicates(subset="Product Name")
    .sort_values("Avg_Potential_Distance_Change_km", ascending=False)
)

all_scenarios.round(2).to_csv(OUTPUTS / "product_factory_scenarios.csv", index=False)
regional_scenarios.round(2).to_csv(OUTPUTS / "region_factory_scenarios.csv", index=False)
recommendations.round(2).to_csv(OUTPUTS / "geographical_reallocation_candidates.csv", index=False)

if not recommendations.empty:
    top = recommendations.head(10).sort_values("Avg_Potential_Distance_Change_km")
    plt.figure(figsize=(11, 6))
    plt.barh(top["Product Name"], top["Avg_Potential_Distance_Change_km"])
    plt.title("Top Product-Level Geographical Reallocation Candidates")
    plt.xlabel("Average straight-line km saved per historical order line (hypothetical)")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "reallocation_distance_opportunities.png", dpi=150)
    plt.close()

print("\nFactory scenario simulation completed!")
print(f"Order lines analyzed: {len(clean)} of {len(orders)}")
print(f"Products analyzed: {clean['Product Name'].nunique()}")
print(f"Factories compared: {len(factories)}")
print(f"Product-factory scenarios: {len(all_scenarios)}")
print(f"Products with a geographically better alternative: {len(recommendations)}")
print("\nTop geographic candidates (NOT approved reallocations):")
if len(recommendations):
    cols = ["Product Name", "Current Factory", "Alternative Factory",
            "Avg_Potential_Distance_Change_km"]
    print(recommendations[cols].head(5).round(1).to_string(index=False))
else:
    print("None found")
print("\nSaved: outputs/product_factory_scenarios.csv")
print("Saved: outputs/region_factory_scenarios.csv")
print("Saved: outputs/geographical_reallocation_candidates.csv")
if not recommendations.empty:
    print("Saved: outputs/reallocation_distance_opportunities.png")
print("\nIMPORTANT: These are straight-line distance scenarios only.")
print("Product manufacturability, factory capacity, shipping costs, risk, profit, and lead time are NOT verified.")
