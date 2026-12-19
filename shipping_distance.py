from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pgeocode

project = Path(__file__).resolve().parent
data_dir = project / "data"
outputs = project / "outputs"
outputs.mkdir(exist_ok=True)

orders = pd.read_csv(
    data_dir / "factory_mapped_nassau.csv",
    dtype={"Postal Code": "string"},
)
factories = pd.read_csv(data_dir / "factory_locations.csv")


def clean_postal_code(country, postal_code):
    """Keep leading zeroes for US ZIP codes and three-character Canadian FSAs."""
    if pd.isna(postal_code):
        return None
    code = str(postal_code).strip().upper().replace(" ", "")
    if country == "United States":
        code = code.split("-")[0]
        return code.zfill(5) if code.isdigit() and len(code) <= 5 else None
    if country == "Canada":
        return code[:3] if len(code) >= 3 else None
    return None


orders["Lookup Postal Code"] = [
    clean_postal_code(country, postal)
    for country, postal in zip(orders["Country/Region"], orders["Postal Code"])
]

# Query each unique postal code once, not once for every order line.
# On the first run, pgeocode may need internet to download GeoNames data.
lookup = {}
for country, iso in [("United States", "us"), ("Canada", "ca")]:
    codes = sorted(set(
        orders.loc[
            (orders["Country/Region"] == country) &
            orders["Lookup Postal Code"].notna(),
            "Lookup Postal Code",
        ]
    ))
    if not codes:
        continue
    print(f"Looking up {len(codes)} unique codes for {country}...")
    try:
        result = pgeocode.Nominatim(iso).query_postal_code(codes)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {country} postal-code locations. "
            "Check your internet connection and rerun the program."
        ) from exc
    if isinstance(result, pd.Series):
        result = result.to_frame().T
    for code, latitude, longitude in zip(
        codes, result["latitude"], result["longitude"]
    ):
        if pd.notna(latitude) and pd.notna(longitude):
            lookup[(country, code)] = (float(latitude), float(longitude))

keys = list(zip(orders["Country/Region"], orders["Lookup Postal Code"]))
orders["Destination Latitude"] = [
    lookup[key][0] if key in lookup else np.nan for key in keys
]
orders["Destination Longitude"] = [
    lookup[key][1] if key in lookup else np.nan for key in keys
]


def haversine_km(origin_lat, origin_lon, dest_lat, dest_lon):
    """Vectorized great-circle distance (kilometres)."""
    lat1 = np.radians(origin_lat)
    lon1 = np.radians(origin_lon)
    lat2 = np.radians(dest_lat)
    lon2 = np.radians(dest_lon)
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    a = (np.sin(delta_lat / 2) ** 2 +
         np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


orders["Current Straight-Line Distance (km)"] = haversine_km(
    orders["Factory Latitude"], orders["Factory Longitude"],
    orders["Destination Latitude"], orders["Destination Longitude"],
)

options = {}
for factory in factories.itertuples(index=False):
    options[factory.Factory] = haversine_km(
        factory.Latitude, factory.Longitude,
        orders["Destination Latitude"], orders["Destination Longitude"],
    )
comparison = pd.DataFrame(options, index=orders.index)
valid = orders["Destination Latitude"].notna() & orders["Destination Longitude"].notna()
orders["Closest Factory (Distance Only)"] = pd.NA
orders.loc[valid, "Closest Factory (Distance Only)"] = comparison.loc[valid].idxmin(axis=1)
orders["Closest Distance (km)"] = comparison.min(axis=1)
orders["Possible Straight-Line Saving (km)"] = (
    orders["Current Straight-Line Distance (km)"] - orders["Closest Distance (km)"]
).clip(lower=0)

save_path = data_dir / "shipping_distances.csv"
orders.to_csv(save_path, index=False)

valid_orders = orders.loc[valid].copy()
summary = valid_orders.groupby("Factory", as_index=False).agg(
    Order_Lines=("Row ID", "size"),
    Average_Straight_Line_Distance_km=("Current Straight-Line Distance (km)", "mean"),
    Total_Potential_Straight_Line_Saving_km=("Possible Straight-Line Saving (km)", "sum"),
)
summary.to_csv(outputs / "distance_summary.csv", index=False)

if not summary.empty:
    sorted_summary = summary.sort_values("Average_Straight_Line_Distance_km")
    plt.figure(figsize=(10, 5))
    plt.barh(sorted_summary["Factory"], sorted_summary["Average_Straight_Line_Distance_km"])
    plt.title("Average Factory-to-Destination Straight-Line Distance")
    plt.xlabel("Approximate distance (km) — not road distance")
    plt.tight_layout()
    plt.savefig(outputs / "distance_by_factory.png", dpi=150)
    plt.close()

print("\nDistance analysis completed!")
print(f"Total order lines: {len(orders)}")
print(f"Destinations resolved: {valid.sum()}")
print(f"Destinations not resolved: {(~valid).sum()}")
print("Saved: data/shipping_distances.csv")
print("Saved: outputs/distance_summary.csv")
if not summary.empty:
    print("Saved: outputs/distance_by_factory.png")
print("NOTE: Closest factory is geographic only; it is NOT yet a feasible reallocation recommendation.")
