from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

source = DATA_DIR / "shipping_distances.csv"
if not source.exists():
    raise FileNotFoundError(
        f"Missing {source}. Run shipping_distance.py first."
    )

df = pd.read_csv(source, dtype={"Postal Code": "string"})

# Check that the postal-code lookup produced real geographic variation,
# not an accidentally repeated placeholder coordinate.
coord_cols = ["Destination Latitude", "Destination Longitude"]
for col in coord_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
geo_valid = (
    df[coord_cols].notna().all(axis=1)
    & df["Destination Latitude"].between(-90, 90)
    & df["Destination Longitude"].between(-180, 180)
)
unique_destinations = df.loc[geo_valid, coord_cols].drop_duplicates().shape[0]
print(f"Unique destination coordinate pairs: {unique_destinations}")
if unique_destinations < 10:
    raise ValueError(
        "Too few distinct destination coordinates for route clustering. "
        "Inspect the postal-code lookup in shipping_distance.py before continuing. "
        "'Destinations resolved' alone does not prove the lookup is correct."
    )

features = [
    "Current Straight-Line Distance (km)",
    "Possible Straight-Line Saving (km)",
]
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")
valid = (
    geo_valid
    & df[features].notna().all(axis=1)
    & (df[features] >= 0).all(axis=1)
)
clean = df.loc[valid].copy()
if len(clean) < 3 or len(clean[features].drop_duplicates()) < 3:
    raise ValueError("Not enough distinct valid routes to create three clusters.")

# Scale the two distance-based features before K-Means.
scaler = StandardScaler()
scaled = scaler.fit_transform(clean[features])
model = KMeans(n_clusters=3, random_state=42, n_init=10)
clean["Route Cluster"] = model.fit_predict(scaled) + 1

# Preserve every original row; unresolvable routes are left unclustered.
df["Route Cluster"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
df.loc[clean.index, "Route Cluster"] = clean["Route Cluster"].astype("Int64")
df.to_csv(DATA_DIR / "clustered_routes.csv", index=False)

summary = (
    clean.groupby("Route Cluster", as_index=False)
    .agg(
        Order_Lines=("Row ID", "size"),
        Avg_Current_Distance_km=(features[0], "mean"),
        Avg_Geographic_Saving_Potential_km=(features[1], "mean"),
    )
    .sort_values("Route Cluster")
)
summary = summary.round(2)
summary.to_csv(OUTPUT_DIR / "route_cluster_summary.csv", index=False)

# Product-based geographic opportunity summary, not confirmed recommendations.
product_summary = (
    clean.groupby(["Product Name", "Factory"], as_index=False)
    .agg(
        Order_Lines=("Row ID", "size"),
        Avg_Current_Distance_km=(features[0], "mean"),
        Avg_Geographic_Saving_Potential_km=(features[1], "mean"),
    )
    .sort_values("Avg_Geographic_Saving_Potential_km", ascending=False)
)
product_summary = product_summary.round(2)
product_summary.to_csv(OUTPUT_DIR / "product_distance_opportunities.csv", index=False)

# For readability, plot at most 3,000 order lines, preserving actual values.
plot_df = clean.sample(n=min(3000, len(clean)), random_state=42)
plt.figure(figsize=(10, 6))
for cluster_id, group in plot_df.groupby("Route Cluster"):
    plt.scatter(
        group[features[0]],
        group[features[1]],
        s=12,
        alpha=0.45,
        label=f"Cluster {cluster_id}",
    )
plt.xlabel("Current straight-line distance (km)")
plt.ylabel("Potential straight-line distance saving (km)")
plt.title("Nassau Candy — Distance-Based Route Clusters")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "route_clusters.png", dpi=150)
plt.close()

print("\nRoute clustering completed!")
print(f"Total order lines: {len(df)}")
print(f"Routes included in clustering: {len(clean)}")
print(f"Routes excluded: {len(df) - len(clean)}")
print("\nDistance-based cluster summary:")
print(summary.to_string(index=False))
print("\nSaved: data/clustered_routes.csv")
print("Saved: outputs/route_cluster_summary.csv")
print("Saved: outputs/product_distance_opportunities.csv")
print("Saved: outputs/route_clusters.png")
print("\nIMPORTANT: Clusters show geography only, not shipping speed, congestion, or feasible factory changes.")
