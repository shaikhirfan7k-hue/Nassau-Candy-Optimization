from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project = Path(__file__).resolve().parent
input_file = project / "data" / "cleaned_nassau.csv"
data_dir = project / "data"
output_dir = project / "outputs"
output_dir.mkdir(exist_ok=True)

df = pd.read_csv(input_file)

product_factory = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory",
}

factory_coords = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}

df["Factory"] = df["Product Name"].astype(str).str.strip().map(product_factory)
unknown = sorted(df.loc[df["Factory"].isna(), "Product Name"].unique())
if unknown:
    raise ValueError(f"Unmapped product names: {unknown}")

df["Factory Latitude"] = df["Factory"].map(lambda name: factory_coords[name][0])
df["Factory Longitude"] = df["Factory"].map(lambda name: factory_coords[name][1])

factory_table = pd.DataFrame([
    {"Factory": name, "Latitude": coords[0], "Longitude": coords[1]}
    for name, coords in factory_coords.items()
])
factory_table.to_csv(data_dir / "factory_locations.csv", index=False)
df.to_csv(data_dir / "factory_mapped_nassau.csv", index=False)

summary = df.groupby("Factory", as_index=False).agg(
    Order_Lines=("Row ID", "size"),
    Total_Sales=("Sales", "sum"),
    Gross_Profit=("Gross Profit", "sum"),
)
summary.to_csv(output_dir / "factory_summary.csv", index=False)

plot_data = summary.sort_values("Total_Sales")
plt.figure(figsize=(10, 5))
plt.barh(plot_data["Factory"], plot_data["Total_Sales"])
plt.title("Historical Sales by Current Factory")
plt.xlabel("Total Sales")
plt.tight_layout()
plt.savefig(output_dir / "sales_by_factory.png", dpi=150)
plt.close()

# Graph 2: Factory coordinate plot (not customer-shipping routes).
plt.figure(figsize=(10, 6))
plt.scatter(factory_table["Longitude"], factory_table["Latitude"], s=120)
for _, row in factory_table.iterrows():
    plt.annotate(row["Factory"], (row["Longitude"], row["Latitude"]),
                 xytext=(6, 6), textcoords="offset points")
plt.title("Factory Locations (Latitude and Longitude)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / "factory_locations.png", dpi=150)
plt.close()

print("Factory mapping complete!")
print("Unmapped products:", len(unknown))
print(summary[["Factory", "Order_Lines"]].to_string(index=False))
print("\nFiles saved in data/ and outputs/")
