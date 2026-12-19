
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
project = Path(__file__).resolve().parent
data_path = project / "data" / "cleaned_nassau.csv"
output = project / "outputs"
output.mkdir(exist_ok=True)

# Load prepared dataset
df = pd.read_csv(data_path)

sns.set_theme(style="whitegrid")

# GRAPH 1: Total Sales by Division
sales = df.groupby("Division")["Sales"].sum()
sales = sales.sort_values(ascending=False)

plt.figure(figsize=(8, 5))
sales.plot(kind="bar", color="skyblue")
plt.title("Total Sales by Division")
plt.xlabel("Division")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(output / "sales_by_division.png")
plt.close()

print("Graph 1 saved successfully!")

# GRAPH 2: Gross Profit by Division
profit = df.groupby("Division")["Gross Profit"].sum()
profit = profit.sort_values(ascending=False)

plt.figure(figsize=(8, 5))
profit.plot(kind="bar", color="lightgreen")
plt.title("Gross Profit by Division")
plt.xlabel("Division")
plt.ylabel("Gross Profit")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(output / "profit_by_division.png")
plt.close()

print("Graph 2 saved successfully!")

# GRAPH 3: Top 10 Products by Sales
top_products = (
    df.groupby("Product Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 6))
top_products.sort_values().plot(
    kind="barh", color="orange"
)
plt.title("Top 10 Products by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product Name")
plt.tight_layout()
plt.savefig(output / "top_10_products.png")
plt.close()

print("Graph 3 saved successfully!")
print("\nEDA completed successfully!")
