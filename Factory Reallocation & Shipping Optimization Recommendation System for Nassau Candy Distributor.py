from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

st.set_page_config(
    page_title="Nassau Candy | Factory Optimization",
    page_icon="🍬",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_data():
    order_path = DATA / "shipping_distances.csv"
    factory_path = DATA / "factory_locations.csv"
    if not order_path.exists() or not factory_path.exists():
        missing = [str(p.relative_to(ROOT)) for p in (order_path, factory_path) if not p.exists()]
        raise FileNotFoundError("Missing input(s): " + ", ".join(missing))

    orders = pd.read_csv(order_path, dtype={"Postal Code": "string"})
    factories = pd.read_csv(factory_path)
    required_orders = {
        "Product Name", "Factory", "Region", "Ship Mode", "Row ID",
        "Destination Latitude", "Destination Longitude",
        "Current Straight-Line Distance (km)",
    }
    required_factories = {"Factory", "Latitude", "Longitude"}
    missing_orders = required_orders - set(orders.columns)
    missing_factories = required_factories - set(factories.columns)
    if missing_orders or missing_factories:
        raise ValueError(
            f"Missing columns. Orders: {sorted(missing_orders)}; "
            f"Factories: {sorted(missing_factories)}"
        )

    for col in ("Destination Latitude", "Destination Longitude", "Current Straight-Line Distance (km)"):
        orders[col] = pd.to_numeric(orders[col], errors="coerce")
    for col in ("Latitude", "Longitude"):
        factories[col] = pd.to_numeric(factories[col], errors="coerce")

    valid = (
        orders["Destination Latitude"].between(-90, 90)
        & orders["Destination Longitude"].between(-180, 180)
        & orders["Current Straight-Line Distance (km)"].ge(0)
        & orders["Product Name"].notna()
        & orders["Factory"].notna()
    )
    orders["Coordinates Valid"] = valid
    if factories[["Latitude", "Longitude"]].isna().any().any():
        raise ValueError("Factory locations contain invalid coordinates")
    return orders, factories


def haversine_km(source_lat, source_lon, destination_lat, destination_lon):
    lat1 = np.radians(float(source_lat))
    lon1 = np.radians(float(source_lon))
    lat2 = np.radians(destination_lat.astype(float))
    lon2 = np.radians(destination_lon.astype(float))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def scenario_table(rows, factories):
    """Recalculate distances for currently selected historical order lines."""
    current_factory = rows["Factory"].mode().iloc[0]
    current_distance = float(rows["Current Straight-Line Distance (km)"].mean())
    lat = rows["Destination Latitude"].to_numpy(dtype=float)
    lon = rows["Destination Longitude"].to_numpy(dtype=float)
    results = []
    for f in factories.itertuples(index=False):
        avg_distance = float(np.mean(haversine_km(f.Latitude, f.Longitude, lat, lon)))
        saving = current_distance - avg_distance
        results.append({
            "Factory": f.Factory,
            "Average distance (km)": avg_distance,
            "Distance change (km saved)": saving,
            "Distance reduction (%)": 100 * saving / current_distance if current_distance > 0 else 0.0,
            "Assignment": "Current" if f.Factory == current_factory else "Hypothetical",
        })
    result = pd.DataFrame(results)
    return result.sort_values("Average distance (km)").reset_index(drop=True), current_factory, current_distance


st.title("🍬 Nassau Candy — Factory Optimization")
st.caption("Interactive geographic what-if simulator | Using historical order destinations")
st.warning(
    "All alternative factory assignments are hypothetical. Distances are straight-line estimates, "
    "not actual road routes. Product manufacturing ability, capacity, lead time, cost and profit are unverified."
)

try:
    orders, factories = load_data()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.info("Keep app.py in the main project folder, beside the data and outputs folders. Run the earlier distance scripts first.")
    st.stop()

st.sidebar.header("Simulation filters")
products = sorted(orders["Product Name"].dropna().unique().tolist())
product = st.sidebar.selectbox("Product", products)
regions = sorted(orders["Region"].dropna().unique().tolist())
region = st.sidebar.selectbox("Destination region", ["All regions"] + regions)
ship_modes = sorted(orders["Ship Mode"].dropna().unique().tolist())
ship_mode = st.sidebar.selectbox("Historical ship mode", ["All modes"] + ship_modes)

st.sidebar.divider()
st.sidebar.subheader("Optional what-if cost assumptions")
st.sidebar.caption("These are USER-ENTERED assumptions, not Nassau Candy's real costs.")
cost_per_km = st.sidebar.number_input("Assumed cost per straight-line km ($ / order line)",
                                      min_value=0.0, value=0.0, step=0.10, format="%.2f")
switch_cost = st.sidebar.number_input("Extra cost per order line if factory changes ($)",
                                      min_value=0.0, value=0.0, step=1.0, format="%.2f")
priority = st.sidebar.slider("Optimization weight: distance (%)", min_value=0, max_value=100, value=100, step=5)
st.sidebar.caption("A cost-proxy ranking is enabled only when you enter a positive assumed $/km rate.")

filtered = orders.loc[(orders["Product Name"] == product) & (orders["Coordinates Valid"])].copy()
if region != "All regions":
    filtered = filtered[filtered["Region"] == region]
if ship_mode != "All modes":
    filtered = filtered[filtered["Ship Mode"] == ship_mode]
if filtered.empty:
    st.info("No valid historical orders match those filters. Choose another region or ship mode.")
    st.stop()

scenarios, current_factory, current_distance = scenario_table(filtered, factories)
alternatives = scenarios[(scenarios["Assignment"] != "Current") & (scenarios["Distance change (km saved)"] > 0)]
best = alternatives.iloc[0] if not alternatives.empty else None
if cost_per_km > 0:
    baseline_proxy = current_distance * cost_per_km
    scenarios["Assumed cost proxy ($/line)"] = (
        scenarios["Average distance (km)"] * cost_per_km
        + np.where(scenarios["Assignment"].eq("Current"), 0, switch_cost)
    )
    scenarios["Assumed saving ($/line)"] = baseline_proxy - scenarios["Assumed cost proxy ($/line)"]
    baseline_cost = max(baseline_proxy, 0.00001)
    distance_ratio = scenarios["Distance change (km saved)"] / max(current_distance, 0.00001)
    cost_ratio = scenarios["Assumed saving ($/line)"] / baseline_cost
    scenarios["Illustrative weighted score"] = priority / 100 * distance_ratio + (1 - priority / 100) * cost_ratio
    viable = scenarios[scenarios["Assignment"] != "Current"]
    ranked = viable.sort_values("Illustrative weighted score", ascending=False)
else:
    ranked = scenarios[scenarios["Assignment"] != "Current"].sort_values("Distance change (km saved)", ascending=False)

left, middle, right, fourth = st.columns(4)
left.metric("Historical order lines", f"{len(filtered):,}")
middle.metric("Current factory", current_factory)
right.metric("Current avg distance", f"{current_distance:,.1f} km")
fourth.metric("Possible reduction", f"{best['Distance change (km saved)']:,.1f} km" if best is not None else "0 km")

overview_tab, simulator_tab, candidates_tab, risk_tab = st.tabs([
    "Factory comparison", "What-if simulator", "Geographic candidates", "Risk & data quality"
])

with overview_tab:
    st.subheader("Average distance from each factory")
    chart_data = scenarios.copy()
    chart = px.bar(
        chart_data,
        x="Factory", y="Average distance (km)", color="Assignment",
        text="Average distance (km)",
        color_discrete_map={"Current": "#64748b", "Hypothetical": "#3b82f6"},
    )
    chart.update_traces(texttemplate="%{text:.0f} km", textposition="outside")
    chart.update_layout(yaxis_title="Straight-line km", xaxis_title=None, legend_title=None)
    st.plotly_chart(chart, use_container_width=True)
    st.dataframe(scenarios[["Factory", "Assignment", "Average distance (km)",
                            "Distance change (km saved)", "Distance reduction (%)"]]
                 .round(2), use_container_width=True, hide_index=True)
    st.caption("Negative savings mean the alternative factory is farther away. Ship mode filters historical orders only; no lead-time prediction is made.")

with simulator_tab:
    st.subheader("Current vs. selected alternative")
    alternative_name = st.selectbox("Select alternative factory", [x for x in factories["Factory"] if x != current_factory])
    comparison = scenarios.set_index("Factory").loc[alternative_name]
    a, b, c = st.columns(3)
    a.metric("Current", f"{current_distance:,.1f} km")
    b.metric("Alternative", f"{comparison['Average distance (km)']:,.1f} km")
    c.metric("Potential change", f"{comparison['Distance change (km saved)']:,.1f} km saved",
             f"{comparison['Distance reduction (%)']:.1f}% distance reduction")
    if comparison["Distance change (km saved)"] <= 0:
        st.info("This alternative does not reduce average straight-line distance for the current filters.")
    if cost_per_km > 0:
        st.markdown("**Illustrative cost sensitivity (not a profit prediction)**")
        st.metric("Assumed cost saving per historical order line",
                  f"${comparison['Assumed saving ($/line)']:,.2f}")
        st.caption("Assumptions: $/km × straight-line km, plus extra switching cost; excludes all real production, freight, inventory and fixed costs.")
    else:
        st.info("Profit impact cannot be calculated from the available logistics data. Enter an assumed rate in the sidebar only if you want an illustrative cost sensitivity.")

with candidates_tab:
    st.subheader("Ranked alternatives for current selection")
    if priority != 100 and cost_per_km == 0:
        st.info("A profit-based score is unavailable. Ranking uses distance only until an assumed cost rate is entered.")
    display_cols = ["Factory", "Average distance (km)", "Distance change (km saved)", "Distance reduction (%)"]
    if cost_per_km > 0:
        display_cols += ["Assumed saving ($/line)", "Illustrative weighted score"]
    st.dataframe(ranked[display_cols].round(2), use_container_width=True, hide_index=True)
    st.caption("Ranking candidates does not establish whether a factory can manufacture the product or meet capacity constraints.")

    candidates_path = OUTPUTS / "geographical_reallocation_candidates.csv"
    if candidates_path.exists():
        st.subheader("Project-wide product-level geographic candidates")
        candidates = pd.read_csv(candidates_path)
        st.dataframe(candidates.head(20), use_container_width=True, hide_index=True)
        st.download_button("Download candidate CSV", candidates.to_csv(index=False),
                           file_name="geographical_reallocation_candidates.csv", mime="text/csv")

with risk_tab:
    st.subheader("What is verified — and what is not")
    st.write(f"Valid coordinate coverage: **{orders['Coordinates Valid'].mean() * 100:.1f}%** of order lines.")
    st.write("**Supported:** historical product assignment, order quantities, destination locations, estimated straight-line distance.")
    st.write("**Not yet supported:** live delivery times, carrier routing, factory production capacity, cross-factory manufacturability, real shipping rates, or verified profit impact.")
    st.warning("All order dates and shipment dates require quality review before training a lead-time model. Do not claim that this dashboard predicts actual delivery speed.")
    st.info("Next phase: obtain or validate the shipment dates, production capability, capacity limits and actual shipping-cost data. Then train/evaluate predictive models and implement feasibility-aware optimization.")

st.divider()
st.caption("M.Sc. IT project prototype • Nassau Candy Distributor • Geographic scenario analysis only")
