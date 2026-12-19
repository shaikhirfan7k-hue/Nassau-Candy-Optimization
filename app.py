from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from shipping_time_simulation import compare_factories

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

st.set_page_config(
    page_title="Nassau Candy | Factory Optimization",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded",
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


def simulator_page(orders, factories):
    st.header("Factory Optimization Simulator")
    st.caption("Compare all factories for a selected product and historical destination group.")
    st.sidebar.header("Simulation filters")
    products = sorted(orders["Product Name"].dropna().unique().tolist())
    product = st.sidebar.selectbox("Product", products)
    regions = sorted(orders["Region"].dropna().unique().tolist())
    region = st.sidebar.selectbox("Destination region", ["All regions"] + regions)
    ship_modes = sorted(orders["Ship Mode"].dropna().unique().tolist())
    ship_mode = st.sidebar.selectbox("Historical ship mode", ["All modes"] + ship_modes)

    simulation_ship_mode = st.sidebar.selectbox(
        "Shipping mode for time simulation",
        [
            "Standard Class",
            "Second Class",
            "First Class",
            "Same Day"
        ]
    )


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
        return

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
        viable = scenarios.copy()
        ranked = viable.sort_values("Illustrative weighted score", ascending=False)
    else:
        ranked = scenarios.sort_values("Distance change (km saved)", ascending=False)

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
    
        # Hypothetical shipping-time simulation
        time_comparison = compare_factories(
            current_km=current_distance,
            proposed_km=comparison["Average distance (km)"],
            ship_mode=simulation_ship_mode
        )

        st.markdown("### Hypothetical Shipping-Time Simulation")

        t1, t2, t3 = st.columns(3)

        t1.metric(
            "Current estimated time",
            f"{time_comparison['Current Estimated Days']:.2f} days"
        )

        t2.metric(
            "Alternative estimated time",
            f"{time_comparison['Proposed Estimated Days']:.2f} days"
        )

        t3.metric(
            "Estimated time saved",
            f"{time_comparison['Estimated Days Saved']:.2f} days"
        )

        st.caption(
            "Illustrative shipping-time estimates based on straight-line "
            "distance and assumed shipping speeds. "
            "Not validated delivery-time predictions."
        )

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
        st.subheader("Ranked options for current selection (including current factory)")
        if priority != 100 and cost_per_km == 0:
            st.info("A profit-based score is unavailable. Ranking uses distance only until an assumed cost rate is entered.")
        display_cols = ["Factory", "Assignment", "Average distance (km)", "Distance change (km saved)", "Distance reduction (%)"]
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


def geographic_candidates_page():
    st.header("Factory Reallocation Recommendations")

    recommendation_file = OUTPUTS / "recommendation_risk_analysis.csv"

    if recommendation_file.exists():
        recommendations = pd.read_csv(recommendation_file)

        st.success("Recommendation analysis loaded successfully!")

        st.subheader("Ranked Factory Recommendations")
        st.dataframe(recommendations, use_container_width=True)

        st.warning(
            "These recommendations are based on geographical distance "
            "and historical order evidence only. Actual shipping lead "
            "times, factory feasibility, and profit impact are unverified."
        )
    else:
        st.error(
            "Recommendation report not found. "
            "Run recommendation_risk_analysis.py first."
        )

    st.subheader("Legacy distance vs. cost sensitivity")

    priority = st.slider(
        "Optimization priority: Distance efficiency vs. cost savings",
        min_value=0,
        max_value=100,
        value=50,
        step=10,
        help="0 = prioritize distance reduction; "
             "100 = prioritize illustrative cost savings"
    )

    st.caption(
        "This is a scenario simulator. Actual shipping costs, "
        "lead times and profit impacts are not verified."
    )

    if recommendation_file.exists():
        scenario = recommendations.copy()

        required = {
            "Avg_Current_Distance_km",
            "Avg_Scenario_Distance_km",
            "Order_Lines"
        }

        if required.issubset(scenario.columns):
            scenario["Distance_Saved_km"] = (
                scenario["Avg_Current_Distance_km"]
                - scenario["Avg_Scenario_Distance_km"]
            ).clip(lower=0)

            cost_per_km = st.number_input(
                "Assumed shipping cost per km ($)",
                min_value=0.0,
                value=0.50,
                step=0.10
            )

            switching_cost = st.number_input(
                "Assumed switching cost per order line ($)",
                min_value=0.0,
                value=20.0,
                step=5.0
            )

            scenario["Illustrative_Net_Savings_USD"] = (
                scenario["Distance_Saved_km"]
                * scenario["Order_Lines"]
                * cost_per_km
                - scenario["Order_Lines"] * switching_cost
            )

            def normalize(values):
                values = values.astype(float)
                span = values.max() - values.min()
                if span == 0:
                    return pd.Series(0.0, index=values.index)
                return (values - values.min()) / span

            distance_score = normalize(
                scenario["Distance_Saved_km"]
            )
            savings_score = normalize(
                scenario["Illustrative_Net_Savings_USD"]
            )

            scenario["Priority_Score"] = (
                (100 - priority) / 100 * distance_score
                + priority / 100 * savings_score
            )

            scenario = scenario.sort_values(
                "Priority_Score", ascending=False
            )

            st.subheader("Scenario-Based Recommendation Ranking")

            st.dataframe(
                scenario[
                    [
                        "Product Name",
                        "Alternative Factory",
                        "Distance_Saved_km",
                        "Illustrative_Net_Savings_USD",
                        "Priority_Score"
                    ]
                ],
                use_container_width=True
            )

            st.warning(
                "Cost figures are hypothetical, not actual profit "
                "predictions. Factory feasibility and lead times "
                "require further validation."
            )
        else:
            st.error(
                "Required distance or order-count columns "
                "are missing from the recommendation CSV."
            )


def risk_page():
    st.header("Risk & Profit Impact Analysis")

    risk_file = OUTPUTS / "recommendation_risk_analysis.csv"

    if risk_file.exists():
        risk_df = pd.read_csv(risk_file)

        required = {
            "Product Name",
            "Alternative Factory",
            "Order_Lines",
            "Avg_Current_Distance_km",
            "Avg_Scenario_Distance_km",
        }

        if not required.issubset(risk_df.columns):
            st.error(
                "Required columns are missing: "
                + ", ".join(sorted(required - set(risk_df.columns)))
            )
        else:
            risk_df = risk_df.copy()

            for col in [
                "Order_Lines",
                "Avg_Current_Distance_km",
                "Avg_Scenario_Distance_km",
            ]:
                risk_df[col] = pd.to_numeric(
                    risk_df[col], errors="coerce"
                )

            risk_df = risk_df.dropna(subset=list(required - {
                "Product Name", "Alternative Factory"
            }))

            # Evidence risk based on historical order-line count
            def evidence_risk(count):
                if count < 10:
                    return "High"
                elif count < 100:
                    return "Medium"
                return "Low"

            risk_df["Data_Evidence_Risk"] = (
                risk_df["Order_Lines"].apply(evidence_risk)
            )

            risk_df["Distance_Saved_km"] = (
                risk_df["Avg_Current_Distance_km"]
                - risk_df["Avg_Scenario_Distance_km"]
            )

            st.subheader("Financial Sensitivity Assumptions")

            cost_per_km = st.number_input(
                "Assumed cost per straight-line km ($ / order line)",
                min_value=0.0,
                value=0.50,
                step=0.10,
                key="risk_cost_km"
            )

            switching_cost = st.number_input(
                "Assumed switching cost per order line ($)",
                min_value=0.0,
                value=20.0,
                step=5.0,
                key="risk_switch_cost"
            )

            risk_df["Illustrative_Net_Savings_USD"] = (
                risk_df["Distance_Saved_km"]
                * risk_df["Order_Lines"]
                * cost_per_km
                - risk_df["Order_Lines"] * switching_cost
            )

            risk_df["Financial_Scenario_Status"] = np.where(
                risk_df["Illustrative_Net_Savings_USD"] < 0,
                "Negative illustrative savings",
                "Non-negative illustrative savings"
            )

            risk_df["Decision_Status"] = np.where(
                risk_df["Data_Evidence_Risk"] == "High",
                "Insufficient historical evidence",
                "Requires operational validation"
            )

            st.subheader("Risk Overview")

            c1, c2, c3 = st.columns(3)

            c1.metric("Scenarios", len(risk_df))
            c2.metric(
                "High Evidence Risk",
                int((risk_df["Data_Evidence_Risk"] == "High").sum())
            )
            c3.metric(
                "Negative Savings Scenarios",
                int((risk_df["Illustrative_Net_Savings_USD"] < 0).sum())
            )

            st.subheader("Risk and Financial Impact Table")

            st.dataframe(
                risk_df[
                    [
                        "Product Name",
                        "Alternative Factory",
                        "Order_Lines",
                        "Data_Evidence_Risk",
                        "Distance_Saved_km",
                        "Illustrative_Net_Savings_USD",
                        "Financial_Scenario_Status",
                        "Decision_Status",
                    ]
                ],
                use_container_width=True
            )

            st.subheader("Illustrative Financial Impact")

            chart_df = risk_df.sort_values(
                "Illustrative_Net_Savings_USD",
                ascending=False
            )

            fig = px.bar(
                chart_df,
                x="Product Name",
                y="Illustrative_Net_Savings_USD",
                color="Data_Evidence_Risk",
                hover_data=["Alternative Factory"],
                title="Hypothetical Savings by Product and Evidence Risk"
            )

            st.plotly_chart(fig, use_container_width=True)

            if (risk_df["Data_Evidence_Risk"] == "High").any():
                st.warning(
                    "Some recommendations have fewer than 10 "
                    "historical order lines."
                )

            if (risk_df["Illustrative_Net_Savings_USD"] < 0).any():
                st.error(
                    "Some scenarios produce negative illustrative "
                    "savings under the selected assumptions."
                )

            st.info(
                "Evidence-risk thresholds are illustrative. "
                "All factory reassignments require validation of "
                "manufacturing capability, capacity, actual routes, "
                "shipping lead times and financial impacts. "
                "No scenario is approved for implementation."
            )

    else:
        st.error(
            "Recommendation analysis CSV not found. "
            "Run recommendation_risk_analysis.py first."
        )


def geographic_summary():
    st.header("Executive Summary & Project KPIs")

    st.caption(
        "Geographical factory reassignment analysis based on "
        "historical order destinations."
    )

    summary_file = OUTPUTS / "recommendation_risk_analysis.csv"
    factory_file = DATA / "factory_locations.csv"

    if summary_file.exists():
        summary = pd.read_csv(summary_file)

        required_columns = [
            "Product Name",
            "Current Factory",
            "Alternative Factory",
            "Order_Lines",
            "Avg_Current_Distance_km",
            "Avg_Scenario_Distance_km",
        ]

        missing = [
            col for col in required_columns
            if col not in summary.columns
        ]

        if missing:
            st.error(
                "Missing columns in recommendation report: "
                + ", ".join(missing)
            )
        else:
            summary = summary.copy()

            numeric_cols = [
                "Order_Lines",
                "Avg_Current_Distance_km",
                "Avg_Scenario_Distance_km",
            ]

            for col in numeric_cols:
                summary[col] = pd.to_numeric(
                    summary[col], errors="coerce"
                )

            summary = summary.dropna(
                subset=required_columns
            )

            # Geographic distance improvement
            summary["Distance_Saved_km"] = (
                summary["Avg_Current_Distance_km"]
                - summary["Avg_Scenario_Distance_km"]
            )

            summary["Reduction_Pct"] = np.where(
                summary["Avg_Current_Distance_km"] > 0,
                summary["Distance_Saved_km"]
                / summary["Avg_Current_Distance_km"] * 100,
                np.nan
            )

            # Count distinct products and factories
            products = summary["Product Name"].nunique()

            if factory_file.exists():
                factories = pd.read_csv(factory_file)
                factory_count = len(factories)
            else:
                factory_count = len(
                    set(summary["Current Factory"])
                    | set(summary["Alternative Factory"])
                )

            candidates = len(summary)

            high_risk = int(
                (summary["Order_Lines"] < 10).sum()
            )

            total_lines = summary["Order_Lines"].sum()

            weighted_reduction = (
                (
                    summary["Distance_Saved_km"]
                    * summary["Order_Lines"]
                ).sum()
                /
                (
                    summary["Avg_Current_Distance_km"]
                    * summary["Order_Lines"]
                ).sum()
                * 100
                if (
                    summary["Avg_Current_Distance_km"]
                    * summary["Order_Lines"]
                ).sum() > 0
                else 0
            )

            st.subheader("Project Performance Overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Candidate Products", products)
            c2.metric("Factories Analyzed", factory_count)
            c3.metric("Reassignment Scenarios", candidates)
            c4.metric(
                "Weighted Distance Reduction",
                f"{weighted_reduction:.1f}%"
            )

            c5, c6 = st.columns(2)

            c5.metric(
                "Historical Order Lines in Scenarios",
                f"{total_lines:,.0f}"
            )

            c6.metric(
                "High Evidence Risk Scenarios",
                high_risk
            )

            st.subheader("Geographical Improvement by Product")

            chart_data = summary.sort_values(
                "Reduction_Pct", ascending=False
            )

            fig = px.bar(
                chart_data,
                x="Product Name",
                y="Reduction_Pct",
                color="Alternative Factory",
                title="Potential Straight-Line Distance Reduction (%)",
                labels={
                    "Reduction_Pct": "Distance Reduction (%)"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Executive Interpretation")

            st.write(
                f"The analysis identifies {candidates} geographical "
                f"reassignment scenarios involving {products} products "
                f"and {factory_count} factories."
            )

            st.write(
                f"Across the displayed scenarios, the order-line-weighted "
                f"straight-line distance reduction is "
                f"{weighted_reduction:.1f}%."
            )

            st.write(
                f"{high_risk} scenarios have fewer than 10 historical "
                f"order lines and require additional evidence."
            )

            st.warning(
                "These KPIs describe hypothetical geographical "
                "reassignments, not confirmed operational improvements. "
                "The weighted reduction applies only to the candidate "
                "scenarios, not the entire distribution network. "
                "Factory capacity, production feasibility, actual "
                "shipping lead times, costs and profits remain unverified."
            )

    else:
        st.error(
            "Recommendation report not found. "
            "Run recommendation_risk_analysis.py first."
        )


def model_page():
    st.header("Machine Learning Model Performance")

    model_file = OUTPUTS / "distance_proxy_model_comparison.csv"

    if model_file.exists():
        model_results = pd.read_csv(model_file)

        st.subheader("Regression Model Comparison")
        st.dataframe(model_results, use_container_width=True)

        best_model = model_results.sort_values("MAE_km").iloc[0]

        st.success(
            f"Best Distance Model: {best_model['Model']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE (km)", f"{best_model['MAE_km']:.2f}")
        col2.metric("RMSE (km)", f"{best_model['RMSE_km']:.2f}")
        col3.metric("R² Score", f"{best_model['R2']:.4f}")

        fig = px.bar(
            model_results,
            x="Model",
            y="MAE_km",
            title="Model Comparison — Mean Absolute Error",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "These models predict approximate straight-line geographical "
            "distance, not actual shipping lead time. The target is derived "
            "from coordinates, and results do not validate delivery speed."
        )

    else:
        st.warning("Model comparison CSV not found.")


def profit_page(orders):
    st.header("💰 Profit-Aware Factory Optimization")

    st.caption(
        "Scenario-based shipping efficiency and "
        "financial impact analysis."
    )
  
    profit_file = OUTPUTS / "profit_optimization_scenarios.csv"

    if profit_file.exists():

        all_profit_scenarios = pd.read_csv(profit_file)
        st.caption("Project-wide scenarios, Standard Class assumptions. The product and region filters on the Factory Simulator page do not apply here.")
        with st.expander("Simulation assumptions and scoring"):
            st.write("The saved scenario file was generated using the assumptions in profit_optimization.py. The speed and profit slider reweights estimated time reduction (%) and simulated profit impact as a percentage of historical sales. It may change rankings without changing a product's best factory.")
            st.write("The evidence score is based on historical order count and geographic coverage, not a validated confidence probability. All alternatives require manufacturing and capacity checks.")

        st.subheader("Optimization Priority")

        speed_priority = st.slider(
            "Shipping Speed vs Profit Priority",
            min_value=0,
            max_value=100,
            value=60,
            step=5,
            key="profit_speed_priority"
        )

        speed_weight = speed_priority / 100
        profit_weight = 1 - speed_weight

        a, b = st.columns(2)

        a.metric("Speed Priority", f"{speed_priority}%")
        b.metric("Profit Priority", f"{100-speed_priority}%")

        min_evidence = st.slider(
            "Minimum Scenario Evidence Score",
            min_value=0,
            max_value=100,
            value=0,
            step=5,
            key="minimum_evidence_score"
        )

        all_profit_scenarios["Optimization_Score"] = (
            speed_weight
            * all_profit_scenarios["Lead_Time_Reduction_Pct"]
            + profit_weight
            * all_profit_scenarios["Profit_Impact_Pct"]
        )

        eligible = all_profit_scenarios[
            (
                all_profit_scenarios["Current Factory"]
                != all_profit_scenarios["Alternative Factory"]
            )
            & (all_profit_scenarios["Estimated_Days_Saved"] > 0)
            & (all_profit_scenarios["Conservative_Profit_Impact"] >= 0)
            & (all_profit_scenarios["Scenario_Evidence_Score"] >= min_evidence)
            & (all_profit_scenarios["Optimization_Score"] > 0)
        ].copy()

        profit_df = (
            eligible.sort_values(
                "Optimization_Score",
                ascending=False
            )
            .drop_duplicates(subset="Product Name")
            .reset_index(drop=True)
        )

        profit_df["Rank"] = range(1, len(profit_df) + 1)

        total_products = orders["Product Name"].nunique()


        recommended_products = (
            profit_df["Product Name"].nunique()
        )

        coverage = (
            recommended_products / total_products
        ) * 100

        total_profit = (
            profit_df["Estimated_Profit_Impact"].sum()
        )

        max_reduction = (
            profit_df["Lead_Time_Reduction_Pct"].max()
            if not profit_df.empty else 0
        )

        # KPI cards
        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Recommended Products",
            recommended_products
        )

        k2.metric(
            "Recommendation Coverage",
            f"{coverage:.2f}%"
        )

        k3.metric(
            "Hypothetical Profit Impact",
            f"${total_profit:,.2f}"
        )

        k4.metric(
            "Maximum Estimated Time Reduction",
            f"{max_reduction:.2f}%"
        )

        # Additional decision-support KPIs
        e1, e2, e3 = st.columns(3)
        e1.metric("Mean evidence score", f"{profit_df['Scenario_Evidence_Score'].mean():.1f}/100" if not profit_df.empty else "N/A")
        stable = (profit_df["Conservative_Profit_Impact"] >= 0).mean() * 100 if not profit_df.empty else None
        e2.metric("Non-negative stress-test share", f"{stable:.1f}%" if stable is not None else "N/A")
        e3.metric("Conservative profit impact", f"${profit_df['Conservative_Profit_Impact'].sum():,.2f}")
        st.caption("Stress-test share is calculated only for shortlisted scenarios; non-negative conservative impact is an eligibility rule, not independent proof of profit stability.")

        # Evidence classification
        profit_df["Evidence Level"] = np.select(
            [
                profit_df["Scenario_Evidence_Score"] >= 80,
                profit_df["Scenario_Evidence_Score"] >= 40
            ],
            [
                "High",
                "Medium"
            ],
            default="Low"
        )

        st.subheader("Ranked Factory Recommendations")

        st.dataframe(
            profit_df[
                [
                    "Rank",
                    "Product Name",
                    "Current Factory",
                    "Alternative Factory",
                    "Lead_Time_Reduction_Pct",
                    "Estimated_Profit_Impact",
                    "Conservative_Profit_Impact",
                    "Scenario_Evidence_Score",
                    "Evidence Level",
                    "Financial_Risk"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        if not profit_df.empty:

            # Lead-time reduction chart
            st.subheader("Estimated Shipping Time Reduction")

            fig_time = px.bar(
                profit_df,
                y="Product Name",
                x="Lead_Time_Reduction_Pct",
                orientation="h",
                color="Alternative Factory",
                text_auto=".2f",
                title="Estimated Lead-Time Improvement"
            )

            fig_time.update_layout(
                xaxis_title="Estimated Reduction (%)",
                yaxis_title=None,
                yaxis_autorange="reversed"
            )

            st.plotly_chart(
                fig_time,
                use_container_width=True
            )

            # Financial impact chart
            st.subheader("Estimated Financial Impact")

            fig_profit = px.bar(
                profit_df,
                y="Product Name",
                x="Estimated_Profit_Impact",
                orientation="h",
                color="Alternative Factory",
                text_auto=".2f",
                title="Hypothetical Profit Impact by Product"
            )

            st.plotly_chart(
                fig_profit,
                use_container_width=True
            )

            # Evidence score chart
            st.subheader("Scenario Evidence Score")

            fig_evidence = px.bar(
                profit_df,
                y="Product Name",
                x="Scenario_Evidence_Score",
                orientation="h",
                color="Evidence Level",
                text_auto=True,
                color_discrete_map={
                    "High": "#22c55e",
                    "Medium": "#f59e0b",
                    "Low": "#ef4444"
                }
            )

            fig_evidence.update_layout(
                xaxis_range=[0, 105], yaxis_autorange="reversed"
            )

            st.plotly_chart(
                fig_evidence,
                use_container_width=True
            )

            # Risk warnings
            st.subheader("⚠️ Risk and Evidence Alerts")

            low_evidence = profit_df.loc[profit_df["Evidence Level"] == "Low", "Product Name"].tolist()
            if low_evidence:
                st.warning("Limited historical evidence: " + "; ".join(low_evidence) + ". Further validation required.")
            else:
                st.info("No low-evidence products in the current shortlist. Operational feasibility is still unverified.")

            st.download_button(
                label="Download Profit-Aware Recommendations",
                data=profit_df.to_csv(index=False),
                file_name="profit_aware_recommendations.csv",
                mime="text/csv",
                key="download_profit_recommendations"
            )

        else:

            st.info(
                "No alternative factories satisfy "
                "the current simulation criteria."
            )

        st.info(
            "Shipping times and financial impacts are "
            "hypothetical. Evidence scores are heuristic, "
            "not statistical confidence. Factory capacity "
            "and manufacturing feasibility remain unverified."
        )

    else:

        st.warning(
            "Run profit_optimization.py to generate "
            "profit optimization scenarios."
        )

def executive_overview(orders, factories):
    st.header("Executive Overview")
    st.caption("Decision support • Historical order data and hypothetical factory reassignment")
    a, b, c, d = st.columns(4)
    a.metric("Historical order lines", f"{len(orders):,}")
    b.metric("Products", orders["Product Name"].nunique())
    c.metric("Factories", factories["Factory"].nunique())
    d.metric("Coordinate coverage", f"{orders['Coordinates Valid'].mean():.1%}")
    path = OUTPUTS / "profit_aware_recommendations.csv"
    if path.exists():
        rec = pd.read_csv(path)
        st.subheader("Saved optimization results")
        st.caption("Snapshot from profit_optimization.py, not the live filters on the Profit Optimization page.")
        a, b, c, d = st.columns(4)
        count = rec["Product Name"].nunique()
        a.metric("Candidate products", count)
        b.metric("Recommendation coverage", f"{count / max(orders['Product Name'].nunique(), 1):.2%}")
        c.metric("Hypothetical profit impact", f"${rec['Estimated_Profit_Impact'].sum():,.2f}")
        d.metric("Maximum estimated time saving", f"{rec['Lead_Time_Reduction_Pct'].max():.2f}%" if len(rec) else "N/A")
        if len(rec):
            left, right = st.columns([3, 2])
            with left:
                chart = px.bar(rec.sort_values("Lead_Time_Reduction_Pct"), x="Lead_Time_Reduction_Pct", y="Product Name", orientation="h", title="Estimated time reduction by product", labels={"Lead_Time_Reduction_Pct": "Estimated reduction (%)", "Product Name": ""})
                st.plotly_chart(chart, use_container_width=True)
            with right:
                model_file = OUTPUTS / "distance_proxy_model_comparison.csv"
                if model_file.exists():
                    models = pd.read_csv(model_file)
                    if not models.empty:
                        best = models.sort_values("MAE_km").iloc[0]
                        st.subheader("Best distance model")
                        st.write(best["Model"])
                        st.metric("R² (distance)", f"{best['R2']:.4f}")
                        st.metric("MAE", f"{best['MAE_km']:.2f} km")
                st.caption("Distance model only; shipping days are not ML predictions.")
    else:
        st.info("Run profit_optimization.py to generate the saved optimization snapshot.")
    with st.expander("Detailed geographical executive summary"):
        geographic_summary()


def eda_page(orders):
    st.header("Exploratory Data Analysis")
    st.caption("Historical sales, gross profit and order-line distribution. These are not alternative-factory forecasts.")
    if {"Sales", "Gross Profit"}.issubset(orders.columns):
        a, b, c = st.columns(3)
        sales = pd.to_numeric(orders["Sales"], errors="coerce").sum()
        profit = pd.to_numeric(orders["Gross Profit"], errors="coerce").sum()
        a.metric("Historical sales", f"${sales:,.2f}")
        b.metric("Historical gross profit", f"${profit:,.2f}")
        c.metric("Gross margin", f"{profit/sales:.1%}" if sales else "N/A")
    for label, name in [("Sales by division", "sales_by_division.png"), ("Gross profit by division", "profit_by_division.png"), ("Top 10 products by sales", "top_10_products.png")]:
        path = OUTPUTS / name
        if path.exists():
            st.subheader(label)
            st.image(str(path))
    left, right = st.columns(2)
    with left:
        counts = orders.groupby("Region").size().reset_index(name="Order lines")
        st.plotly_chart(px.bar(counts, x="Region", y="Order lines", title="Order lines by region"), use_container_width=True)
    with right:
        counts = orders.groupby("Ship Mode").size().reset_index(name="Order lines")
        st.plotly_chart(px.bar(counts, x="Ship Mode", y="Order lines", title="Order lines by shipping mode"), use_container_width=True)
    counts = orders.groupby("Product Name").size().reset_index(name="Order lines").sort_values("Order lines")
    st.plotly_chart(px.bar(counts, x="Order lines", y="Product Name", orientation="h", title="Historical evidence by product"), use_container_width=True)


def factory_route_page(orders, factories):
    st.header("Factory & Route Analysis")
    st.caption("Postal-code geography and K-Means distance-based clusters; not confirmed congestion or delays.")
    st.plotly_chart(px.scatter_geo(factories, lat="Latitude", lon="Longitude", hover_name="Factory", scope="north america", title="Factory locations"), use_container_width=True)
    valid = orders.loc[orders["Coordinates Valid"]]
    summary = valid.groupby("Factory", as_index=False).agg(Order_Lines=("Row ID", "size"), Average_Distance_km=("Current Straight-Line Distance (km)", "mean"))
    st.plotly_chart(px.bar(summary, x="Average_Distance_km", y="Factory", orientation="h", title="Average historical straight-line distance"), use_container_width=True)
    st.dataframe(summary.round(2), hide_index=True, use_container_width=True)
    path = OUTPUTS / "route_cluster_summary.csv"
    if path.exists():
        st.subheader("Route cluster summary")
        st.dataframe(pd.read_csv(path), hide_index=True, use_container_width=True)
    else:
        st.info("Run route_clustering.py to generate cluster results.")
    if (OUTPUTS / "route_clusters.png").exists():
        st.image(str(OUTPUTS / "route_clusters.png"))


def information_page(orders):
    st.header("Project Information & Data Quality")
    st.write("Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor — Unified Mentor project.")
    st.subheader("Data quality")
    st.metric("Valid geographic order lines", f"{orders['Coordinates Valid'].sum():,}")
    report = OUTPUTS / "date_quality_report.txt"
    if report.exists():
        st.text(report.read_text(encoding="utf-8"))
    else:
        st.info("Run date_validation.py to generate the date-quality report.")
    st.subheader("Limitations and next steps")
    st.markdown("""- Actual order-to-shipment prediction requires validated order and ship dates.
- Distance is straight-line distance, not a verified road route.
- Alternative factory manufacturability, capacity and logistics costs are unverified.
- Scenario evidence is a heuristic; financial impact and shipping time are simulations.
- Obtain validated operational data before implementing any reallocation.""")


def main():
    st.sidebar.title("🍬 Nassau Candy")
    st.sidebar.caption("Factory & Shipping Decision Support")
    page = st.sidebar.radio("Navigation", [
        "Executive Overview", "Exploratory Data Analysis", "Factory & Route Analysis",
        "ML Model Performance", "Factory Simulator", "Profit Optimization",
        "Risk & Evidence Analysis", "Project Information"
    ])
    st.sidebar.divider()
    st.sidebar.caption("Unified Mentor project | Scenario analysis prototype")
    st.title("Nassau Candy | Factory Optimization")
    st.caption("Analyze · Simulate · Compare · Recommend")
    st.warning("Scenario estimates only. Actual shipping lead times, costs, alternative factory capability and capacity are unverified.")
    try:
        orders, factories = load_data()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.info("Keep app.py beside your existing data and outputs folders and run the data preparation scripts first.")
        st.stop()
    if page == "Executive Overview":
        executive_overview(orders, factories)
    elif page == "Exploratory Data Analysis":
        eda_page(orders)
    elif page == "Factory & Route Analysis":
        factory_route_page(orders, factories)
    elif page == "ML Model Performance":
        model_page()
    elif page == "Factory Simulator":
        simulator_page(orders, factories)
    elif page == "Profit Optimization":
        profit_page(orders)
    elif page == "Risk & Evidence Analysis":
        risk_tab, geo_tab = st.tabs(["Risk & financial sensitivity", "Geographical candidates and legacy ranking"])
        with risk_tab:
            risk_page()
        with geo_tab:
            geographic_candidates_page()
    else:
        information_page(orders)
    st.divider()
    st.caption("Nassau Candy Distributor • Unified Mentor • Decision support prototype")


if __name__ == "__main__":
    main()
