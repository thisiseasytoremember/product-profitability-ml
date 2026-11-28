import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

st.set_page_config(page_title="Product Profitability & Production Planner", layout="wide")
st.title("Product Profitability Analysis and Production Optimization")

uploaded_file = st.file_uploader("Upload yearly product CSV (e.g., 2026 record)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if "year" in df.columns:
        years = sorted(df["year"].dropna().unique())
        selected_year = st.selectbox("Select Year", years, index=len(years) - 1)
        df = df[df["year"] == selected_year].copy()

    product_map = {"A": 0, "B": 1, "C": 2}
    df["prod_code"] = df["product"].map(product_map).fillna(3)

    cols = ["prod_code", "income", "profit", "units_sold"]
    x = df[cols]
    y = df["recommended_units"]

    m = KNeighborsRegressor(n_neighbors=min(2, len(df)))
    if len(df) >= 5:
        X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=40)
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        st.caption(f"Model R2 Score: {r2_score(y_test, y_pred):.2f}")
    else:
        m.fit(x, y)

    df["pred_units"] = m.predict(x).round().astype(int)

    summary = df.groupby("product", as_index=False).agg({
        "income": "sum",
        "profit": "sum",
        "units_sold": "sum",
        "pred_units": "mean"
    })
    summary["pred_units"] = summary["pred_units"].round().astype(int)
    summary = summary.sort_values("profit", ascending=False).reset_index(drop=True)

    tiers = {
        0: ("Cluster 1 (Top Profit)", "Increase Manufacturing"),
        1: ("Cluster 2 (Moderate)", "Maintain Production"),
        2: ("Cluster 3 (Low / No Sales)", "Decommission")
    }
    summary["cluster"] = [tiers.get(i, ("Cluster 3", "Decommission"))[0] for i in range(len(summary))]
    summary["action"] = [tiers.get(i, ("Cluster 3", "Decommission"))[1] for i in range(len(summary))]
    summary["final_units"] = summary.apply(
        lambda r: 0 if r["action"] == "Decommission" else int(r["pred_units"]), axis=1
    )

    cluster_map = dict(zip(summary["product"], summary["cluster"]))
    df["cluster"] = df["product"].map(cluster_map)

    st.subheader("X-Y Cluster Graph (Units Sold vs. Profit)")
    fig_c, ax_c = plt.subplots(figsize=(8, 4.5))
    colors = {"A": "green", "B": "blue", "C": "red"}
    for prod in ["A", "B", "C"]:
        sub = df[df["product"] == prod]
        if not sub.empty:
            c_label = sub["cluster"].iloc[0]
            ax_c.scatter(
                sub["units_sold"],
                sub["profit"],
                label=f"Product {prod} — {c_label}",
                color=colors.get(prod, "gray"),
                alpha=0.75
            )
    ax_c.set_title("Product Clusters (Units Sold vs. Profit)")
    ax_c.set_xlabel("Units Sold")
    ax_c.set_ylabel("Profit")
    ax_c.grid(True)
    ax_c.legend()
    plt.tight_layout()
    st.pyplot(fig_c)

    st.subheader("Product Overview")
    selected_prod = st.radio(
        "Click a product to view detailed graphs & breakdown:",
        ["A", "B", "C"],
        horizontal=True
    )

    prod_row = summary[summary["product"] == selected_prod]
    if not prod_row.empty:
        r = prod_row.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Profit", f"{r['profit']:,.0f}")
        c2.metric("Units Sold", f"{r['units_sold']:,.0f}")
        c3.metric("Decision", r["action"])
        c4.metric("Manufacture Units", f"{r['final_units']}")
        st.info(f"**{r['cluster']}** — {r['action']}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader(f"Product {selected_prod} Trend")
        p_df = df[df["product"] == selected_prod].reset_index(drop=True)
        x_axis = p_df["month"] if "month" in p_df.columns else p_df.index + 1

        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(x_axis, p_df["profit"], marker="o", label="Profit")
        ax1.plot(x_axis, p_df["units_sold"], marker="s", label="Units Sold")
        ax1.set_title(f"Product {selected_prod} Performance")
        ax1.set_xlabel("Period")
        ax1.set_ylabel("Value")
        ax1.grid(True)
        ax1.legend()
        plt.tight_layout()
        st.pyplot(fig1)

    with col_right:
        st.subheader("Profit Share Across Products")
        pie_df = summary[summary["profit"] > 0]
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        if not pie_df.empty:
            ax2.pie(
                pie_df["profit"],
                labels=pie_df["product"],
                autopct="%1.1f%%",
                startangle=90
            )
        else:
            ax2.text(0.5, 0.5, "No positive profit data", ha="center", va="center")
        ax2.set_title("Profit Share (Pie Chart)")
        plt.tight_layout()
        st.pyplot(fig2)

    st.subheader("All Products Summary")
    st.dataframe(summary, use_container_width=True)
