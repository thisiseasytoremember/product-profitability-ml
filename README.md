# Product Profitability Analysis and Production Optimization

An interactive machine learning web application built with **Python**, **Scikit-learn**, and **Streamlit** to analyze annual product sales, income, and profit data and generate actionable manufacturing recommendations.

## Overview
Manufacturing companies often struggle to decide how many units to produce each year due to changing demand and profit margins. This project takes a yearly CSV dataset (`product`, `year`, `month`, `income`, `profit`, `units_sold`, `recommended_units`), trains a **k-Nearest Neighbors (`KNeighborsRegressor`)** model, groups products into three performance clusters, and recommends next-year production quantities:

* **Cluster 1 (Top Profit):** Increase manufacturing units
* **Cluster 2 (Moderate Sales):** Maintain current production level
* **Cluster 3 (Low / No Sales):** Decommission (set production to `0`)

## Features
* **CSV Upload & Year Filter:** Upload yearly records (such as `2026_record.csv`) and filter by year.
* **ML Unit Prediction:** Uses `train_test_split` and `KNeighborsRegressor` with $R^2$ score evaluation.
* **X-Y Cluster Visualization:** Scatter plot mapping `Units Sold` vs. `Profit` across all three product clusters.
* **Product-Level Breakdown:** Switch between Products **A**, **B**, and **C** to inspect total profit, units sold, production decisions, period trends, and profit-share pie charts.

## Tech Stack
* **Language:** Python
* **Data & Machine Learning:** Pandas, Scikit-learn (`KNeighborsRegressor`, `train_test_split`, `r2_score`)
* **Visualization:** Matplotlib
* **Web App & Deployment:** Streamlit, Streamlit Community Cloud

## Project Structure
```text
├── app.py              # Main Streamlit application
├── 2026_record.csv     # Sample annual dataset (1,008 records)
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
