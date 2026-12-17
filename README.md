# Data Science Tool Mastery Project (Task 4)

**Author:** Tejbir Singh  
**Program:** Data Analyst Internship (Hyderabad) — Task 4  
**Tech Stack:** SQL (SQLite3), Python, Pandas, NumPy, SciPy, Scikit-Learn, Matplotlib, Seaborn

## Overview
An end-to-end portfolio project demonstrating applied proficiency across core data analytics and machine learning tools using a normalized 3-table e-commerce relational database (`600` customers, `25` products, `4,500` transactions totaling `$3,635,227.64` in annual revenue).

## Verified Benchmarks & Quantitative Highlights
* **SQL (SQLite3 Warehouse):** Indexed 3-table schema executing a multi-CTE RFM + `RANK() OVER()` window query across 583 active customers in **38.25 ms**.
* **Pandas Memory Optimization:** Reduced DataFrame RAM footprint by **50.4%** (`2,601.6 KB` → `1,291.3 KB`) using `category` dtypes and numeric downcasting.
* **NumPy Vectorization (100k Rows):** Executed revenue calculations in **1.34 ms** (**1,445×** faster than Pandas `.apply()` at `1,943.3 ms` and **61.3×** faster than Python loops at `82.4 ms`).
* **Customer Segmentation & ANOVA:** K-Means (`k = 3`, Silhouette = **0.5562**) segmented customers into VIP Champions (`20.2%` of users driving `58.4%` of revenue), Core Regulars (`36.9%`), and Dormant/At-Risk (`4.7%`), validated via One-Way ANOVA (**F = 1,253.41**, **p = 2.73e-211**).
* **Leak-Free Churn Prediction (`Pipeline` + `ColumnTransformer`):**
  * **Logistic Regression:** Accuracy = `86.99%`, F1 = `82.57%`, ROC-AUC = `0.9459`
  * **Random Forest:** Accuracy = `87.67%`, Precision = `86.27%`, Recall = `80.00%`, F1 = `83.02%`, ROC-AUC = `0.9423`

## Portfolio Dashboards

### 1. SQL Insights & Compute Benchmarks
![SQL Insights and Compute Benchmarks](task4_sql_performance_dashboard.png)

### 2. Machine Learning Segmentation & Churn Classification
![ML Segmentation and Churn Classification](task4_ml_portfolio_dashboard.png)

## Repository Structure

```text
├── task4_tool_mastery_pipeline.py       # Modular end-to-end Python pipeline
├── task4_tool_mastery_pipeline.ipynb    # Interactive Jupyter Notebook
├── requirements.txt                     # Python package dependencies
├── task4_sql_performance_dashboard.png  # 4-panel SQL & engineering benchmark dashboard
├── task4_ml_portfolio_dashboard.png     # 4-panel ML clustering & classification dashboard
└── README.md                            # Project documentation
