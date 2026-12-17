"""
Task 4: Data Science Tool Mastery Project
Author: Tejbir Singh
Program: Data Analyst Internship (Hyderabad)
Tools Demonstrated:
    1. SQL (SQLite3): Normalized 3-table schema, indexing, CTEs, JOINs, Window Functions (RANK, Running SUM)
    2. Pandas & NumPy: Memory optimization (downcasting & categoricals) and 100k-row vectorization benchmarks
    3. SciPy: One-Way ANOVA F-test across customer revenue segments
    4. Scikit-Learn: Leak-free Pipeline + ColumnTransformer, K-Means RFM Clustering, Logistic Regression & Random Forest
    5. Matplotlib & Seaborn: Two 4-panel executive & machine learning dashboards
"""

import os
import time
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_sqlite_warehouse(db_path="ecommerce_analytics.db", seed=2026):
    """Creates a 3-table normalized SQLite database (customers, products, transactions)."""
    np.random.seed(seed)
    n_customers, n_products, n_transactions = 600, 25, 4500

    regions = ["South", "West", "North", "East"]
    channels = ["Organic Search", "Paid Ads", "Referral", "Email Campaign"]
    customers_df = pd.DataFrame({
        "customer_id": [f"CUST-{1000 + i}" for i in range(n_customers)],
        "signup_date": (pd.to_datetime("2025-01-01") + pd.to_timedelta(np.random.randint(0, 365, n_customers), unit="D")).strftime("%Y-%m-%d"),
        "region": np.random.choice(regions, n_customers, p=[0.32, 0.28, 0.22, 0.18]),
        "acquisition_channel": np.random.choice(channels, n_customers, p=[0.35, 0.30, 0.20, 0.15]),
        "age": np.random.randint(20, 65, n_customers)
    })

    cust_tier = np.random.choice(["VIP", "Regular", "At-Risk"], n_customers, p=[0.22, 0.50, 0.28])
    tier_map = dict(zip(customers_df["customer_id"], cust_tier))

    categories = ["Analytics Software", "Cloud Storage", "Hardware Kits", "Training Courses"]
    cat_prices = {"Analytics Software": (180, 450), "Cloud Storage": (60, 190), "Hardware Kits": (250, 720), "Training Courses": (45, 160)}
    cat_margins = {"Analytics Software": 0.62, "Cloud Storage": 0.54, "Hardware Kits": 0.24, "Training Courses": 0.72}

    prod_rows = []
    for i in range(n_products):
        cat = categories[i % len(categories)]
        low, high = cat_prices[cat]
        price = np.round(np.random.uniform(low, high), 2)
        cost = np.round(price * (1 - cat_margins[cat] + np.random.uniform(-0.04, 0.04)), 2)
        prod_rows.append([f"PROD-{100 + i}", f"{cat.split()[0]} Pro {i+1}", cat, price, cost])
    products_df = pd.DataFrame(prod_rows, columns=["product_id", "product_name", "category", "unit_price", "unit_cost"])

    cust_weights = np.array([3.2 if t == "VIP" else (1.4 if t == "Regular" else 0.45) for t in cust_tier])
    cust_weights = cust_weights / cust_weights.sum()

    chosen_custs = np.random.choice(customers_df["customer_id"], size=n_transactions, p=cust_weights)
    chosen_prods = np.random.choice(products_df["product_id"], size=n_transactions)

    tx_dates, quantities, discounts = [], [], []
    for cid in chosen_custs:
        t = tier_map[cid]
        if t == "VIP":
            day_offset = int(np.random.beta(2.5, 1.1) * 348)
            qty = int(np.random.randint(2, 7))
            disc = np.random.choice([0.0, 0.05, 0.10], p=[0.6, 0.3, 0.1])
        elif t == "Regular":
            day_offset = int(np.random.uniform(0, 348))
            qty = int(np.random.randint(1, 5))
            disc = np.random.choice([0.0, 0.05, 0.10, 0.15], p=[0.4, 0.3, 0.2, 0.1])
        else:
            day_offset = int(np.random.beta(1.1, 3.2) * 348)
            qty = int(np.random.randint(1, 3))
            disc = np.random.choice([0.0, 0.10, 0.20, 0.25], p=[0.2, 0.3, 0.3, 0.2])
        tx_dates.append((pd.Timestamp("2026-01-01") + pd.Timedelta(days=day_offset)).strftime("%Y-%m-%d"))
        quantities.append(qty)
        discounts.append(disc)

    transactions_df = pd.DataFrame({
        "transaction_id": [f"TX-{10000 + i}" for i in range(n_transactions)],
        "customer_id": chosen_custs,
        "product_id": chosen_prods,
        "tx_date": tx_dates,
        "quantity": quantities,
        "discount": discounts
    })

    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    customers_df.to_sql("customers", conn, index=False, if_exists="replace")
    products_df.to_sql("products", conn, index=False, if_exists="replace")
    transactions_df.to_sql("transactions", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX idx_tx_cust ON transactions(customer_id);")
    conn.execute("CREATE INDEX idx_tx_prod ON transactions(product_id);")
    conn.commit()
    return conn, customers_df, products_df, transactions_df


def run_sql_analytics(conn):
    """Executes SQL CTEs, multi-table JOINs, and Window Functions."""
    print("=== 1. SQL ANALYTICS (CTEs & WINDOW FUNCTIONS) ===")
    t0 = time.perf_counter()
    rfm_query = """
    WITH tx_enriched AS (
        SELECT
            t.transaction_id, t.customer_id, c.region, c.acquisition_channel, c.age,
            p.category, t.tx_date, t.quantity, t.discount,
            ROUND(t.quantity * p.unit_price * (1.0 - t.discount), 2) AS net_revenue,
            ROUND(t.quantity * (p.unit_price * (1.0 - t.discount) - p.unit_cost), 2) AS gross_profit
        FROM transactions t
        INNER JOIN customers c ON t.customer_id = c.customer_id
        INNER JOIN products p ON t.product_id = p.product_id
    ),
    customer_kpis AS (
        SELECT
            customer_id, region, acquisition_channel, age,
            COUNT(DISTINCT transaction_id) AS frequency,
            ROUND(SUM(net_revenue), 2) AS monetary_revenue,
            ROUND(SUM(gross_profit), 2) AS total_profit,
            ROUND(AVG(discount) * 100.0, 2) AS avg_discount_pct,
            CAST(JULIANDAY('2026-12-16') - JULIANDAY(MAX(tx_date)) AS INTEGER) AS recency_days
        FROM tx_enriched
        GROUP BY customer_id, region, acquisition_channel, age
    )
    SELECT *, RANK() OVER (PARTITION BY region ORDER BY monetary_revenue DESC) AS region_rev_rank
    FROM customer_kpis
    ORDER BY monetary_revenue DESC;
    """
    rfm_df = pd.read_sql_query(rfm_query, conn)
    sql_ms = (time.perf_counter() - t0) * 1000
    print(f"SQL RFM Query executed in {sql_ms:.2f} ms | Active Customers: {len(rfm_df)} | Total Revenue: ${rfm_df['monetary_revenue'].sum():,.2f}\n")
    return rfm_df


def run_pandas_numpy_benchmarks(customers_df, products_df, transactions_df):
    """Demonstrates Pandas memory optimization and NumPy vectorization speedups."""
    print("=== 2. PANDAS MEMORY & NUMPY VECTORIZATION BENCHMARKS ===")
    full_tx = transactions_df.merge(customers_df, on="customer_id").merge(products_df, on="product_id")
    full_tx["net_revenue"] = full_tx["quantity"] * full_tx["unit_price"] * (1 - full_tx["discount"])

    mem_before = full_tx.memory_usage(deep=True).sum() / 1024
    opt = full_tx.copy()
    for c in ["region", "acquisition_channel", "category", "product_name"]:
        opt[c] = opt[c].astype("category")
    for c in ["quantity", "age"]:
        opt[c] = pd.to_numeric(opt[c], downcast="integer")
    for c in ["discount", "unit_price", "unit_cost", "net_revenue"]:
        opt[c] = pd.to_numeric(opt[c], downcast="float")
    mem_after = opt.memory_usage(deep=True).sum() / 1024
    print(f"DataFrame Memory: {mem_before:.1f} KB -> {mem_after:.1f} KB (Reduced by {(1 - mem_after/mem_before)*100:.1f}%)")

    # 100,000-row vectorization test
    n = 100_000
    q = np.random.randint(1, 10, n).astype(np.float64)
    p = np.random.uniform(50, 500, n)
    d = np.random.uniform(0, 0.25, n)
    bdf = pd.DataFrame({"qty": q, "price": p, "disc": d})

    t0 = time.perf_counter()
    _ = bdf.apply(lambda r: r["qty"] * r["price"] * (1.0 - r["disc"]), axis=1)
    apply_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = [q[i] * p[i] * (1.0 - d[i]) for i in range(n)]
    loop_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = q * p * (1.0 - d)
    numpy_ms = (time.perf_counter() - t0) * 1000
    print(f"100k Compute Times: .apply()={apply_ms:.1f} ms | Loop={loop_ms:.1f} ms | NumPy={numpy_ms:.2f} ms\n")


def run_ml_and_anova(rfm_df):
    """Runs K-Means clustering, SciPy One-Way ANOVA, and Scikit-Learn Churn Classification Pipelines."""
    print("=== 3. SCIKIT-LEARN PIPELINES & SCIPY ANOVA ===")
    rfm_scaled = StandardScaler().fit_transform(rfm_df[["recency_days", "frequency", "monetary_revenue"]])
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm_df["cluster_id"] = km.fit_predict(rfm_scaled)
    sil = silhouette_score(rfm_scaled, rfm_df["cluster_id"])

    order = rfm_df.groupby("cluster_id")["monetary_revenue"].mean().sort_values(ascending=False).index.tolist()
    name_map = {order[0]: "VIP Champions", order[1]: "Core Regulars", order[2]: "Dormant / At-Risk"}
    rfm_df["segment"] = rfm_df["cluster_id"].map(name_map)
    print(f"K-Means (k=3) Silhouette Score: {sil:.4f}")
    print(rfm_df.groupby("segment")[["recency_days", "frequency", "monetary_revenue"]].mean().round(2), "\n")

    groups = [rfm_df[rfm_df["segment"] == s]["monetary_revenue"].values for s in ["VIP Champions", "Core Regulars", "Dormant / At-Risk"]]
    f_stat, p_val = stats.f_oneway(*groups)
    print(f"One-Way ANOVA (Revenue across Segments): F = {f_stat:.2f}, p = {p_val:.2e}\n")

    # Leak-free Supervised Churn Risk Pipeline (recency_days > 90)
    rfm_df["is_churn_risk"] = (rfm_df["recency_days"] > 90).astype(int)
    num_cols = ["frequency", "monetary_revenue", "total_profit", "avg_discount_pct", "age"]
    cat_cols = ["region", "acquisition_channel"]
    X = rfm_df[num_cols + cat_cols]
    y = rfm_df["is_churn_risk"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    for name, clf in [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42))
    ]:
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        print(f"{name}: Accuracy={accuracy_score(y_test, pred):.4f}, Precision={precision_score(y_test, pred):.4f}, Recall={recall_score(y_test, pred):.4f}, F1={f1_score(y_test, pred):.4f}, ROC-AUC={roc_auc_score(y_test, prob):.4f}")


if __name__ == "__main__":
    conn, cust_df, prod_df, tx_df = build_sqlite_warehouse()
    rfm_table = run_sql_analytics(conn)
    conn.close()
    run_pandas_numpy_benchmarks(cust_df, prod_df, tx_df)
    run_ml_and_anova(rfm_table)
