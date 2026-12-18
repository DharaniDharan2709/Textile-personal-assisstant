import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DB_PATH = Path("shop.db")

CLUSTER_LABELS = ["Fast Seller", "Steady", "Slow", "Dead Stock"]


def group_items(db_path: Path = DB_PATH) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        products = pd.read_sql_query(
            "SELECT product_code, product_name, category, COALESCE(size, '') AS size, "
            "color, purchase_cost, selling_price FROM products",
            conn,
        )
        sales = pd.read_sql_query(
            "SELECT week_start, product_code, units_sold FROM weekly_sales "
            "ORDER BY product_code, week_start",
            conn,
        )
        latest_snap = pd.read_sql_query(
            "SELECT s.product_code, s.current_stock "
            "FROM stock_snapshots s "
            "JOIN ("
            "SELECT product_code, MAX(snapshot_date) AS max_date "
            "FROM stock_snapshots GROUP BY product_code"
            ") latest "
            "ON s.product_code = latest.product_code "
            "AND s.snapshot_date = latest.max_date",
            conn,
        )
    finally:
        conn.close()

    sales = sales.sort_values(["product_code", "week_start"]).reset_index(drop=True)
    sales_stats = (
        sales.groupby("product_code")
        .agg(
            avg_weekly_sales=("units_sold", "mean"),
            recent_8wk_avg=("units_sold", lambda s: float(s.tail(8).mean())),
            zero_sale_pct=("units_sold", lambda s: float((s == 0).mean() * 100.0)),
        )
        .reset_index()
    )

    items = products.merge(sales_stats, on="product_code", how="left").merge(
        latest_snap, on="product_code", how="left"
    )
    items["avg_weekly_sales"] = items["avg_weekly_sales"].fillna(0.0)
    items["recent_8wk_avg"] = items["recent_8wk_avg"].fillna(0.0)
    items["zero_sale_pct"] = items["zero_sale_pct"].fillna(100.0)
    items["current_stock"] = items["current_stock"].fillna(0).astype(int)
    items["money_tied_up"] = items["current_stock"] * items["purchase_cost"]
    items["weeks_of_stock"] = np.minimum(
        104.0, items["current_stock"] / (items["avg_weekly_sales"] + 0.05)
    )

    cluster_features = [
        "avg_weekly_sales",
        "recent_8wk_avg",
        "zero_sale_pct",
        "weeks_of_stock",
    ]
    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(items[cluster_features])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
    items["cluster_id"] = kmeans.fit_predict(scaled_x)

    cluster_order = (
        items.groupby("cluster_id")["avg_weekly_sales"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    label_map = {
        cluster_id: CLUSTER_LABELS[idx] for idx, cluster_id in enumerate(cluster_order)
    }
    items["group_label"] = items["cluster_id"].map(label_map)
    items = items.drop(columns=["cluster_id"])

    items["avg_weekly_sales"] = items["avg_weekly_sales"].round(2)
    items["recent_8wk_avg"] = items["recent_8wk_avg"].round(2)
    items["zero_sale_pct"] = items["zero_sale_pct"].round(1)
    items["weeks_of_stock"] = items["weeks_of_stock"].round(1)

    summary = (
        items.groupby("group_label", as_index=False)
        .agg(
            item_count=("product_code", "count"),
            total_pieces=("current_stock", "sum"),
            money_tied_up=("money_tied_up", "sum"),
            avg_weekly_sales=("avg_weekly_sales", "mean"),
            avg_weeks_of_stock=("weeks_of_stock", "mean"),
        )
    )
    summary["avg_weekly_sales"] = summary["avg_weekly_sales"].round(2)
    summary["avg_weeks_of_stock"] = summary["avg_weeks_of_stock"].round(1)
    label_rank = {label: idx for idx, label in enumerate(CLUSTER_LABELS)}
    summary["_rank"] = summary["group_label"].map(label_rank)
    summary = summary.sort_values("_rank").drop(columns=["_rank"]).reset_index(drop=True)

    return {"summary": summary, "items": items}


def detect_zero_streaks(
    min_normal_avg: float = 1.5,
    streak_weeks: int = 3,
    db_path: Path = DB_PATH,
) -> list[dict]:
    conn = sqlite3.connect(db_path)
    try:
        sales = pd.read_sql_query(
            "SELECT w.week_start, w.product_code, w.units_sold, "
            "p.product_name, p.category "
            "FROM weekly_sales w "
            "JOIN products p ON w.product_code = p.product_code "
            "ORDER BY w.product_code, w.week_start",
            conn,
        )
        snaps = pd.read_sql_query(
            "SELECT snapshot_date, product_code, current_stock FROM stock_snapshots",
            conn,
        )
    finally:
        conn.close()

    sales["snapshot_date"] = (
        pd.to_datetime(sales["week_start"]) + pd.Timedelta(days=6)
    ).dt.strftime("%Y-%m-%d")
    merged = sales.merge(
        snaps, on=["snapshot_date", "product_code"], how="inner"
    ).sort_values(["product_code", "week_start"])

    avg_map = merged.groupby("product_code")["units_sold"].mean().to_dict()
    alerts = []

    for product_code, group in merged.groupby("product_code"):
        normal_avg = float(avg_map.get(product_code, 0.0))
        if normal_avg < min_normal_avg:
            continue

        run = []
        for _, row in group.iterrows():
            if int(row["units_sold"]) == 0 and int(row["current_stock"]) > 0:
                run.append(row)
            else:
                if len(run) >= streak_weeks:
                    alerts.append(
                        {
                            "product_code": str(product_code),
                            "product_name": str(run[0]["product_name"]),
                            "category": str(run[0]["category"]),
                            "normal_weekly_avg": round(normal_avg, 2),
                            "streak_start": str(run[0]["week_start"]),
                            "streak_end": str(run[-1]["week_start"]),
                            "streak_length": int(len(run)),
                            "min_stock_during_streak": int(
                                min(int(item["current_stock"]) for item in run)
                            ),
                        }
                    )
                run = []
        if len(run) >= streak_weeks:
            alerts.append(
                {
                    "product_code": str(product_code),
                    "product_name": str(run[0]["product_name"]),
                    "category": str(run[0]["category"]),
                    "normal_weekly_avg": round(normal_avg, 2),
                    "streak_start": str(run[0]["week_start"]),
                    "streak_end": str(run[-1]["week_start"]),
                    "streak_length": int(len(run)),
                    "min_stock_during_streak": int(
                        min(int(item["current_stock"]) for item in run)
                    ),
                }
            )

    alerts.sort(
        key=lambda a: (a["streak_length"], a["normal_weekly_avg"]),
        reverse=True,
    )
    return alerts


def detect_bulk_orders(
    z_threshold: float = 4.5,
    min_extra_units: int = 12,
    db_path: Path = DB_PATH,
) -> list[dict]:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT w.week_start, w.product_code, w.units_sold, "
            "p.product_name, p.category "
            "FROM weekly_sales w "
            "JOIN products p ON w.product_code = p.product_code "
            "ORDER BY w.product_code, w.week_start",
            conn,
        )
    finally:
        conn.close()

    def robust_stats(series: pd.Series) -> pd.Series:
        sorted_vals = series.sort_values()
        trimmed = sorted_vals.iloc[:-2] if len(sorted_vals) > 4 else sorted_vals
        avg = float(trimmed.mean())
        std = float(trimmed.std(ddof=1)) if len(trimmed) > 1 else 0.5
        return pd.Series({"normal_avg": avg, "normal_std": max(std, 0.5)})

    prod_stats = (
        df.groupby("product_code")["units_sold"]
        .apply(robust_stats)
        .unstack()
        .reset_index()
    )
    df = df.merge(prod_stats, on="product_code", how="left")

    cat_weekly = (
        df.groupby(["category", "week_start"], as_index=False)["units_sold"]
        .sum()
        .rename(columns={"units_sold": "cat_week_units"})
    )
    cat_median = (
        cat_weekly.groupby("category", as_index=False)["cat_week_units"]
        .median()
        .rename(columns={"cat_week_units": "cat_median_units"})
    )
    df = df.merge(cat_weekly, on=["category", "week_start"], how="left").merge(
        cat_median, on="category", how="left"
    )

    other_week = df["cat_week_units"] - df["units_sold"]
    other_median = (df["cat_median_units"] - df["normal_avg"]).clip(lower=1.0)
    df["cat_multiplier"] = (other_week / other_median).clip(lower=1.0)
    df["expected_units"] = df["normal_avg"] * df["cat_multiplier"]
    df["extra_units_est"] = df["units_sold"] - df["expected_units"]
    df["z_score"] = (df["units_sold"] - df["expected_units"]) / (
        df["normal_std"] * np.sqrt(df["cat_multiplier"])
    )

    flagged = df[
        ((df["units_sold"] - df["normal_avg"]) >= min_extra_units)
        & (df["z_score"] >= z_threshold)
    ].sort_values("extra_units_est", ascending=False)

    alerts = [
        {
            "product_code": str(row["product_code"]),
            "product_name": str(row["product_name"]),
            "category": str(row["category"]),
            "week_start": str(row["week_start"]),
            "units_sold": int(row["units_sold"]),
            "normal_weekly_avg": round(float(row["normal_avg"]), 2),
            "extra_units_est": round(float(row["extra_units_est"]), 1),
        }
        for _, row in flagged.iterrows()
    ]
    return alerts


def get_all_alerts(db_path: Path = DB_PATH) -> dict:
    return {
        "zero_streaks": detect_zero_streaks(db_path=db_path),
        "bulk_orders": detect_bulk_orders(db_path=db_path),
    }


def main() -> None:
    grouped = group_items(DB_PATH)
    summary_df = grouped["summary"]
    items_df = grouped["items"]

    print("=== INVENTORY HEALTH GROUPING (K-Means, 4 Clusters) ===")
    print(summary_df.to_string(index=False))

    cols = [
        "product_code",
        "product_name",
        "category",
        "avg_weekly_sales",
        "recent_8wk_avg",
        "zero_sale_pct",
        "current_stock",
        "money_tied_up",
        "weeks_of_stock",
    ]

    print("\n=== TOP 5 FAST SELLER ITEMS (by money_tied_up) ===")
    fast_top5 = (
        items_df[items_df["group_label"] == "Fast Seller"]
        .sort_values("money_tied_up", ascending=False)
        .head(5)
    )
    print(fast_top5[cols].to_string(index=False))

    print("\n=== TOP 5 DEAD STOCK ITEMS (by money_tied_up) ===")
    dead_top5 = (
        items_df[items_df["group_label"] == "Dead Stock"]
        .sort_values("money_tied_up", ascending=False)
        .head(5)
    )
    print(dead_top5[cols].to_string(index=False))

    alerts = get_all_alerts(DB_PATH)
    zero_streaks = alerts["zero_streaks"]
    bulk_orders = alerts["bulk_orders"]

    print(f"\n=== ZERO-STREAK ALERTS (count: {len(zero_streaks)}) ===")
    if zero_streaks:
        print(pd.DataFrame(zero_streaks).to_string(index=False))
    else:
        print("None detected.")

    print(f"\n=== BULK-ORDER ALERTS (count: {len(bulk_orders)}) ===")
    if bulk_orders:
        print(pd.DataFrame(bulk_orders).to_string(index=False))
    else:
        print("None detected.")


if __name__ == "__main__":
    main()
