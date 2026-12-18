import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

DB_PATH = Path("shop.db")

CATEGORIES = [
    "Silk Saree",
    "Cotton Saree",
    "Shirt",
    "Kurta",
    "Kids Wear",
    "Veshti",
]

FESTIVAL_DATES = {
    "pongal_ramp": [date(2025, 1, 14), date(2026, 1, 14), date(2027, 1, 14)],
    "tamil_ny_ramp": [date(2025, 4, 14), date(2026, 4, 14), date(2027, 4, 14)],
    "diwali_ramp": [date(2025, 10, 20), date(2026, 11, 8), date(2027, 10, 29)],
}

FEATURE_COLUMNS = [
    "lag_1",
    "roll_4",
    "roll_8",
    "roll_12",
    "pongal_ramp",
    "tamil_ny_ramp",
    "diwali_ramp",
    "month",
    "is_aadi",
    "is_margazhi",
    "purchase_cost",
] + [f"category_{cat}" for cat in CATEGORIES]


def compute_ramp_score(week_start: date, festival_dates: list[date]) -> float:
    for fest_date in festival_dates:
        days = (fest_date - week_start).days
        if 21 <= days <= 27:
            return 0.2
        if 14 <= days <= 20:
            return 0.5
        if 7 <= days <= 13:
            return 1.0
        if 0 <= days <= 6:
            return 0.8
        if -14 <= days <= -1:
            return -0.1
    return 0.0


def compute_calendar_features(week_start: date) -> tuple[int, int, int]:
    mid_week = week_start + timedelta(days=3)
    month = mid_week.month
    day = mid_week.day
    is_aadi = int((month == 7 and day >= 17) or (month == 8 and day <= 16))
    is_margazhi = int((month == 12 and day >= 16) or (month == 1 and day <= 13))
    return month, is_aadi, is_margazhi


def load_sales_with_products(db_path: Path = DB_PATH) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        query = (
            "SELECT w.week_start, w.product_code, w.units_sold, "
            "p.product_name, p.category, p.purchase_cost "
            "FROM weekly_sales w "
            "JOIN products p ON w.product_code = p.product_code "
            "ORDER BY w.product_code, w.week_start"
        )
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()
    df["week_start_date"] = pd.to_datetime(df["week_start"]).dt.date
    df = df.sort_values(["product_code", "week_start_date"]).reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat_df = df.copy()
    shifted = feat_df.groupby("product_code")["units_sold"].shift(1)
    feat_df["lag_1"] = shifted
    feat_df["roll_4"] = (
        shifted.groupby(feat_df["product_code"])
        .rolling(4, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    feat_df["roll_8"] = (
        shifted.groupby(feat_df["product_code"])
        .rolling(8, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    feat_df["roll_12"] = (
        shifted.groupby(feat_df["product_code"])
        .rolling(12, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    unique_dates = feat_df["week_start_date"].unique()
    date_feature_map = {}
    for ws in unique_dates:
        ramps = {
            col: compute_ramp_score(ws, dates)
            for col, dates in FESTIVAL_DATES.items()
        }
        month, is_aadi, is_margazhi = compute_calendar_features(ws)
        date_feature_map[ws] = {
            **ramps,
            "month": month,
            "is_aadi": is_aadi,
            "is_margazhi": is_margazhi,
        }

    date_features = pd.DataFrame.from_dict(date_feature_map, orient="index")
    date_features.index.name = "week_start_date"
    feat_df = feat_df.merge(date_features, on="week_start_date", how="left")

    for cat in CATEGORIES:
        feat_df[f"category_{cat}"] = (feat_df["category"] == cat).astype(int)

    return feat_df


def evaluate_time_split(feat_df: pd.DataFrame) -> dict[str, float]:
    all_weeks = sorted(feat_df["week_start_date"].unique())
    train_weeks = set(all_weeks[:52])
    test_weeks = set(all_weeks[52:])

    train_df = feat_df[feat_df["week_start_date"].isin(train_weeks)]
    test_df = feat_df[feat_df["week_start_date"].isin(test_weeks)]

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(train_df[FEATURE_COLUMNS], train_df["units_sold"])

    model_preds = np.clip(model.predict(test_df[FEATURE_COLUMNS]), 0.0, None)
    baseline_preds = test_df["roll_4"].fillna(0.0).to_numpy()
    y_true = test_df["units_sold"].to_numpy()

    overall_model_mae = float(mean_absolute_error(y_true, model_preds))
    overall_baseline_mae = float(mean_absolute_error(y_true, baseline_preds))
    overall_improvement_pct = (
        (overall_baseline_mae - overall_model_mae) / overall_baseline_mae * 100.0
    )

    festival_mask = (
        (test_df["pongal_ramp"] >= 0.5)
        | (test_df["tamil_ny_ramp"] >= 0.5)
        | (test_df["diwali_ramp"] >= 0.5)
    ).to_numpy()

    fest_model_mae = float(
        mean_absolute_error(y_true[festival_mask], model_preds[festival_mask])
    )
    fest_baseline_mae = float(
        mean_absolute_error(y_true[festival_mask], baseline_preds[festival_mask])
    )
    fest_improvement_pct = (
        (fest_baseline_mae - fest_model_mae) / fest_baseline_mae * 100.0
    )

    return {
        "train_weeks": len(train_weeks),
        "test_weeks": len(test_weeks),
        "test_rows": len(test_df),
        "festival_rows": int(festival_mask.sum()),
        "overall_baseline_mae": overall_baseline_mae,
        "overall_model_mae": overall_model_mae,
        "overall_improvement_pct": overall_improvement_pct,
        "festival_baseline_mae": fest_baseline_mae,
        "festival_model_mae": fest_model_mae,
        "festival_improvement_pct": fest_improvement_pct,
    }


def train_final_model(db_path: Path = DB_PATH) -> HistGradientBoostingRegressor:
    df = load_sales_with_products(db_path)
    feat_df = build_features(df)
    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(feat_df[FEATURE_COLUMNS], feat_df["units_sold"])
    return model


def forecast_demand(
    product_code: str,
    weeks_ahead: int = 4,
    model: HistGradientBoostingRegressor | None = None,
    db_path: Path = DB_PATH,
) -> dict:
    if model is None:
        model = train_final_model(db_path)

    conn = sqlite3.connect(db_path)
    try:
        prod_row = conn.execute(
            "SELECT product_name, category, purchase_cost "
            "FROM products WHERE product_code = ?",
            (product_code,),
        ).fetchone()
        if prod_row is None:
            raise ValueError(f"Unknown product_code: {product_code}")
        product_name, category, purchase_cost = prod_row

        stock_row = conn.execute(
            "SELECT current_stock FROM stock_snapshots "
            "WHERE product_code = ? ORDER BY snapshot_date DESC LIMIT 1",
            (product_code,),
        ).fetchone()
        current_stock = int(stock_row[0]) if stock_row is not None else 0

        sales_rows = conn.execute(
            "SELECT week_start, units_sold FROM weekly_sales "
            "WHERE product_code = ? ORDER BY week_start",
            (product_code,),
        ).fetchall()

        max_week_row = conn.execute(
            "SELECT MAX(week_start) FROM weekly_sales"
        ).fetchone()
    finally:
        conn.close()

    last_week = date.fromisoformat(max_week_row[0])
    history = [float(row[1]) for row in sales_rows]
    category_features = {
        f"category_{cat}": int(category == cat) for cat in CATEGORIES
    }

    weekly_breakdown = []
    raw_predictions = []

    for step in range(1, weeks_ahead + 1):
        next_week = last_week + timedelta(days=7 * step)
        lag_1 = history[-1] if history else np.nan
        roll_4 = float(np.mean(history[-4:])) if history else np.nan
        roll_8 = float(np.mean(history[-8:])) if history else np.nan
        roll_12 = float(np.mean(history[-12:])) if history else np.nan

        ramps = {
            col: compute_ramp_score(next_week, dates)
            for col, dates in FESTIVAL_DATES.items()
        }
        month, is_aadi, is_margazhi = compute_calendar_features(next_week)

        row_features = {
            "lag_1": lag_1,
            "roll_4": roll_4,
            "roll_8": roll_8,
            "roll_12": roll_12,
            **ramps,
            "month": month,
            "is_aadi": is_aadi,
            "is_margazhi": is_margazhi,
            "purchase_cost": purchase_cost,
            **category_features,
        }
        x_step = pd.DataFrame([row_features], columns=FEATURE_COLUMNS)
        pred = float(max(0.0, model.predict(x_step)[0]))

        history.append(pred)
        raw_predictions.append(pred)
        weekly_breakdown.append(
            {
                "week_start": next_week.isoformat(),
                "predicted_units": round(pred, 2),
                "pongal_ramp": ramps["pongal_ramp"],
                "tamil_ny_ramp": ramps["tamil_ny_ramp"],
                "diwali_ramp": ramps["diwali_ramp"],
            }
        )

    total_expected_demand = round(sum(raw_predictions), 2)
    suggested_reorder_qty = max(0, math.ceil(total_expected_demand - current_stock))

    return {
        "product_code": product_code,
        "product_name": product_name,
        "category": category,
        "current_stock": current_stock,
        "weeks_ahead": weeks_ahead,
        "total_expected_demand": total_expected_demand,
        "suggested_reorder_qty": suggested_reorder_qty,
        "weekly_breakdown": weekly_breakdown,
    }


def get_top_seller_by_category(
    category: str, db_path: Path = DB_PATH
) -> tuple[str, str, int]:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT p.product_code, p.product_name, SUM(w.units_sold) AS total_sold "
            "FROM weekly_sales w "
            "JOIN products p ON w.product_code = p.product_code "
            "WHERE p.category = ? "
            "GROUP BY p.product_code, p.product_name "
            "ORDER BY total_sold DESC LIMIT 1",
            (category,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        raise ValueError(f"No sales found for category: {category}")
    return str(row[0]), str(row[1]), int(row[2])


def print_forecast_report(forecast: dict) -> None:
    print(
        f"\n--- {forecast['weeks_ahead']}-Week Forecast: "
        f"{forecast['product_code']} ({forecast['product_name']}) "
        f"[{forecast['category']}] ---"
    )
    print(f"Current Stock: {forecast['current_stock']} units")
    print(f"Total Expected Demand: {forecast['total_expected_demand']:.2f} units")
    print(f"Suggested Reorder Qty: {forecast['suggested_reorder_qty']} units")
    print("Week Start   | Predicted Units | Pongal Ramp | Tamil NY Ramp | Diwali Ramp")
    print("-" * 77)
    for row in forecast["weekly_breakdown"]:
        print(
            f"{row['week_start']}   | "
            f"{row['predicted_units']:>15.2f} | "
            f"{row['pongal_ramp']:>11.1f} | "
            f"{row['tamil_ny_ramp']:>13.1f} | "
            f"{row['diwali_ramp']:>11.1f}"
        )


def main() -> None:
    df = load_sales_with_products(DB_PATH)
    feat_df = build_features(df)
    metrics = evaluate_time_split(feat_df)

    print("=== YEAR 2 TIME-SPLIT EVALUATION (HistGradientBoostingRegressor vs roll_4 Baseline) ===")
    print(
        f"Train Weeks: {metrics['train_weeks']} | "
        f"Test Weeks: {metrics['test_weeks']} "
        f"({metrics['test_rows']:,} rows, {metrics['festival_rows']:,} festival-ramp rows)"
    )
    print(
        f"Overall MAE:       Baseline (roll_4) = {metrics['overall_baseline_mae']:.4f} | "
        f"Model = {metrics['overall_model_mae']:.4f} | "
        f"Improvement = {metrics['overall_improvement_pct']:.2f}%"
    )
    print(
        f"Festival-Week MAE: Baseline (roll_4) = {metrics['festival_baseline_mae']:.4f} | "
        f"Model = {metrics['festival_model_mae']:.4f} | "
        f"Improvement = {metrics['festival_improvement_pct']:.2f}%"
    )

    final_model = HistGradientBoostingRegressor(random_state=42)
    final_model.fit(feat_df[FEATURE_COLUMNS], feat_df["units_sold"])

    for category in ("Silk Saree", "Shirt"):
        top_code, _, _ = get_top_seller_by_category(category, DB_PATH)
        forecast = forecast_demand(
            product_code=top_code,
            weeks_ahead=8,
            model=final_model,
            db_path=DB_PATH,
        )
        print_forecast_report(forecast)


if __name__ == "__main__":
    main()
