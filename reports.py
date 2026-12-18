import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DB_PATH = Path("shop.db")


def load_latest_inventory(db_path: Path = DB_PATH) -> tuple[pd.DataFrame, str]:
    conn = sqlite3.connect(db_path)
    try:
        latest_snap = conn.execute(
            "SELECT MAX(snapshot_date) FROM stock_snapshots"
        ).fetchone()[0]
        query = """
            SELECT
                p.product_code,
                p.product_name,
                p.category,
                p.size,
                p.color,
                p.purchase_cost,
                p.selling_price,
                p.date_received,
                s.current_stock
            FROM products p
            JOIN stock_snapshots s
                ON p.product_code = s.product_code
            WHERE s.snapshot_date = ?
        """
        df = pd.read_sql_query(query, conn, params=(latest_snap,))
    finally:
        conn.close()
    df["money_tied_up"] = df["current_stock"] * df["purchase_cost"]
    return df, latest_snap


def get_slow_stock(
    days: int = 60,
    max_units_sold: int = 2,
    min_stock: int = 5,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    inv, _ = load_latest_inventory(db_path)
    conn = sqlite3.connect(db_path)
    try:
        latest_week = conn.execute(
            "SELECT MAX(week_start) FROM weekly_sales"
        ).fetchone()[0]
        cutoff = (date.fromisoformat(latest_week) - timedelta(days=days)).isoformat()
        sales_window = pd.read_sql_query(
            """
            SELECT product_code, SUM(units_sold) AS sold_in_window
            FROM weekly_sales
            WHERE week_start >= ?
            GROUP BY product_code
            """,
            conn,
            params=(cutoff,),
        )
    finally:
        conn.close()

    merged = inv.merge(sales_window, on="product_code", how="left")
    merged["sold_in_window"] = merged["sold_in_window"].fillna(0).astype(int)

    slow = merged[
        (merged["current_stock"] >= min_stock)
        & (merged["sold_in_window"] <= max_units_sold)
    ].copy()
    slow = slow.sort_values("money_tied_up", ascending=False).reset_index(drop=True)
    return slow[
        [
            "product_code",
            "product_name",
            "category",
            "color",
            "size",
            "current_stock",
            "sold_in_window",
            "purchase_cost",
            "money_tied_up",
        ]
    ]


def get_money_tied_up(
    category: str | None = None,
    db_path: Path = DB_PATH,
) -> tuple[int, pd.DataFrame]:
    inv, _ = load_latest_inventory(db_path)
    if category:
        inv = inv[inv["category"].str.lower() == category.strip().lower()].copy()

    total_value = int(inv["money_tied_up"].sum())
    summary = (
        inv.groupby("category", as_index=False)
        .agg(
            items=("product_code", "count"),
            total_pieces=("current_stock", "sum"),
            money_tied_up=("money_tied_up", "sum"),
        )
        .sort_values("money_tied_up", ascending=False)
        .reset_index(drop=True)
    )
    if total_value > 0:
        summary["share_pct"] = (summary["money_tied_up"] / total_value * 100).round(1)
    else:
        summary["share_pct"] = 0.0
    return total_value, summary


def main() -> None:
    _, snap_date = load_latest_inventory(DB_PATH)
    total_value, cat_summary = get_money_tied_up(db_path=DB_PATH)
    slow_df = get_slow_stock(days=60, max_units_sold=2, min_stock=5, db_path=DB_PATH)

    print(f"=== MONEY TIED UP REPORT (as of {snap_date}) ===")
    print(f"Total stock value: Rs {total_value:,}\n")
    print(cat_summary.to_string(index=False))

    print(f"\n=== SLOW-STOCK REPORT (last 60 days, <= 2 sold, >= 5 in stock) ===")
    print(
        f"Found {len(slow_df)} slow items holding Rs {int(slow_df['money_tied_up'].sum()):,}\n"
    )
    print(slow_df.head(10).to_string(index=False))

    print("\n=== 5-ITEM HAND-CHECK VERIFICATION ===")
    for row in slow_df.head(5).itertuples(index=False):
        print(
            f"{row.product_code} ({row.product_name}, {row.color}): "
            f"{row.current_stock} pcs x Rs {row.purchase_cost:,} = Rs {row.money_tied_up:,} "
            f"| sold {row.sold_in_window} in 60 days"
        )


if __name__ == "__main__":
    main()