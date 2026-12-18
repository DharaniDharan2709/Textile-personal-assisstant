"""Step 2: Clean messy shop CSVs and store them in SQLite (shop.db).

Reads ONLY the shop-facing CSV files inside shop_data/ (never answer_key/),
fixes duplicates, color typos, and missing values, and saves everything into a
single SQLite database (shop.db) that preserves weekly history across uploads.

Usage:
    python clean_and_store.py
"""

from __future__ import annotations

import difflib
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd


DATA_DIR = Path("shop_data")
DB_PATH = Path("shop.db")

# Standard color dictionary (code -> canonical color name)
CODE_TO_COLOR = {
    "MAR": "Maroon",
    "RBL": "Royal Blue",
    "GRN": "Green",
    "MUS": "Mustard",
    "PNK": "Pink",
    "PUR": "Purple",
    "BLK": "Black",
    "LIM": "Lime Green",
    "ORG": "Orange",
    "NAV": "Navy",
    "YEL": "Yellow",
    "GRY": "Grey",
    "WHT": "White",
    "SKY": "Sky Blue",
    "CRM": "Cream",
    "RED": "Red",
    "BLU": "Blue",
    "OFW": "Off White",
}
CANONICAL_COLORS = sorted(set(CODE_TO_COLOR.values()))
LOWER_TO_CANONICAL = {c.lower(): c for c in CANONICAL_COLORS}


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------
def clean_color(raw_color: object, product_code: str = "") -> str:
    """Standardize color names by trimming, fixing case, and repairing typos."""
    text = "" if pd.isna(raw_color) else str(raw_color).strip()

    # 1. Exact case-insensitive match
    if text.lower() in LOWER_TO_CANONICAL:
        return LOWER_TO_CANONICAL[text.lower()]

    # 2. Check color code embedded in product_code (e.g. SSA01-MAR -> Maroon)
    parts = str(product_code).split("-")
    if len(parts) >= 2 and parts[1].upper() in CODE_TO_COLOR:
        return CODE_TO_COLOR[parts[1].upper()]

    # 3. Fuzzy match fallback (helpful for future real shop exports without codes)
    if text:
        matches = difflib.get_close_matches(
            text.lower(), list(LOWER_TO_CANONICAL.keys()), n=1, cutoff=0.75
        )
        if matches:
            return LOWER_TO_CANONICAL[matches[0]]
        return text.title()

    return "Unknown"


def clean_products(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean products table: deduplicate, standardize colors, handle blank dates."""
    raw_count = len(df)
    out = df.copy()

    out["product_code"] = out["product_code"].astype(str).str.strip()
    out["product_name"] = out["product_name"].astype(str).str.strip()
    out["category"] = out["category"].astype(str).str.strip()
    out["size"] = out["size"].fillna("").astype(str).str.strip()

    # Track how many color values needed fixing
    before_colors = out["color"].fillna("").astype(str)
    out["color"] = [
        clean_color(c, code) for c, code in zip(out["color"], out["product_code"])
    ]
    colors_fixed = int((before_colors != out["color"]).sum())

    # Convert blank or NaN dates to None (stored as NULL in SQLite)
    out["date_received"] = (
        out["date_received"]
        .replace("", pd.NA)
        .apply(lambda v: None if pd.isna(v) else str(v).strip())
    )
    missing_dates = int(out["date_received"].isna().sum())

    out["purchase_cost"] = pd.to_numeric(out["purchase_cost"], errors="coerce").fillna(0).astype(int)
    out["selling_price"] = pd.to_numeric(out["selling_price"], errors="coerce").fillna(0).astype(int)

    # Drop duplicate product_codes (keep first occurrence)
    out = out.drop_duplicates(subset=["product_code"], keep="first").reset_index(drop=True)
    dups_removed = raw_count - len(out)

    stats = {
        "raw_rows": raw_count,
        "clean_rows": len(out),
        "duplicates_removed": dups_removed,
        "colors_fixed": colors_fixed,
        "missing_dates_kept_null": missing_dates,
    }
    return out, stats


def clean_weekly_sales(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean weekly_sales table: drop duplicate (week_start, product_code) rows."""
    raw_count = len(df)
    out = df.copy()

    out["week_start"] = out["week_start"].astype(str).str.strip()
    out["product_code"] = out["product_code"].astype(str).str.strip()
    out["units_sold"] = (
        pd.to_numeric(out["units_sold"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    )

    out = out.drop_duplicates(subset=["week_start", "product_code"], keep="first").reset_index(drop=True)
    stats = {
        "raw_rows": raw_count,
        "clean_rows": len(out),
        "duplicates_removed": raw_count - len(out),
    }
    return out, stats


def clean_stock_snapshots(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean stock_snapshots: deduplicate and fill tiny missing-stock gaps per item."""
    raw_count = len(df)
    out = df.copy()

    out["snapshot_date"] = out["snapshot_date"].astype(str).str.strip()
    out["product_code"] = out["product_code"].astype(str).str.strip()
    out["current_stock"] = pd.to_numeric(out["current_stock"], errors="coerce")

    out = out.drop_duplicates(subset=["snapshot_date", "product_code"], keep="first")
    out = out.sort_values(["product_code", "snapshot_date"]).reset_index(drop=True)

    missing_before = int(out["current_stock"].isna().sum())
    # Fill missing stock with that product's previous week count (then next week if week 1 was blank)
    out["current_stock"] = (
        out.groupby("product_code")["current_stock"]
        .transform(lambda s: s.ffill().bfill())
        .fillna(0)
        .clip(lower=0)
        .astype(int)
    )

    stats = {
        "raw_rows": raw_count,
        "clean_rows": len(out),
        "duplicates_removed": raw_count - len(out),
        "missing_stock_filled": missing_before,
    }
    return out, stats


# ---------------------------------------------------------------------------
# SQLite storage (preserves history across weekly uploads)
# ---------------------------------------------------------------------------
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS products (
    product_code   TEXT PRIMARY KEY,
    product_name   TEXT NOT NULL,
    category       TEXT NOT NULL,
    size           TEXT DEFAULT '',
    color          TEXT NOT NULL,
    purchase_cost  INTEGER NOT NULL,
    selling_price  INTEGER NOT NULL,
    date_received  TEXT
);

CREATE TABLE IF NOT EXISTS weekly_sales (
    week_start     TEXT NOT NULL,
    product_code   TEXT NOT NULL,
    units_sold     INTEGER NOT NULL,
    PRIMARY KEY (week_start, product_code),
    FOREIGN KEY (product_code) REFERENCES products(product_code)
);

CREATE TABLE IF NOT EXISTS stock_snapshots (
    snapshot_date  TEXT NOT NULL,
    product_code   TEXT NOT NULL,
    current_stock  INTEGER NOT NULL,
    PRIMARY KEY (snapshot_date, product_code),
    FOREIGN KEY (product_code) REFERENCES products(product_code)
);

CREATE TABLE IF NOT EXISTS upload_history (
    upload_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    uploaded_at    TEXT NOT NULL,
    source_file    TEXT NOT NULL,
    rows_processed INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sales_product ON weekly_sales(product_code);
CREATE INDEX IF NOT EXISTS idx_sales_week ON weekly_sales(week_start);
CREATE INDEX IF NOT EXISTS idx_stock_product ON stock_snapshots(product_code);
CREATE INDEX IF NOT EXISTS idx_stock_date ON stock_snapshots(snapshot_date);
"""


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def save_initial_tables(
    conn: sqlite3.Connection,
    products: pd.DataFrame,
    sales: pd.DataFrame,
    stock: pd.DataFrame,
) -> None:
    """Upsert cleaned tables into shop.db without wiping existing history."""
    with conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO products
                (product_code, product_name, category, size, color, purchase_cost, selling_price, date_received)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            products[
                [
                    "product_code", "product_name", "category", "size",
                    "color", "purchase_cost", "selling_price", "date_received",
                ]
            ].itertuples(index=False, name=None),
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO weekly_sales (week_start, product_code, units_sold)
            VALUES (?, ?, ?)
            """,
            sales[["week_start", "product_code", "units_sold"]].itertuples(index=False, name=None),
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO stock_snapshots (snapshot_date, product_code, current_stock)
            VALUES (?, ?, ?)
            """,
            stock[["snapshot_date", "product_code", "current_stock"]].itertuples(index=False, name=None),
        )

        conn.execute(
            "INSERT INTO upload_history (uploaded_at, source_file, rows_processed) VALUES (?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), "initial_csv_load", len(sales)),
        )


def ingest_owner_upload(
    file_path: Path,
    db_path: Path = DB_PATH,
    week_start: str | None = None,
) -> int:
    """Append a new weekly owner upload (.csv or .xlsx) into shop.db without overwriting history.

    Expected columns:
        product_code, product_name, size, color, current_stock,
        purchase_cost, qty_sold_since_last_update, date_received
    """
    file_path = Path(file_path)
    if file_path.suffix.lower() == ".xlsx":
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)

    # Default week_start to the Monday of the current week
    if week_start is None:
        today = date.today()
        monday = today - timedelta(days=today.weekday())
        week_start = monday.isoformat()
    snapshot_date = (date.fromisoformat(week_start) + timedelta(days=6)).isoformat()

    df = df.drop_duplicates(subset=["product_code"], keep="first").copy()
    df["product_code"] = df["product_code"].astype(str).str.strip()
    df["product_name"] = df["product_name"].astype(str).str.strip()
    df["size"] = df["size"].fillna("").astype(str).str.strip()
    df["color"] = [clean_color(c, code) for c, code in zip(df["color"], df["product_code"])]
    df["current_stock"] = pd.to_numeric(df["current_stock"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["purchase_cost"] = pd.to_numeric(df["purchase_cost"], errors="coerce").fillna(0).astype(int)
    df["qty_sold_since_last_update"] = (
        pd.to_numeric(df["qty_sold_since_last_update"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    )
    df["date_received"] = (
        df["date_received"].replace("", pd.NA).apply(lambda v: None if pd.isna(v) else str(v).strip())
    )

    conn = init_db(db_path)
    try:
        with conn:
            # Update product cost/date_received if already exists, or insert new item
            for row in df.itertuples(index=False):
                existing = conn.execute(
                    "SELECT category, selling_price FROM products WHERE product_code = ?",
                    (row.product_code,),
                ).fetchone()
                category = existing[0] if existing else "Other"
                selling_price = existing[1] if existing else int(round(row.purchase_cost * 1.5, -1))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO products
                        (product_code, product_name, category, size, color, purchase_cost, selling_price, date_received)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row.product_code, row.product_name, category, row.size,
                        row.color, row.purchase_cost, selling_price, row.date_received,
                    ),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO weekly_sales (week_start, product_code, units_sold) VALUES (?, ?, ?)",
                    (week_start, row.product_code, row.qty_sold_since_last_update),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO stock_snapshots (snapshot_date, product_code, current_stock) VALUES (?, ?, ?)",
                    (snapshot_date, row.product_code, row.current_stock),
                )
            conn.execute(
                "INSERT INTO upload_history (uploaded_at, source_file, rows_processed) VALUES (?, ?, ?)",
                (datetime.now().isoformat(timespec="seconds"), file_path.name, len(df)),
            )
    finally:
        conn.close()

    return len(df)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Loading raw CSVs from {DATA_DIR}/ ...")
    raw_products = pd.read_csv(DATA_DIR / "products.csv")
    raw_sales = pd.read_csv(DATA_DIR / "weekly_sales.csv")
    raw_stock = pd.read_csv(DATA_DIR / "stock_snapshots.csv")

    products, p_stats = clean_products(raw_products)
    sales, s_stats = clean_weekly_sales(raw_sales)
    stock, k_stats = clean_stock_snapshots(raw_stock)

    print("\n--- Cleaning Summary ---")
    print(f"products.csv       : {p_stats['raw_rows']:,} -> {p_stats['clean_rows']:,} rows "
          f"(removed {p_stats['duplicates_removed']} dups, fixed {p_stats['colors_fixed']} color typos, "
          f"{p_stats['missing_dates_kept_null']} blank dates kept as NULL)")
    print(f"weekly_sales.csv   : {s_stats['raw_rows']:,} -> {s_stats['clean_rows']:,} rows "
          f"(removed {s_stats['duplicates_removed']} dups)")
    print(f"stock_snapshots.csv: {k_stats['raw_rows']:,} -> {k_stats['clean_rows']:,} rows "
          f"(removed {k_stats['duplicates_removed']} dups, filled {k_stats['missing_stock_filled']} missing stock values)")

    conn = init_db(DB_PATH)
    try:
        save_initial_tables(conn, products, sales, stock)

        print(f"\n--- Verification ({DB_PATH}) ---")
        for tbl in ("products", "weekly_sales", "stock_snapshots", "upload_history"):
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            print(f"  Table {tbl:16s}: {cnt:,} rows")

        print("\nSample check (SSA01-BLK across tables):")
        prod_row = conn.execute(
            "SELECT product_code, product_name, color, purchase_cost, date_received FROM products WHERE product_code = 'SSA01-BLK'"
        ).fetchone()
        print(f"  Product : {prod_row}")
        latest_stock = conn.execute(
            "SELECT snapshot_date, current_stock FROM stock_snapshots WHERE product_code = 'SSA01-BLK' ORDER BY snapshot_date DESC LIMIT 1"
        ).fetchone()
        total_sold = conn.execute(
            "SELECT SUM(units_sold) FROM weekly_sales WHERE product_code = 'SSA01-BLK'"
        ).fetchone()[0]
        print(f"  Latest  : snapshot {latest_stock[0]} -> {latest_stock[1]} pcs on shelf | 2-yr total sold: {total_sold} pcs")
    finally:
        conn.close()

    print(f"\nDone! Clean database saved to {DB_PATH.resolve()}")


if __name__ == "__main__":
    main()