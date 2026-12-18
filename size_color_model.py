import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = Path("shop.db")

SIZE_ORDERS = {
    "Shirt": ["S", "M", "L", "XL", "XXL"],
    "Kurta": ["S", "M", "L", "XL", "XXL"],
    "Kids Wear": ["2-4Y", "4-6Y", "6-8Y", "8-10Y", "10-12Y"],
}

NON_GARMENT_CATEGORIES = {"Silk Saree", "Cotton Saree", "Veshti"}


def resolve_category(category: str, db_path: Path = DB_PATH) -> str:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT DISTINCT category FROM products").fetchall()
    finally:
        conn.close()
    target = category.strip().lower()
    for (cat_name,) in rows:
        if cat_name.lower() == target:
            return str(cat_name)
    raise ValueError(f"Unknown category: {category}")


def load_category_sales(category: str, db_path: Path = DB_PATH) -> tuple[str, pd.DataFrame]:
    canonical_category = resolve_category(category, db_path)
    conn = sqlite3.connect(db_path)
    try:
        query = (
            "SELECT p.product_code, p.product_name, p.category, "
            "COALESCE(p.size, '') AS size, p.color, "
            "COALESCE(SUM(w.units_sold), 0) AS units_sold "
            "FROM products p "
            "LEFT JOIN weekly_sales w ON p.product_code = w.product_code "
            "WHERE LOWER(p.category) = LOWER(?) "
            "GROUP BY p.product_code, p.product_name, p.category, p.size, p.color"
        )
        df = pd.read_sql_query(query, conn, params=(canonical_category,))
    finally:
        conn.close()
    return canonical_category, df


def get_size_demand_share(
    category: str, db_path: Path = DB_PATH
) -> pd.DataFrame | dict:
    canonical_category, df = load_category_sales(category, db_path)
    if canonical_category in NON_GARMENT_CATEGORIES or canonical_category not in SIZE_ORDERS:
        return {
            "category": canonical_category,
            "sizes_applicable": False,
            "message": f"Sizes do not apply to {canonical_category}.",
        }

    size_order = SIZE_ORDERS[canonical_category]
    grouped = (
        df.groupby("size", as_index=False)["units_sold"]
        .sum()
    )
    total_units = int(grouped["units_sold"].sum())
    if total_units > 0:
        grouped["share_pct"] = (grouped["units_sold"] / total_units * 100.0).round(2)
    else:
        grouped["share_pct"] = 0.0

    order_rank = {size: idx for idx, size in enumerate(size_order)}
    grouped["_rank"] = grouped["size"].map(lambda s: order_rank.get(s, len(order_rank)))
    grouped = (
        grouped.sort_values(["_rank", "size"])
        .drop(columns=["_rank"])
        .reset_index(drop=True)
    )
    return grouped[["size", "units_sold", "share_pct"]]


def get_color_demand_share(
    category: str, db_path: Path = DB_PATH
) -> pd.DataFrame:
    _, df = load_category_sales(category, db_path)
    grouped = df.groupby("color", as_index=False)["units_sold"].sum()
    total_units = int(grouped["units_sold"].sum())
    if total_units > 0:
        grouped["share_pct"] = (grouped["units_sold"] / total_units * 100.0).round(2)
    else:
        grouped["share_pct"] = 0.0
    grouped = grouped.sort_values(
        ["units_sold", "color"], ascending=[False, True]
    ).reset_index(drop=True)
    return grouped[["color", "units_sold", "share_pct"]]


def get_size_color_matrix(
    category: str,
    product_name: str | None = None,
    prior_weight: float = 30.0,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    _, df = load_category_sales(category, db_path)

    cat_matrix = (
        df.groupby(["color", "size"], as_index=False)["units_sold"]
        .sum()
        .rename(columns={"units_sold": "category_units"})
    )

    if product_name is not None:
        design_df = df[df["product_name"].str.lower() == product_name.strip().lower()]
        if not design_df.empty:
            valid_combos = design_df[["color", "size"]].drop_duplicates()
            cat_matrix = cat_matrix.merge(valid_combos, on=["color", "size"], how="inner")
            design_grouped = (
                design_df.groupby(["color", "size"], as_index=False)["units_sold"]
                .sum()
                .rename(columns={"units_sold": "design_units"})
            )
            matrix = cat_matrix.merge(design_grouped, on=["color", "size"], how="left")
            matrix["design_units"] = matrix["design_units"].fillna(0).astype(int)
        else:
            matrix = cat_matrix.copy()
            matrix["design_units"] = 0

        cat_total = float(matrix["category_units"].sum())
        if cat_total > 0:
            matrix["category_share"] = matrix["category_units"] / cat_total
        else:
            matrix["category_share"] = 1.0 / len(matrix)

        design_total = float(matrix["design_units"].sum())
        matrix["smoothed_share"] = (
            matrix["design_units"] + prior_weight * matrix["category_share"]
        ) / (design_total + prior_weight)
    else:
        matrix = cat_matrix.copy()
        cat_total = float(matrix["category_units"].sum())
        if cat_total > 0:
            matrix["category_share"] = matrix["category_units"] / cat_total
        else:
            matrix["category_share"] = 1.0 / len(matrix)
        matrix["design_units"] = matrix["category_units"]
        matrix["smoothed_share"] = matrix["category_share"]

    matrix["share_pct"] = (matrix["smoothed_share"] * 100.0).round(2)
    matrix = matrix.sort_values(
        ["smoothed_share", "color", "size"], ascending=[False, True, True]
    ).reset_index(drop=True)
    return matrix[
        [
            "color",
            "size",
            "category_units",
            "category_share",
            "design_units",
            "smoothed_share",
            "share_pct",
        ]
    ]


def plan_order_split(
    category: str,
    total_qty: int,
    product_name: str | None = None,
    prior_weight: float = 30.0,
    db_path: Path = DB_PATH,
) -> dict:
    canonical_category = resolve_category(category, db_path)
    matrix = get_size_color_matrix(
        canonical_category,
        product_name=product_name,
        prior_weight=prior_weight,
        db_path=db_path,
    )

    qty_int = int(total_qty)
    if qty_int <= 0 or matrix.empty:
        return {
            "category": canonical_category,
            "product_name": product_name,
            "total_qty": qty_int,
            "allocations": [],
        }

    shares = matrix["smoothed_share"].to_numpy(dtype=float)
    share_sum = float(shares.sum())
    if share_sum > 0:
        shares = shares / share_sum
    else:
        shares = np.full(len(matrix), 1.0 / len(matrix))

    raw_alloc = shares * qty_int
    base_alloc = np.floor(raw_alloc).astype(int)
    remainder_qty = qty_int - int(base_alloc.sum())
    if remainder_qty > 0:
        remainders = raw_alloc - base_alloc
        top_indices = np.argsort(-remainders, kind="stable")[:remainder_qty]
        base_alloc[top_indices] += 1

    matrix = matrix.copy()
    matrix["recommended_qty"] = base_alloc

    positive = matrix[matrix["recommended_qty"] > 0].sort_values(
        ["recommended_qty", "smoothed_share", "color", "size"],
        ascending=[False, False, True, True],
    )

    allocations = [
        {
            "color": str(row["color"]),
            "size": str(row["size"]),
            "share_pct": round(float(row["smoothed_share"] * 100.0), 2),
            "recommended_qty": int(row["recommended_qty"]),
        }
        for _, row in positive.iterrows()
    ]

    return {
        "category": canonical_category,
        "product_name": product_name,
        "total_qty": qty_int,
        "allocations": allocations,
    }


def print_order_split(split: dict) -> None:
    label = split["category"]
    if split["product_name"]:
        label = f"{label} - {split['product_name']}"
    print(f"\n=== ORDER SPLIT PLAN: {label} (Target: {split['total_qty']} pieces) ===")
    alloc_df = pd.DataFrame(split["allocations"])
    if alloc_df.empty:
        print("No allocations.")
        return
    print(alloc_df.to_string(index=False))
    allocated_sum = sum(item["recommended_qty"] for item in split["allocations"])
    print(f"Total Allocated: {allocated_sum} / {split['total_qty']}")


def main() -> None:
    print("=== SIZE DEMAND SHARE TABLES ===")
    for cat in ("Shirt", "Kurta", "Kids Wear"):
        print(f"\n-- {cat} --")
        size_df = get_size_demand_share(cat, DB_PATH)
        print(size_df.to_string(index=False))

    print("\n=== COLOR DEMAND SHARE TABLES ===")
    for cat in ("Silk Saree", "Shirt"):
        print(f"\n-- {cat} --")
        color_df = get_color_demand_share(cat, DB_PATH)
        print(color_df.to_string(index=False))

    shirt_split = plan_order_split("Shirt", 100, db_path=DB_PATH)
    print_order_split(shirt_split)

    silk_split = plan_order_split("Silk Saree", 30, db_path=DB_PATH)
    print_order_split(silk_split)


if __name__ == "__main__":
    main()
