import inspect
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import approvals
import forecast_model
import grouping_and_alerts
import reports
import size_color_model

DB_PATH = Path("shop.db")

VALID_CATEGORIES = [
    "Silk Saree",
    "Cotton Saree",
    "Shirt",
    "Kurta",
    "Kids Wear",
    "Veshti",
]

VALID_GROUPS = [
    "Fast Seller",
    "Steady",
    "Slow",
    "Dead Stock",
]

_MODEL_CACHE = {"model": None}


def _to_json_safe(value):
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return _to_json_records(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        return None if np.isnan(val) else val
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _to_json_records(df: pd.DataFrame) -> list[dict]:
    records = df.to_dict(orient="records")
    return [_to_json_safe(row) for row in records]


def _is_valid_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_category(category: str) -> tuple[str | None, dict | None]:
    if not isinstance(category, str) or not category.strip():
        return None, {
            "error": (
                f"Invalid category '{category}'. "
                f"Valid categories are: {', '.join(VALID_CATEGORIES)}."
            )
        }
    target = category.strip().lower()
    for valid in VALID_CATEGORIES:
        if valid.lower() == target:
            return valid, None
    return None, {
        "error": (
            f"Unknown category '{category}'. "
            f"Valid categories are: {', '.join(VALID_CATEGORIES)}."
        )
    }


def _validate_group(group_label: str) -> tuple[str | None, dict | None]:
    if not isinstance(group_label, str) or not group_label.strip():
        return None, {
            "error": (
                f"Invalid group_label '{group_label}'. "
                f"Valid groups are: {', '.join(VALID_GROUPS)}."
            )
        }
    target = group_label.strip().lower()
    for valid in VALID_GROUPS:
        if valid.lower() == target:
            return valid, None
    return None, {
        "error": (
            f"Unknown group_label '{group_label}'. "
            f"Valid groups are: {', '.join(VALID_GROUPS)}."
        )
    }


def _get_cached_model():
    if _MODEL_CACHE["model"] is None:
        _MODEL_CACHE["model"] = forecast_model.train_final_model(DB_PATH)
    return _MODEL_CACHE["model"]


def tool_search_products(query: str, limit: int = 10) -> dict:
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be a non-empty string."}
    if not _is_valid_int(limit) or limit < 1:
        return {"error": "limit must be a positive integer (>= 1)."}

    term = query.strip()
    pattern = f"%{term.lower()}%"

    conn = sqlite3.connect(DB_PATH)
    try:
        latest_snap = conn.execute(
            "SELECT MAX(snapshot_date) FROM stock_snapshots"
        ).fetchone()[0]
        sql = (
            "SELECT p.product_code, p.product_name, p.category, "
            "p.color, COALESCE(p.size, '') AS size, "
            "p.purchase_cost, p.selling_price, "
            "COALESCE(s.current_stock, 0) AS current_stock "
            "FROM products p "
            "LEFT JOIN stock_snapshots s "
            "ON p.product_code = s.product_code AND s.snapshot_date = ? "
            "WHERE LOWER(p.product_code) LIKE ? "
            "OR LOWER(p.product_name) LIKE ? "
            "OR LOWER(p.category) LIKE ? "
            "OR LOWER(p.color) LIKE ? "
            "OR LOWER(COALESCE(p.size, '')) LIKE ? "
            "ORDER BY current_stock DESC, p.product_code ASC"
        )
        df = pd.read_sql_query(
            sql,
            conn,
            params=(latest_snap, pattern, pattern, pattern, pattern, pattern),
        )
    finally:
        conn.close()

    total_matches = int(len(df))
    items = _to_json_records(df.head(limit))
    return {
        "query": term,
        "total_matches": total_matches,
        "returned_count": len(items),
        "items": items,
    }


def tool_get_slow_stock(
    days: int = 60,
    max_units_sold: int = 2,
    min_stock: int = 5,
    limit: int = 10,
) -> dict:
    if not _is_valid_int(days) or days < 1:
        return {"error": "days must be a positive integer (>= 1)."}
    if not _is_valid_int(max_units_sold) or max_units_sold < 0:
        return {"error": "max_units_sold must be a non-negative integer (>= 0)."}
    if not _is_valid_int(min_stock) or min_stock < 1:
        return {"error": "min_stock must be a positive integer (>= 1)."}
    if not _is_valid_int(limit) or limit < 1:
        return {"error": "limit must be a positive integer (>= 1)."}

    slow_df = reports.get_slow_stock(
        days=days,
        max_units_sold=max_units_sold,
        min_stock=min_stock,
        db_path=DB_PATH,
    )
    total_slow_count = int(len(slow_df))
    total_money_tied_up = int(slow_df["money_tied_up"].sum()) if not slow_df.empty else 0
    items = _to_json_records(slow_df.head(limit))

    return {
        "days": days,
        "max_units_sold": max_units_sold,
        "min_stock": min_stock,
        "total_slow_count": total_slow_count,
        "total_money_tied_up": total_money_tied_up,
        "returned_count": len(items),
        "items": items,
    }


def tool_get_money_tied_up(category: str | None = None) -> dict:
    canonical_category = None
    if category is not None:
        canonical_category, err = _validate_category(category)
        if err is not None:
            return err

    total_value, summary_df = reports.get_money_tied_up(
        category=canonical_category, db_path=DB_PATH
    )
    return {
        "category": canonical_category,
        "total_stock_value": int(total_value),
        "categories": _to_json_records(summary_df),
    }


def tool_forecast_demand(product_code: str, weeks_ahead: int = 4) -> dict:
    if not isinstance(product_code, str) or not product_code.strip():
        return {"error": "product_code must be a non-empty string."}
    if not _is_valid_int(weeks_ahead) or not (1 <= weeks_ahead <= 16):
        return {"error": "weeks_ahead must be an integer between 1 and 16."}

    code_input = product_code.strip()
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT product_code FROM products WHERE LOWER(product_code) = LOWER(?)",
            (code_input,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return {
            "error": (
                f"Unknown product_code '{product_code}'. "
                "Use search_products first to look up valid product codes."
            )
        }

    exact_code = str(row[0])
    model = _get_cached_model()
    forecast = forecast_model.forecast_demand(
        product_code=exact_code,
        weeks_ahead=weeks_ahead,
        model=model,
        db_path=DB_PATH,
    )
    return _to_json_safe(forecast)


def tool_get_size_color_advice(
    category: str,
    total_qty: int | None = None,
    product_name: str | None = None,
) -> dict:
    canonical_category, err = _validate_category(category)
    if err is not None:
        return err

    if product_name is not None:
        if not isinstance(product_name, str):
            return {"error": "product_name must be a string if provided."}
        product_name = product_name.strip() or None

    if total_qty is not None:
        if not _is_valid_int(total_qty) or total_qty < 1:
            return {"error": "total_qty must be a positive integer (>= 1)."}
        split = size_color_model.plan_order_split(
            category=canonical_category,
            total_qty=total_qty,
            product_name=product_name,
            db_path=DB_PATH,
        )
        return _to_json_safe(split)

    size_share = size_color_model.get_size_demand_share(
        canonical_category, db_path=DB_PATH
    )
    color_share = size_color_model.get_color_demand_share(
        canonical_category, db_path=DB_PATH
    )
    return {
        "category": canonical_category,
        "product_name": product_name,
        "size_demand_share": _to_json_safe(size_share),
        "color_demand_share": _to_json_records(color_share),
    }


def tool_get_inventory_groups(
    group_label: str | None = None,
    limit: int = 10,
) -> dict:
    if not _is_valid_int(limit) or limit < 1:
        return {"error": "limit must be a positive integer (>= 1)."}

    canonical_group = None
    if group_label is not None:
        canonical_group, err = _validate_group(group_label)
        if err is not None:
            return err

    grouped = grouping_and_alerts.group_items(db_path=DB_PATH)
    summary_df = grouped["summary"]
    items_df = grouped["items"]

    if canonical_group is not None:
        filtered = items_df[items_df["group_label"] == canonical_group]
    else:
        filtered = items_df

    filtered = filtered.sort_values("money_tied_up", ascending=False)
    top_items = _to_json_records(filtered.head(limit))

    return {
        "group_label": canonical_group,
        "summary": _to_json_records(summary_df),
        "total_matching_items": int(len(filtered)),
        "returned_count": len(top_items),
        "items": top_items,
    }


def tool_get_sales_alerts() -> dict:
    alerts = grouping_and_alerts.get_all_alerts(db_path=DB_PATH)
    zero_streaks = _to_json_safe(alerts["zero_streaks"])
    bulk_orders = _to_json_safe(alerts["bulk_orders"])
    return {
        "zero_streak_count": len(zero_streaks),
        "bulk_order_count": len(bulk_orders),
        "zero_streaks": zero_streaks,
        "bulk_orders": bulk_orders,
    }


def tool_draft_supplier_order(
    category: str | None = None,
    total_qty: int = 10,
    product_code: str | None = None,
    supplier_name: str = "Supplier",
    notes: str = "",
) -> dict:
    if not _is_valid_int(total_qty) or total_qty < 1:
        return {"error": "total_qty must be a positive integer (>= 1)."}
    if supplier_name is not None and not isinstance(supplier_name, str):
        return {"error": "supplier_name must be a string."}
    if notes is not None and not isinstance(notes, str):
        return {"error": "notes must be a string."}

    clean_code = None
    if product_code is not None:
        if not isinstance(product_code, str):
            return {"error": "product_code must be a string."}
        clean_code = product_code.strip() or None

    canonical_category = None
    if clean_code is None:
        if category is None:
            return {
                "error": (
                    "Provide either product_code or category "
                    f"({', '.join(VALID_CATEGORIES)}) to draft an order."
                )
            }
        canonical_category, err = _validate_category(category)
        if err is not None:
            return err

    draft = approvals.create_order_draft(
        category=canonical_category,
        total_qty=total_qty,
        product_code=clean_code,
        supplier_name=supplier_name or "Supplier",
        notes=notes or "",
        db_path=DB_PATH,
    )
    if "error" in draft:
        return _to_json_safe(draft)

    draft["approval_note"] = (
        "Order draft saved with status 'pending' for owner approval. "
        "Nothing has been sent to the supplier."
    )
    return _to_json_safe(draft)


TOOL_REGISTRY = {
    "search_products": tool_search_products,
    "get_slow_stock": tool_get_slow_stock,
    "get_money_tied_up": tool_get_money_tied_up,
    "forecast_demand": tool_forecast_demand,
    "get_size_color_advice": tool_get_size_color_advice,
    "get_inventory_groups": tool_get_inventory_groups,
    "get_sales_alerts": tool_get_sales_alerts,
    "draft_supplier_order": tool_draft_supplier_order,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": (
                "Search textile shop products by keyword across product code, "
                "product name, category, color, or size to find exact product codes "
                "and current stock."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keyword such as 'Banarasi', 'Maroon', 'Shirt', or 'SSA04'.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matching items to return (default 10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_slow_stock",
            "description": (
                "Find slow-moving items that still have stock on the shelf but sold "
                "very few units over a recent number of days, ranked by money tied up."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {
                        "type": "integer",
                        "description": "Lookback window in days (default 60).",
                    },
                    "max_units_sold": {
                        "type": "integer",
                        "description": "Maximum units sold in the window to qualify as slow (default 2).",
                    },
                    "min_stock": {
                        "type": "integer",
                        "description": "Minimum current stock pieces required (default 5).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of items to return (default 10).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_money_tied_up",
            "description": (
                "Get total capital tied up in current inventory at purchase cost, "
                "broken down by category or filtered to one specific category."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": VALID_CATEGORIES,
                        "description": "Optional category filter.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forecast_demand",
            "description": (
                "Predict future weekly demand for a specific product_code using the "
                "festival-aware demand model and compute suggested reorder quantity "
                "against current stock."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_code": {
                        "type": "string",
                        "description": "Exact product code from search_products (e.g. 'SSA04-MAR').",
                    },
                    "weeks_ahead": {
                        "type": "integer",
                        "description": "Number of future weeks to forecast, between 1 and 16 (default 4).",
                    },
                },
                "required": ["product_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_size_color_advice",
            "description": (
                "Get historical size and color demand shares for a category, or split "
                "a planned purchase order of total_qty pieces into exact color/size quantities."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": VALID_CATEGORIES,
                        "description": "Product category to analyze or split.",
                    },
                    "total_qty": {
                        "type": "integer",
                        "description": "Optional total pieces to order; when provided, returns exact piece allocations.",
                    },
                    "product_name": {
                        "type": "string",
                        "description": "Optional design name to tailor the split using Bayesian smoothing.",
                    },
                },
                "required": ["category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inventory_groups",
            "description": (
                "Summarize the 4 K-Means inventory health groups (Fast Seller, Steady, "
                "Slow, Dead Stock) and list top items by money tied up."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_label": {
                        "type": "string",
                        "enum": VALID_GROUPS,
                        "description": "Optional group filter.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of top items to return (default 10).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sales_alerts",
            "description": (
                "Retrieve unusual sales anomaly alerts: sudden zero-sale streaks on "
                "normally active in-stock items and one-off bulk order spikes."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draft_supplier_order",
            "description": (
                "Draft a supplier purchase order (saved as pending for owner approval, "
                "never auto-sent) either for one specific product_code or for a "
                "category split across sizes and colors by total_qty."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": VALID_CATEGORIES,
                        "description": "Category to order with demand-based size/color split (used when product_code is not given).",
                    },
                    "total_qty": {
                        "type": "integer",
                        "description": "Total pieces to order (must be >= 1, default 10).",
                    },
                    "product_code": {
                        "type": "string",
                        "description": "Optional exact product code if ordering one specific SKU.",
                    },
                    "supplier_name": {
                        "type": "string",
                        "description": "Optional supplier name for the draft message (default 'Supplier').",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional delivery or order notes for the supplier.",
                    },
                },
                "required": ["total_qty"],
            },
        },
    },
]


def run_tool(tool_name: str, arguments: dict | None = None) -> dict:
    if not isinstance(tool_name, str) or tool_name not in TOOL_REGISTRY:
        return {
            "error": (
                f"Unknown tool '{tool_name}'. "
                f"Valid tools are: {', '.join(TOOL_REGISTRY.keys())}."
            )
        }

    if arguments is None:
        parsed_args = {}
    elif isinstance(arguments, dict):
        parsed_args = arguments
    else:
        return {"error": "arguments must be a dictionary or None."}

    fn = TOOL_REGISTRY[tool_name]
    sig = inspect.signature(fn)
    valid_params = set(sig.parameters.keys())
    unexpected = set(parsed_args.keys()) - valid_params
    if unexpected:
        return {
            "error": (
                f"Unexpected arguments for '{tool_name}': "
                f"{', '.join(sorted(unexpected))}."
            )
        }

    required_params = {
        name
        for name, param in sig.parameters.items()
        if param.default is inspect.Parameter.empty
    }
    missing = required_params - set(parsed_args.keys())
    if missing:
        return {
            "error": (
                f"Missing required arguments for '{tool_name}': "
                f"{', '.join(sorted(missing))}."
            )
        }

    try:
        result = fn(**parsed_args)
    except Exception as exc:
        return {"error": f"Tool '{tool_name}' failed: {exc}"}

    return _to_json_safe(result)


def main() -> None:
    tests = []

    search_res = run_tool("search_products", {"query": "Silk Saree", "limit": 3})
    tests.append(("search_products", search_res))

    silk_code = search_res["items"][0]["product_code"]
    forecast_res = run_tool(
        "forecast_demand", {"product_code": silk_code, "weeks_ahead": 6}
    )
    tests.append(("forecast_demand", forecast_res))

    slow_res = run_tool(
        "get_slow_stock", {"days": 60, "max_units_sold": 2, "min_stock": 5, "limit": 3}
    )
    tests.append(("get_slow_stock", slow_res))

    money_res = run_tool("get_money_tied_up", {})
    tests.append(("get_money_tied_up", money_res))

    split_res = run_tool(
        "get_size_color_advice", {"category": "Shirt", "total_qty": 100}
    )
    tests.append(("get_size_color_advice", split_res))

    groups_res = run_tool(
        "get_inventory_groups", {"group_label": "Dead Stock", "limit": 3}
    )
    tests.append(("get_inventory_groups", groups_res))

    alerts_res = run_tool("get_sales_alerts", {})
    tests.append(("get_sales_alerts", alerts_res))

    invalid_res = run_tool("get_money_tied_up", {"category": "invalid"})
    tests.append(("invalid_call_get_money_tied_up", invalid_res))

    print(f"Registered TOOL_SCHEMAS count: {len(TOOL_SCHEMAS)}")
    for label, output in tests:
        serialized = json.dumps(output, indent=2)
        print(f"\n=== TEST: {label} (JSON valid, {len(serialized)} chars) ===")
        print(serialized)


if __name__ == "__main__":
    main()
