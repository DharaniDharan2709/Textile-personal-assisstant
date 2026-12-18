import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import agent
from tools import run_tool

DB_PATH = Path("shop.db")
RESULTS_PATH = Path("eval_results.json")


def _extract_reply_numbers(reply: str) -> list[str]:
    no_commas = reply.replace(",", "")
    return re.findall(r"\d+(?:\.\d+)?", no_commas)


def _number_in_reply(target: int | float, reply_nums: list[str], tol: float = 0.0) -> bool:
    if tol == 0.0 and isinstance(target, int):
        target_str = str(target)
        return target_str in reply_nums
    target_val = float(target)
    for token in reply_nums:
        try:
            if abs(float(token) - target_val) <= tol:
                return True
        except ValueError:
            continue
    return False


def _gt_money(args: dict) -> list[tuple[int | float, float]]:
    gt = run_tool("get_money_tied_up", args)
    return [(int(gt["total_stock_value"]), 0.0)]


def _gt_slow_stock(args: dict, mode: str = "count_or_value") -> list[tuple[int | float, float]]:
    gt = run_tool("get_slow_stock", args)
    if mode == "value":
        return [(int(gt["total_money_tied_up"]), 0.0)]
    if gt["items"]:
        return [
            (int(gt["total_slow_count"]), 0.0),
            (int(gt["items"][0]["money_tied_up"]), 0.0),
        ]
    return [(int(gt["total_slow_count"]), 0.0)]


def _gt_search(args: dict) -> list[tuple[int | float, float]]:
    gt = run_tool("search_products", args)
    if not gt.get("items"):
        return [(0, 0.0)]
    first = gt["items"][0]
    return [(int(first["current_stock"]), 0.0)]


def _gt_forecast(args: dict) -> list[tuple[int | float, float]]:
    gt = run_tool("forecast_demand", args)
    return [(float(gt["total_expected_demand"]), 0.15)]


def _gt_size_color(args: dict) -> list[tuple[int | float, float]]:
    gt = run_tool("get_size_color_advice", args)
    if "total_qty" in gt and gt["total_qty"] is not None:
        return [
            (int(gt["total_qty"]), 0.0),
            (int(gt["allocations"][0]["recommended_qty"]), 0.0),
        ]
    color_top = gt["color_demand_share"][0]
    return [(float(color_top["share_pct"]), 0.1)]


def _gt_groups(args: dict) -> list[tuple[int | float, float]]:
    gt = run_tool("get_inventory_groups", args)
    label = gt.get("group_label")
    if label:
        summary_row = next(
            row for row in gt["summary"] if row["group_label"] == label
        )
        return [(int(summary_row["item_count"]), 0.0)]
    return [
        (int(gt["summary"][0]["item_count"]), 0.0),
        (int(gt["summary"][-1]["item_count"]), 0.0),
    ]


def _gt_alerts(mode: str = "both") -> list[tuple[int | float, float]]:
    gt = run_tool("get_sales_alerts", {})
    if mode == "zero":
        return [(int(gt["zero_streak_count"]), 0.0)]
    if mode == "bulk":
        return [(int(gt["bulk_order_count"]), 0.0)]
    return [
        (int(gt["zero_streak_count"]), 0.0),
        (int(gt["bulk_order_count"]), 0.0),
    ]


def _gt_draft(args: dict) -> list[tuple[int | float, float]]:
    split_or_qty = int(args["total_qty"])
    return [(split_or_qty, 0.0)]


def build_test_cases() -> list[dict]:
    cases = [
        {
            "id": 1,
            "question": "How much total money is tied up in our entire shop inventory right now?",
            "expected_tool": "get_money_tied_up",
            "expected_args": {},
            "ground_truth_fn": lambda: _gt_money({}),
        },
        {
            "id": 2,
            "question": "How much money is tied up in Silk Sarees right now?",
            "expected_tool": "get_money_tied_up",
            "expected_args": {"category": "Silk Saree"},
            "ground_truth_fn": lambda: _gt_money({"category": "Silk Saree"}),
        },
        {
            "id": 3,
            "question": "What is the current stock value of Cotton Sarees?",
            "expected_tool": "get_money_tied_up",
            "expected_args": {"category": "Cotton Saree"},
            "ground_truth_fn": lambda: _gt_money({"category": "Cotton Saree"}),
        },
        {
            "id": 4,
            "question": "How much capital do we have locked up in Shirts?",
            "expected_tool": "get_money_tied_up",
            "expected_args": {"category": "Shirt"},
            "ground_truth_fn": lambda: _gt_money({"category": "Shirt"}),
        },
        {
            "id": 5,
            "question": "Tell me the total stock value for Kurta items.",
            "expected_tool": "get_money_tied_up",
            "expected_args": {"category": "Kurta"},
            "ground_truth_fn": lambda: _gt_money({"category": "Kurta"}),
        },
        {
            "id": 6,
            "question": "How much money is sitting in Kids Wear inventory?",
            "expected_tool": "get_money_tied_up",
            "expected_args": {"category": "Kids Wear"},
            "ground_truth_fn": lambda: _gt_money({"category": "Kids Wear"}),
        },
        {
            "id": 7,
            "question": "What is the total purchase cost value of Veshtis in stock?",
            "expected_tool": "get_money_tied_up",
            "expected_args": {"category": "Veshti"},
            "ground_truth_fn": lambda: _gt_money({"category": "Veshti"}),
        },
        {
            "id": 8,
            "question": "Give me our total inventory capital value and category breakdown.",
            "expected_tool": "get_money_tied_up",
            "expected_args": {},
            "ground_truth_fn": lambda: _gt_money({}),
        },
        {
            "id": 9,
            "question": "Which items are slow-moving over the last 60 days?",
            "expected_tool": "get_slow_stock",
            "expected_args": {"days": 60, "max_units_sold": 2, "min_stock": 5},
            "ground_truth_fn": lambda: _gt_slow_stock({"days": 60, "max_units_sold": 2, "min_stock": 5}),
        },
        {
            "id": 10,
            "question": "Show me slow stock in the last 30 days with at least 5 pieces in stock.",
            "expected_tool": "get_slow_stock",
            "expected_args": {"days": 30, "max_units_sold": 2, "min_stock": 5},
            "ground_truth_fn": lambda: _gt_slow_stock({"days": 30, "max_units_sold": 2, "min_stock": 5}),
        },
        {
            "id": 11,
            "question": "How much total money is tied up in slow-moving stock over the past 60 days?",
            "expected_tool": "get_slow_stock",
            "expected_args": {"days": 60, "max_units_sold": 2, "min_stock": 5},
            "ground_truth_fn": lambda: _gt_slow_stock({"days": 60, "max_units_sold": 2, "min_stock": 5}, mode="value"),
        },
        {
            "id": 12,
            "question": "List slow-moving items with at least 10 pieces on the shelf that sold 2 or fewer units in 60 days.",
            "expected_tool": "get_slow_stock",
            "expected_args": {"days": 60, "max_units_sold": 2, "min_stock": 10},
            "ground_truth_fn": lambda: _gt_slow_stock({"days": 60, "max_units_sold": 2, "min_stock": 10}),
        },
        {
            "id": 13,
            "question": "Find items with 0 units sold in the last 45 days and at least 8 pieces in stock.",
            "expected_tool": "get_slow_stock",
            "expected_args": {"days": 45, "max_units_sold": 0, "min_stock": 8},
            "ground_truth_fn": lambda: _gt_slow_stock({"days": 45, "max_units_sold": 0, "min_stock": 8}),
        },
        {
            "id": 14,
            "question": "What are the top 5 slow-moving products over the last 90 days with at least 5 units in stock?",
            "expected_tool": "get_slow_stock",
            "expected_args": {"days": 90, "max_units_sold": 2, "min_stock": 5, "limit": 5},
            "ground_truth_fn": lambda: _gt_slow_stock({"days": 90, "max_units_sold": 2, "min_stock": 5, "limit": 5}),
        },
        {
            "id": 15,
            "question": "Which slow items with at least 15 pieces in stock sold 2 or fewer units in the past 60 days?",
            "expected_tool": "get_slow_stock",
            "expected_args": {"days": 60, "max_units_sold": 2, "min_stock": 15},
            "ground_truth_fn": lambda: _gt_slow_stock({"days": 60, "max_units_sold": 2, "min_stock": 15}),
        },
        {
            "id": 16,
            "question": "Search our catalog for Banarasi Brocade sarees and tell me their stock counts.",
            "expected_tool": "search_products",
            "expected_args": {"query": "Banarasi Brocade"},
            "ground_truth_fn": lambda: _gt_search({"query": "Banarasi Brocade"}),
        },
        {
            "id": 17,
            "question": "Do we have Mysore Silk Plain in stock? Show product codes and stock.",
            "expected_tool": "search_products",
            "expected_args": {"query": "Mysore Silk Plain"},
            "ground_truth_fn": lambda: _gt_search({"query": "Mysore Silk Plain"}),
        },
        {
            "id": 18,
            "question": "Look up Silk Veshti Zari Border and tell me how many pieces are in stock.",
            "expected_tool": "search_products",
            "expected_args": {"query": "Silk Veshti Zari Border"},
            "ground_truth_fn": lambda: _gt_search({"query": "Silk Veshti Zari Border"}),
        },
        {
            "id": 19,
            "question": "Search for Boys Festive Dhoti Set in our inventory.",
            "expected_tool": "search_products",
            "expected_args": {"query": "Boys Festive Dhoti Set"},
            "ground_truth_fn": lambda: _gt_search({"query": "Boys Festive Dhoti Set"}),
        },
        {
            "id": 20,
            "question": "Find Chettinad Cotton Checks products and their current stock.",
            "expected_tool": "search_products",
            "expected_args": {"query": "Chettinad Cotton Checks"},
            "ground_truth_fn": lambda: _gt_search({"query": "Chettinad Cotton Checks"}),
        },
        {
            "id": 21,
            "question": "Search our products for Chikankari Kurta and give the stock numbers.",
            "expected_tool": "search_products",
            "expected_args": {"query": "Chikankari Kurta"},
            "ground_truth_fn": lambda: _gt_search({"query": "Chikankari Kurta"}),
        },
        {
            "id": 22,
            "question": "Look up Half Sleeve Cotton shirts and tell me their stock.",
            "expected_tool": "search_products",
            "expected_args": {"query": "Half Sleeve Cotton"},
            "ground_truth_fn": lambda: _gt_search({"query": "Half Sleeve Cotton"}),
        },
        {
            "id": 23,
            "question": "Forecast demand for SSA04-MAR over the next 4 weeks.",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "SSA04-MAR", "weeks_ahead": 4},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "SSA04-MAR", "weeks_ahead": 4}),
        },
        {
            "id": 24,
            "question": "What is the 8-week demand forecast and reorder quantity for SSA04-MAR?",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "SSA04-MAR", "weeks_ahead": 8},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "SSA04-MAR", "weeks_ahead": 8}),
        },
        {
            "id": 25,
            "question": "How many units of SHI07-NAV-L are expected to sell in the next 6 weeks?",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "SHI07-NAV-L", "weeks_ahead": 6},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "SHI07-NAV-L", "weeks_ahead": 6}),
        },
        {
            "id": 26,
            "question": "Predict 12 weeks of demand for VES03-WHT and tell me the reorder quantity.",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "VES03-WHT", "weeks_ahead": 12},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "VES03-WHT", "weeks_ahead": 12}),
        },
        {
            "id": 27,
            "question": "Forecast demand for Short Kurta Daily (KUR04-WHT-M) for the next 4 weeks.",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "KUR04-WHT-M", "weeks_ahead": 4},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "KUR04-WHT-M", "weeks_ahead": 4}),
        },
        {
            "id": 28,
            "question": "How much demand do you forecast for KID05-YEL-4to6Y over the next 8 weeks?",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "KID05-YEL-4to6Y", "weeks_ahead": 8},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "KID05-YEL-4to6Y", "weeks_ahead": 8}),
        },
        {
            "id": 29,
            "question": "Give me a 6-week demand forecast for Handloom Cotton Stripes (CSA05-GRN).",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "CSA05-GRN", "weeks_ahead": 6},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "CSA05-GRN", "weeks_ahead": 6}),
        },
        {
            "id": 30,
            "question": "What is the 4-week demand forecast for Mysore Silk Plain (SSA05-PNK)?",
            "expected_tool": "forecast_demand",
            "expected_args": {"product_code": "SSA05-PNK", "weeks_ahead": 4},
            "ground_truth_fn": lambda: _gt_forecast({"product_code": "SSA05-PNK", "weeks_ahead": 4}),
        },
        {
            "id": 31,
            "question": "I want to reorder 50 Shirts. How should I split them by size and color?",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Shirt", "total_qty": 50},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Shirt", "total_qty": 50}),
        },
        {
            "id": 32,
            "question": "Plan an order split for 80 Kurtas across sizes and colors.",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Kurta", "total_qty": 80},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Kurta", "total_qty": 80}),
        },
        {
            "id": 33,
            "question": "How should I split an order of 40 Kids Wear pieces by size and color?",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Kids Wear", "total_qty": 40},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Kids Wear", "total_qty": 40}),
        },
        {
            "id": 34,
            "question": "Give me a color split for ordering 30 Silk Sarees.",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Silk Saree", "total_qty": 30},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Silk Saree", "total_qty": 30}),
        },
        {
            "id": 35,
            "question": "Which Shirt colors and sizes sell the most by share percentage?",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Shirt"},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Shirt"}),
        },
        {
            "id": 36,
            "question": "What are the most popular colors for Silk Sarees and their share percentages?",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Silk Saree"},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Silk Saree"}),
        },
        {
            "id": 37,
            "question": "Show me the size and color demand percentages for Kurta.",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Kurta"},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Kurta"}),
        },
        {
            "id": 38,
            "question": "What colors and sizes have the highest demand share in Kids Wear?",
            "expected_tool": "get_size_color_advice",
            "expected_args": {"category": "Kids Wear"},
            "ground_truth_fn": lambda: _gt_size_color({"category": "Kids Wear"}),
        },
        {
            "id": 39,
            "question": "Show me the 4-group inventory health summary across Fast Seller, Steady, Slow, and Dead Stock.",
            "expected_tool": "get_inventory_groups",
            "expected_args": {},
            "ground_truth_fn": lambda: _gt_groups({}),
        },
        {
            "id": 40,
            "question": "How many items are in the Fast Seller group and which are the top ones?",
            "expected_tool": "get_inventory_groups",
            "expected_args": {"group_label": "Fast Seller"},
            "ground_truth_fn": lambda: _gt_groups({"group_label": "Fast Seller"}),
        },
        {
            "id": 41,
            "question": "Show me the Dead Stock inventory group count and top Dead Stock items.",
            "expected_tool": "get_inventory_groups",
            "expected_args": {"group_label": "Dead Stock"},
            "ground_truth_fn": lambda: _gt_groups({"group_label": "Dead Stock"}),
        },
        {
            "id": 42,
            "question": "How many SKUs are in the Slow inventory group?",
            "expected_tool": "get_inventory_groups",
            "expected_args": {"group_label": "Slow"},
            "ground_truth_fn": lambda: _gt_groups({"group_label": "Slow"}),
        },
        {
            "id": 43,
            "question": "Give me the Steady inventory group item count and top items.",
            "expected_tool": "get_inventory_groups",
            "expected_args": {"group_label": "Steady"},
            "ground_truth_fn": lambda: _gt_groups({"group_label": "Steady"}),
        },
        {
            "id": 44,
            "question": "Are there any unusual sales drops or bulk order alerts I should check?",
            "expected_tool": "get_sales_alerts",
            "expected_args": {},
            "ground_truth_fn": lambda: _gt_alerts("both"),
        },
        {
            "id": 45,
            "question": "Check how many normally active items have zero-sale streaks right now.",
            "expected_tool": "get_sales_alerts",
            "expected_args": {},
            "ground_truth_fn": lambda: _gt_alerts("zero"),
        },
        {
            "id": 46,
            "question": "Were there any unusual single-item bulk order spikes in our sales alerts?",
            "expected_tool": "get_sales_alerts",
            "expected_args": {},
            "ground_truth_fn": lambda: _gt_alerts("bulk"),
        },
        {
            "id": 47,
            "question": "Give me a full summary of all zero-streak and bulk-order sales alerts.",
            "expected_tool": "get_sales_alerts",
            "expected_args": {},
            "ground_truth_fn": lambda: _gt_alerts("both"),
        },
        {
            "id": 48,
            "question": "Draft a supplier order for 60 Shirts split by size and color.",
            "expected_tool": "draft_supplier_order",
            "expected_args": {"category": "Shirt", "total_qty": 60},
            "ground_truth_fn": lambda: _gt_draft({"category": "Shirt", "total_qty": 60}),
        },
        {
            "id": 49,
            "question": "Draft a supplier purchase order for 25 Silk Sarees.",
            "expected_tool": "draft_supplier_order",
            "expected_args": {"category": "Silk Saree", "total_qty": 25},
            "ground_truth_fn": lambda: _gt_draft({"category": "Silk Saree", "total_qty": 25}),
        },
        {
            "id": 50,
            "question": "Draft a supplier reorder for 15 units of SSA05-PNK.",
            "expected_tool": "draft_supplier_order",
            "expected_args": {"product_code": "SSA05-PNK", "total_qty": 15},
            "ground_truth_fn": lambda: _gt_draft({"product_code": "SSA05-PNK", "total_qty": 15}),
        },
    ]
    return cases


TEST_CASES = build_test_cases()


def _get_max_order_id(db_path: Path = DB_PATH) -> int:
    conn = sqlite3.connect(db_path)
    try:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='pending_orders'"
        ).fetchone()
        if exists is None:
            return 0
        row = conn.execute(
            "SELECT COALESCE(MAX(order_id), 0) FROM pending_orders"
        ).fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def _cleanup_eval_orders(baseline_max_id: int, db_path: Path = DB_PATH) -> int:
    conn = sqlite3.connect(db_path)
    try:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='pending_orders'"
        ).fetchone()
        if exists is None:
            return 0
        cursor = conn.execute(
            "DELETE FROM pending_orders WHERE order_id > ?",
            (baseline_max_id,),
        )
        deleted = int(cursor.rowcount)
        conn.execute(
            "UPDATE sqlite_sequence SET seq = ? WHERE name = 'pending_orders'",
            (baseline_max_id,),
        )
        conn.commit()
        return deleted
    finally:
        conn.close()


def run_evaluations() -> dict:
    baseline_max_id = _get_max_order_id(DB_PATH)
    results = []

    try:
        for case in TEST_CASES:
            expected_targets = case["ground_truth_fn"]()
            start_t = time.perf_counter()
            reply, _, trace = agent.ask_agent(
                case["question"], history=None, return_trace=True
            )
            elapsed = round(time.perf_counter() - start_t, 2)

            called_tools = [entry["name"] for entry in trace]
            tool_correct = case["expected_tool"] in called_tools

            reply_nums = _extract_reply_numbers(reply)
            number_correct = all(
                _number_in_reply(target, reply_nums, tol=tol)
                for target, tol in expected_targets
            )

            expected_values = [target for target, _ in expected_targets]
            results.append(
                {
                    "id": case["id"],
                    "expected_tool": case["expected_tool"],
                    "question": case["question"],
                    "called_tools": called_tools,
                    "tool_correct": tool_correct,
                    "expected_numbers": expected_values,
                    "number_correct": number_correct,
                    "latency_sec": elapsed,
                    "reply": reply,
                }
            )
            print(
                f"[{case['id']:02d}/50] tool={tool_correct} num={number_correct} "
                f"({elapsed:.2f}s) | expected={case['expected_tool']} called={called_tools}",
                flush=True,
            )
    finally:
        deleted_orders = _cleanup_eval_orders(baseline_max_id, DB_PATH)

    total = len(results)
    tool_hits = sum(1 for r in results if r["tool_correct"])
    num_hits = sum(1 for r in results if r["number_correct"])
    avg_latency = round(sum(r["latency_sec"] for r in results) / total, 2) if total else 0.0

    by_tool = {}
    for r in results:
        tool = r["expected_tool"]
        if tool not in by_tool:
            by_tool[tool] = {"count": 0, "tool_hits": 0, "num_hits": 0, "latency_sum": 0.0}
        by_tool[tool]["count"] += 1
        by_tool[tool]["tool_hits"] += int(r["tool_correct"])
        by_tool[tool]["num_hits"] += int(r["number_correct"])
        by_tool[tool]["latency_sum"] += r["latency_sec"]

    breakdown = {}
    for tool, stats in by_tool.items():
        cnt = stats["count"]
        breakdown[tool] = {
            "count": cnt,
            "tool_accuracy_pct": round(stats["tool_hits"] / cnt * 100.0, 1),
            "number_correctness_pct": round(stats["num_hits"] / cnt * 100.0, 1),
            "avg_latency_sec": round(stats["latency_sum"] / cnt, 2),
        }

    summary = {
        "total_cases": total,
        "tool_selection_accuracy_pct": round(tool_hits / total * 100.0, 1) if total else 0.0,
        "number_correctness_pct": round(num_hits / total * 100.0, 1) if total else 0.0,
        "avg_latency_sec": avg_latency,
        "cleaned_test_orders": deleted_orders,
        "breakdown_by_tool": breakdown,
        "results": results,
    }

    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    summary = run_evaluations()

    print("\n=== 50-QUESTION AI EVALUATION SUMMARY ===")
    print(f"Total Questions:          {summary['total_cases']}")
    print(f"Tool-Selection Accuracy:  {summary['tool_selection_accuracy_pct']:.1f}%")
    print(f"Number Correctness:       {summary['number_correctness_pct']:.1f}%")
    print(f"Average Latency:          {summary['avg_latency_sec']:.2f} sec/question")
    print(f"Cleaned Eval Orders:      {summary['cleaned_test_orders']}")

    print("\n=== BREAKDOWN BY TOOL ===")
    print(
        f"{'Tool':<24} | {'Cases':>5} | {'Tool Acc %':>10} | "
        f"{'Num Acc %':>9} | {'Avg Latency':>11}"
    )
    print("-" * 71)
    for tool, stats in summary["breakdown_by_tool"].items():
        print(
            f"{tool:<24} | {stats['count']:>5} | "
            f"{stats['tool_accuracy_pct']:>9.1f}% | "
            f"{stats['number_correctness_pct']:>8.1f}% | "
            f"{stats['avg_latency_sec']:>9.2f}s"
        )

    failures = [
        r for r in summary["results"] if not (r["tool_correct"] and r["number_correct"])
    ]
    print(f"\n=== FAILED CASES ({len(failures)}) ===")
    if not failures:
        print("None! All 50 cases passed tool selection and number correctness.")
    else:
        for f in failures:
            snippet = f["reply"].replace("\n", " ")[:180]
            print(
                f"- Case #{f['id']:02d} [{f['expected_tool']}]: "
                f"tool_ok={f['tool_correct']} (called={f['called_tools']}), "
                f"num_ok={f['number_correct']} (expected={f['expected_numbers']})\n"
                f"  Q: {f['question']}\n"
                f"  Reply: {snippet}"
            )


if __name__ == "__main__":
    main()
