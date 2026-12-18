import json
import sqlite3
from datetime import datetime
from pathlib import Path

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

VALID_STATUSES = {"pending", "approved", "rejected"}


def ensure_orders_table(db_path: Path = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS pending_orders ("
            "order_id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT NOT NULL, "
            "title TEXT NOT NULL, "
            "items_json TEXT NOT NULL, "
            "total_qty INTEGER NOT NULL, "
            "estimated_cost INTEGER NOT NULL, "
            "message_text TEXT NOT NULL, "
            "status TEXT NOT NULL DEFAULT 'pending', "
            "decided_at TEXT)"
        )
        conn.commit()
    finally:
        conn.close()


def _resolve_category(category: str) -> str | None:
    if not isinstance(category, str) or not category.strip():
        return None
    target = category.strip().lower()
    for valid in VALID_CATEGORIES:
        if valid.lower() == target:
            return valid
    return None


def _row_to_order_dict(row: tuple) -> dict:
    return {
        "order_id": int(row[0]),
        "created_at": str(row[1]),
        "title": str(row[2]),
        "items": json.loads(row[3]),
        "total_qty": int(row[4]),
        "estimated_cost": int(row[5]),
        "message_text": str(row[6]),
        "status": str(row[7]),
        "decided_at": str(row[8]) if row[8] is not None else None,
    }


def _build_message_text(
    supplier_name: str,
    title: str,
    items: list[dict],
    total_qty: int,
    estimated_cost: int,
    notes: str,
) -> str:
    lines = [
        f"Hello {supplier_name},",
        "",
        f"Please find our purchase order request ({title}):",
        "",
    ]
    for item in items:
        size_part = f", Size {item['size']}" if item.get("size") else ""
        if "product_code" in item:
            lines.append(
                f"- {item['product_name']} ({item['product_code']}) - "
                f"{item['color']}{size_part}: {item['qty']} pcs"
            )
        else:
            lines.append(
                f"- {item['category']} - {item['color']}{size_part}: {item['qty']} pcs"
            )
    lines.extend(
        [
            "",
            f"Total Pieces: {total_qty}",
            f"Estimated Order Cost: Rs {estimated_cost:,}",
        ]
    )
    if notes:
        lines.append(f"Notes: {notes}")
    lines.extend(
        [
            "",
            "Please confirm stock availability and delivery schedule.",
            "Thank you!",
        ]
    )
    return "\n".join(lines)


def create_order_draft(
    category: str | None = None,
    total_qty: int | None = None,
    product_code: str | None = None,
    supplier_name: str = "Supplier",
    notes: str = "",
    db_path: Path = DB_PATH,
) -> dict:
    if not isinstance(total_qty, int) or isinstance(total_qty, bool) or total_qty < 1:
        return {"error": "total_qty must be a positive integer (>= 1)."}

    clean_supplier = (
        supplier_name.strip()
        if isinstance(supplier_name, str) and supplier_name.strip()
        else "Supplier"
    )
    clean_notes = notes.strip() if isinstance(notes, str) else ""
    clean_code = (
        product_code.strip()
        if isinstance(product_code, str) and product_code.strip()
        else None
    )

    ensure_orders_table(db_path)

    if clean_code is not None:
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT product_code, product_name, category, color, "
                "COALESCE(size, '') AS size, purchase_cost "
                "FROM products WHERE LOWER(product_code) = LOWER(?)",
                (clean_code,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return {"error": f"Unknown product_code '{product_code}'."}

        exact_code, product_name, prod_cat, color, size, purchase_cost = row
        estimated_cost = int(round(total_qty * int(purchase_cost)))
        title = f"Reorder {total_qty} x {product_name} ({exact_code})"
        items = [
            {
                "product_code": str(exact_code),
                "product_name": str(product_name),
                "category": str(prod_cat),
                "color": str(color),
                "size": str(size),
                "unit_cost": int(purchase_cost),
                "qty": int(total_qty),
            }
        ]
    elif category is not None and isinstance(category, str) and category.strip():
        canonical_category = _resolve_category(category)
        if canonical_category is None:
            return {
                "error": (
                    f"Unknown category '{category}'. "
                    f"Valid categories are: {', '.join(VALID_CATEGORIES)}."
                )
            }

        split = size_color_model.plan_order_split(
            canonical_category, int(total_qty), db_path=db_path
        )
        conn = sqlite3.connect(db_path)
        try:
            avg_row = conn.execute(
                "SELECT AVG(purchase_cost) FROM products WHERE category = ?",
                (canonical_category,),
            ).fetchone()
        finally:
            conn.close()

        avg_cost = float(avg_row[0]) if avg_row and avg_row[0] is not None else 0.0
        estimated_cost = int(round(total_qty * avg_cost))
        title = f"Reorder {total_qty} {canonical_category} (Size & Color Split)"
        items = [
            {
                "category": canonical_category,
                "color": str(alloc["color"]),
                "size": str(alloc["size"]),
                "share_pct": float(alloc["share_pct"]),
                "qty": int(alloc["recommended_qty"]),
            }
            for alloc in split["allocations"]
        ]
    else:
        return {
            "error": (
                "Provide either product_code or category "
                f"({', '.join(VALID_CATEGORIES)}) to draft an order."
            )
        }

    message_text = _build_message_text(
        supplier_name=clean_supplier,
        title=title,
        items=items,
        total_qty=int(total_qty),
        estimated_cost=estimated_cost,
        notes=clean_notes,
    )
    created_at = datetime.now().isoformat(timespec="seconds")

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.execute(
            "INSERT INTO pending_orders "
            "(created_at, title, items_json, total_qty, estimated_cost, message_text, status, decided_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'pending', NULL)",
            (
                created_at,
                title,
                json.dumps(items),
                int(total_qty),
                estimated_cost,
                message_text,
            ),
        )
        conn.commit()
        order_id = int(cursor.lastrowid)
    finally:
        conn.close()

    return {
        "order_id": order_id,
        "created_at": created_at,
        "status": "pending",
        "title": title,
        "total_qty": int(total_qty),
        "estimated_cost": estimated_cost,
        "items": items,
        "message_text": message_text,
    }


def list_orders(
    status: str | None = None,
    db_path: Path = DB_PATH,
) -> list[dict]:
    ensure_orders_table(db_path)
    conn = sqlite3.connect(db_path)
    try:
        if status is not None:
            clean_status = status.strip().lower()
            if clean_status not in VALID_STATUSES:
                raise ValueError(
                    f"Invalid status '{status}'. Valid statuses: pending, approved, rejected."
                )
            rows = conn.execute(
                "SELECT order_id, created_at, title, items_json, total_qty, "
                "estimated_cost, message_text, status, decided_at "
                "FROM pending_orders WHERE status = ? ORDER BY order_id DESC",
                (clean_status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT order_id, created_at, title, items_json, total_qty, "
                "estimated_cost, message_text, status, decided_at "
                "FROM pending_orders ORDER BY order_id DESC"
            ).fetchall()
    finally:
        conn.close()
    return [_row_to_order_dict(row) for row in rows]


def decide_order(
    order_id: int,
    decision: str,
    db_path: Path = DB_PATH,
) -> dict:
    if not isinstance(order_id, int) or isinstance(order_id, bool) or order_id < 1:
        return {"error": "order_id must be a positive integer."}
    if not isinstance(decision, str):
        return {"error": "decision must be 'approved' or 'rejected'."}
    clean_decision = decision.strip().lower()
    if clean_decision not in {"approved", "rejected"}:
        return {"error": "decision must be 'approved' or 'rejected'."}

    ensure_orders_table(db_path)
    decided_at = datetime.now().isoformat(timespec="seconds")

    conn = sqlite3.connect(db_path)
    try:
        existing = conn.execute(
            "SELECT order_id FROM pending_orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if existing is None:
            return {"error": f"Order {order_id} not found."}

        conn.execute(
            "UPDATE pending_orders SET status = ?, decided_at = ? WHERE order_id = ?",
            (clean_decision, decided_at, order_id),
        )
        conn.commit()

        row = conn.execute(
            "SELECT order_id, created_at, title, items_json, total_qty, "
            "estimated_cost, message_text, status, decided_at "
            "FROM pending_orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
    finally:
        conn.close()

    return _row_to_order_dict(row)


def main() -> None:
    draft_1 = create_order_draft(
        product_code="SSA05-PNK",
        total_qty=15,
        supplier_name="Kanchi Silk House",
        notes="Urgent Pongal stock",
        db_path=DB_PATH,
    )
    draft_2 = create_order_draft(
        category="Shirt",
        total_qty=60,
        supplier_name="Tiruppur Menswear Distributors",
        db_path=DB_PATH,
    )

    print("=== CREATED DRAFTS ===")
    print(
        f"Draft 1: order_id={draft_1['order_id']} | status={draft_1['status']} | "
        f"title={draft_1['title']} | qty={draft_1['total_qty']} | "
        f"est_cost=Rs {draft_1['estimated_cost']:,}"
    )
    print(f"Message Preview (Draft 1):\n{draft_1['message_text']}\n")
    print(
        f"Draft 2: order_id={draft_2['order_id']} | status={draft_2['status']} | "
        f"title={draft_2['title']} | qty={draft_2['total_qty']} | "
        f"est_cost=Rs {draft_2['estimated_cost']:,} | allocations={len(draft_2['items'])}"
    )

    pending = list_orders(status="pending", db_path=DB_PATH)
    print(f"\n=== PENDING ORDERS BEFORE DECISIONS ({len(pending)}) ===")
    for order in pending:
        print(
            f"- #{order['order_id']}: {order['title']} | "
            f"status={order['status']} | est_cost=Rs {order['estimated_cost']:,}"
        )

    res_1 = decide_order(draft_1["order_id"], "approved", db_path=DB_PATH)
    res_2 = decide_order(draft_2["order_id"], "rejected", db_path=DB_PATH)

    print("\n=== FINAL ORDER STATUSES AFTER DECISIONS ===")
    for order in (res_1, res_2):
        print(
            f"- #{order['order_id']}: {order['title']} | "
            f"status={order['status']} | decided_at={order['decided_at']}"
        )


if __name__ == "__main__":
    main()
