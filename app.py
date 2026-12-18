import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import agent
import approvals
import clean_and_store
import grouping_and_alerts
import reports

DB_PATH = Path("shop.db")
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Textile Shop AI Assistant")


class ChatRequest(BaseModel):
    message: str
    history: list = Field(default_factory=list)


class DecideRequest(BaseModel):
    decision: str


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
    return [_to_json_safe(row) for row in df.to_dict(orient="records")]


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/dashboard")
def get_dashboard() -> dict:
    total_stock_value, category_df = reports.get_money_tied_up(db_path=DB_PATH)
    slow_df = reports.get_slow_stock(
        days=60, max_units_sold=2, min_stock=5, db_path=DB_PATH
    )
    grouped = grouping_and_alerts.group_items(db_path=DB_PATH)
    alerts = grouping_and_alerts.get_all_alerts(db_path=DB_PATH)
    pending_orders = approvals.list_orders(status="pending", db_path=DB_PATH)

    slow_total_value = int(slow_df["money_tied_up"].sum()) if not slow_df.empty else 0

    return {
        "total_stock_value": int(total_stock_value),
        "category_breakdown": _to_json_records(category_df),
        "slow_stock": {
            "total_count": int(len(slow_df)),
            "total_value": slow_total_value,
            "items": _to_json_records(slow_df.head(20)),
        },
        "inventory_groups": {
            "summary": _to_json_records(grouped["summary"]),
            "total_items": int(len(grouped["items"])),
        },
        "alerts": {
            "zero_streaks": _to_json_safe(alerts["zero_streaks"]),
            "bulk_orders": _to_json_safe(alerts["bulk_orders"]),
        },
        "pending_order_count": len(pending_orders),
    }


@app.post("/api/chat")
def post_chat(payload: ChatRequest) -> dict:
    user_message = payload.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        reply, updated_history = agent.ask_agent(
            user_message, history=payload.history
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Assistant request failed: {exc}",
        ) from exc

    pending_orders = approvals.list_orders(status="pending", db_path=DB_PATH)
    return {
        "reply": reply,
        "history": _to_json_safe(updated_history),
        "pending_order_count": len(pending_orders),
    }


@app.get("/api/orders")
def get_orders() -> dict:
    orders = approvals.list_orders(db_path=DB_PATH)
    pending_count = sum(1 for order in orders if order["status"] == "pending")
    return {
        "orders": _to_json_safe(orders),
        "pending_count": pending_count,
    }


@app.post("/api/orders/{order_id}/decide")
def post_decide_order(order_id: int, payload: DecideRequest) -> dict:
    result = approvals.decide_order(order_id, payload.decision, db_path=DB_PATH)
    if "error" in result:
        status_code = 404 if "not found" in result["error"].lower() else 400
        raise HTTPException(status_code=status_code, detail=result["error"])

    pending_orders = approvals.list_orders(status="pending", db_path=DB_PATH)
    return {
        "order": _to_json_safe(result),
        "pending_order_count": len(pending_orders),
    }


@app.post("/api/upload")
async def post_upload(file: UploadFile = File(...)) -> dict:
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise HTTPException(
            status_code=400,
            detail="Only .csv and .xlsx files are supported.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(content)
            tmp_path = Path(tmp_file.name)
        rows_processed = clean_and_store.ingest_owner_upload(
            tmp_path, db_path=DB_PATH
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to ingest uploaded file: {exc}",
        ) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return {
        "status": "ok",
        "rows_processed": int(rows_processed),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
