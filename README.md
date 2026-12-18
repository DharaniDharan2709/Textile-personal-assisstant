# Textile Shop AI Assistant

Local-first multi-tool AI assistant for small textile and clothing retail shops, combining deterministic SQLite reporting, three scikit-learn analytics pipelines, a local Ollama LLM (`qwen3:4b`), and human-in-the-loop supplier order approvals.

---

## Core Design Principle

The system enforces a strict separation of responsibilities between deterministic analytics and language generation:

- **Python, SQLite, and ML models** handle 100% of data cleaning, capital calculations, demand forecasting, Bayesian share smoothing, largest-remainder integer rounding, K-Means clustering, and anomaly detection.
- **The local LLM (`qwen3:4b` via Ollama)** never guesses or computes numbers from memory. It only selects from 8 validated tools, translates exact JSON tool outputs into plain-English answers for the shop owner, and drafts supplier purchase order messages.
- **Human-in-the-loop safety:** Every supplier order draft is saved to `shop.db` with `status = "pending"`. Nothing is ever auto-approved or auto-sent.

---

## Key Features

- **Exact Inventory Reports (`reports.py`):**
  - Capital tied up at purchase cost overall and across 6 categories (`Silk Saree`, `Cotton Saree`, `Shirt`, `Kurta`, `Kids Wear`, `Veshti`).
  - Slow-stock detection filtering items with sufficient shelf stock (`>= 5` pieces) and low recent movement (`<= 2` units sold over 60 days), ranked by tied-up capital.
- **Three ML & Statistical Pipelines:**
  - **Festival-Aware Demand Forecasting (`forecast_model.py`):** `HistGradientBoostingRegressor` trained with leakage-free `.shift(1)` lag/rolling sales (`lag_1`, `roll_4`, `roll_8`, `roll_12`), countdown ramps for Pongal, Tamil New Year, and Diwali, mid-week calendar features (`month`, `is_aadi`, `is_margazhi`), and iterative multi-week rollout with reorder quantity calculation.
  - **Size & Color Demand Modeling (`size_color_model.py`):** Natural-order size shares (`S..XXL`, `2-4Y..10-12Y`), category color shares, Bayesian smoothing (`prior_weight=30.0`) for individual designs, and largest-remainder integer allocation so order splits sum exactly to the requested quantity.
  - **K-Means Grouping & Anomaly Alerts (`grouping_and_alerts.py`):** `StandardScaler` + `KMeans` (4 clusters: `Fast Seller`, `Steady`, `Slow`, `Dead Stock`), plus zero-sale streak alerts (excluding real stock-outs where `current_stock == 0`) and leave-one-out category-adjusted bulk-order spike detection.
- **Validated 8-Tool JSON Registry (`tools.py`):**
  - Strict parameter validation with structured `{"error": ...}` recovery hints, in-memory model caching, and JSON-safe serialization for local LLM tool calling.
- **Supplier Order Drafting & Approval Gate (`approvals.py`):**
  - Drafts either single-SKU orders or category-wide size/color splits into `pending_orders`, generates a ready-to-send supplier message, and tracks `pending` -> `approved` / `rejected` decisions.
- **FastAPI Backend & Executive Dark-Slate Web UI (`app.py`, `static/index.html`):**
  - Four views: **Dashboard & Reports**, **Assistant Chat** (with starter prompts and multi-turn history), **Approval Queue** (live pending badge, message copy, approve/reject controls), and **Weekly Upload** (`.csv` / `.xlsx` ingestion without overwriting history).

---

## Architecture Flow

```mermaid
flowchart LR
    U[Weekly CSV or XLSX Upload] --> C[clean_and_store.py]
    C --> DB[(shop.db SQLite)]
    DB --> R[reports.py]
    DB --> M1[forecast_model.py]
    DB --> M2[size_color_model.py]
    DB --> M3[grouping_and_alerts.py]
    DB --> AP[approvals.py]
    R --> T[tools.py - 8 Validated JSON Tools]
    M1 --> T
    M2 --> T
    M3 --> T
    AP --> T
    T <--> AG[agent.py - Ollama qwen3:4b]
    AG <--> API[app.py - FastAPI]
    DB <--> API
    API <--> UI[static/index.html - Web Dashboard]
```

---

## Project Structure

| File / Folder | Responsibility |
| :--- | :--- |
| `generate_shop_data.py` | Generates 104 weeks of synthetic multi-category shop data with realistic messiness and planted anomalies into `shop_data/`. |
| `clean_and_store.py` | Deduplicates rows, repairs color typos, fills small stock gaps, builds `shop.db`, and provides `ingest_owner_upload` for weekly updates. |
| `reports.py` | Computes exact money tied up by category and slow-moving stock reports from `shop.db`. |
| `forecast_model.py` | Engineers leakage-free festival/lag features, evaluates Year 1 -> Year 2 MAE, and provides iterative multi-week `forecast_demand`. |
| `size_color_model.py` | Computes size/color demand shares, Bayesian-smoothed design matrices, and exact largest-remainder order splits. |
| `grouping_and_alerts.py` | Segments SKUs into 4 K-Means inventory health groups and detects zero-sale streaks and bulk-order spikes. |
| `approvals.py` | Manages the `pending_orders` table (`create_order_draft`, `list_orders`, `decide_order`) with mandatory `pending` initial status. |
| `tools.py` | Defines `TOOL_SCHEMAS`, caches the trained forecast model, and dispatches validated tool calls via `run_tool`. |
| `agent.py` | Runs the Ollama tool-calling loop (`qwen3:4b`) with strict grounding rules and an interactive terminal mode. |
| `app.py` | FastAPI server exposing `/`, `/api/dashboard`, `/api/chat`, `/api/orders`, `/api/orders/{order_id}/decide`, and `/api/upload`. |
| `static/index.html` | Self-contained dark-slate web UI with SVG charts, chat interface, approval queue, and file upload. |
| `evals.py` | Runs the 50-question evaluation suite across all 8 tools, cleans up eval orders, and writes `eval_results.json`. |
| `eval_results.json` | Saved per-question and aggregate evaluation metrics from `evals.py`. |
| `shop.db` | Local SQLite database storing `products`, `weekly_sales`, `stock_snapshots`, `upload_history`, and `pending_orders`. |
| `shop_data/answer_key/` | Synthetic grading reference only. Strictly isolated and never read by any model, tool, agent, or web endpoint. |

---

## Tech Stack

- **Backend & API:** Python 3.11+, FastAPI, Uvicorn, Pydantic, `python-multipart`
- **Data & ML:** SQLite, pandas, NumPy, scikit-learn (`HistGradientBoostingRegressor`, `KMeans`, `StandardScaler`), openpyxl
- **Local LLM Runtime:** Ollama Python SDK + `qwen3:4b`
- **Frontend:** Vanilla HTML, CSS, JavaScript, inline SVG charts and icons

---

## Setup & Running Locally

### 1. Create and activate a virtual environment

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies

```bash
pip install numpy pandas scikit-learn openpyxl matplotlib ollama fastapi uvicorn python-multipart
```

### 3. Install Ollama and pull the local model

Install Ollama from the official distribution, ensure the Ollama service is running, and pull `qwen3:4b`:

```bash
ollama pull qwen3:4b
```

### 4. Generate and ingest sample shop data

Skip this step if `shop.db` is already present in the repository root.

```bash
python generate_shop_data.py
python clean_and_store.py
```

### 5. Launch the web application

```bash
python app.py
```

Open `http://127.0.0.1:8000` in your browser.

---

## 50-Question AI Evaluation Results

Metrics measured by `evals.py` using `qwen3:4b` across 50 fresh-history shop-owner questions spanning all 8 tools (results stored in `eval_results.json`):

| Metric | Result |
| :--- | :--- |
| Total Questions | 50 |
| Tool-Selection Accuracy | 98.0% |
| Number Correctness | 84.0% |
| Average Latency | 43.85 sec/question |

### Breakdown by Tool

| Tool | Cases | Tool Accuracy | Number Correctness | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| `get_money_tied_up` | 8 | 100.0% | 100.0% | 25.37s |
| `get_slow_stock` | 7 | 85.7% | 14.3% | 74.31s |
| `search_products` | 7 | 100.0% | 100.0% | 34.63s |
| `forecast_demand` | 8 | 100.0% | 75.0% | 44.64s |
| `get_size_color_advice` | 8 | 100.0% | 100.0% | 39.29s |
| `get_inventory_groups` | 5 | 100.0% | 100.0% | 62.40s |
| `get_sales_alerts` | 4 | 100.0% | 100.0% | 37.74s |
| `draft_supplier_order` | 3 | 100.0% | 100.0% | 30.91s |

To re-run the evaluation suite (which automatically cleans up any temporary draft orders created during the run):

```bash
python evals.py
```

---

## Using Real Shop Data

To replace the synthetic dataset with real shop exports without changing any model, tool, or UI code:

1. Remove or re-initialize `shop.db`, then upload or ingest weekly exports (`.csv` or `.xlsx`) containing these 8 columns:

| Column | Description |
| :--- | :--- |
| `product_code` | Unique SKU identifier (e.g., `SSA04-MAR`) |
| `product_name` | Human-readable item or design name |
| `size` | Garment size (`S`..`XXL`, `2-4Y`..`10-12Y`, or blank for sarees/veshtis) |
| `color` | Color name (automatically standardized on ingestion) |
| `current_stock` | Current shelf piece count (non-negative integer) |
| `purchase_cost` | Wholesale unit cost in Rs |
| `qty_sold_since_last_update` | Units sold since the previous weekly snapshot |
| `date_received` | Optional stock arrival date (`YYYY-MM-DD`) |

2. Use the **Weekly Upload** tab in the web UI (or `clean_and_store.ingest_owner_upload`) every week. New snapshots are appended to `shop.db` while preserving full historical sales and stock records.

---

## Future Improvements

- **Faster local inference:** Tune Ollama quantization/context or evaluate faster small tool-calling models to reduce average response latency below 10 seconds.
- **Regional-language support:** Add Tamil and bilingual query/response support alongside English in the chat prompt and UI.
- **Post-approval dispatch:** Optional WhatsApp Business API or SMTP integration triggered strictly after an owner clicks **Approve** in the Approval Queue.
- **Stock-out & lost-sales adjustment:** Impute censored demand during zero-stock weeks (`current_stock == 0`) so forecasts do not underpredict fast-moving SKUs that ran out mid-week.
#   T e x t i l e - p e r s o n a l - a s s i s s t a n t  
 #   T e x t i l e - p e r s o n a l - a s s i s s t a n t  
 