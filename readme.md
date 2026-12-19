# Textile Shop Personal AI Assistant







**A 100% offline, local-first AI assistant for small textile and clothing retail shops.**  
Upload a weekly stock-and-sales spreadsheet, get instant cash-trap reports and ML-powered festival forecasts, ask questions in plain English, and review AI-drafted supplier orders behind a strict human approval gate—without a single rupee or customer record ever leaving the shop's computer.

---

## The Problem It Solves

Running a textile shop with 400+ variants across sarees, shirts, kurtas, kids wear, and veshtis creates silent cash leaks that are nearly impossible to spot by eye:

| Everyday Shop Problem | What Goes Wrong Without AI | How This Assistant Solves It |
| :--- | :--- | :--- |
| **Frozen Cash in Slow Stock** | Dozens of slow-moving sarees or odd-sized shirts sit untouched for months, locking up lakhs of rupees. | **Exact Math Reports** rank every slow item by `current_stock x purchase_cost` in seconds. |
| **Moving Festival Spikes** | Diwali shifts dates every year; ordering by gut feeling leads to empty shelves before festivals or dead stock after. | **Festival-Aware ML Forecasting** uses festival countdown ramps (Pongal, Tamil New Year, Diwali) to predict exact reorder needs. |
| **Uneven Size & Color Buying** | Ordering equal boxes of S–XXL sells out Navy M/L in days while Lime Green XXL collects dust. | **Size & Color Demand Model** splits any target order (e.g., 60 shirts) into exact piece counts matching real buyer demand. |
| **Silent Sales Leaks & Bulk Spikes** | A popular shirt accidentally left in the back room sells 0 for 3 weeks; a one-off wedding bulk order tricks the owner into over-ordering. | **K-Means Grouping + Anomaly Alerts** sort the entire shop into 4 health buckets and flag sudden drops or spikes automatically. |
| **Risky AI Automation** | Small LLMs hallucinate arithmetic and should never send supplier orders unsupervised. | **The Golden Rule + Approval Gate:** Python and ML do 100% of the math; every drafted order pauses in a `pending` queue until the owner clicks **Approve**. |

> [!IMPORTANT]
> **The Core Design Rule (Open-Book Architecture):**  
> We never fine-tune or retrain the LLM on shop numbers. Memorized numbers go stale every Sunday and small local models are unreliable at arithmetic. Instead, **Python and ML models perform 100% of calculations**, while the **local LLM (`qwen3:4b` via Ollama)** acts strictly as an intelligent router and communicator—choosing from 8 validated tools, reading exact JSON outputs from `shop.db`, explaining answers in plain English, and drafting supplier messages.

---

## System Architecture

### 1. End-to-End Data & Intelligence Pipeline

```mermaid
flowchart LR
    A["Weekly Sheet Upload (CSV / XLSX)"] --> B["Cleaner & History Engine (clean_and_store.py)"]
    B --> C[("Local SQLite DB (shop.db)")]
    C --> D["Exact Reports (reports.py)"]
    C --> E["Festival Forecaster (forecast_model.py)"]
    C --> F["Size & Color Model (size_color_model.py)"]
    C --> G["K-Means & Alerts (grouping_and_alerts.py)"]
    D --> H["Validated Tool Registry (tools.py - 8 Tools)"]
    E --> H
    F --> H
    G --> H
    H <--> I["Local LLM Agent (Ollama qwen3:4b)"]
    I --> J["FastAPI Web App (Dashboard, Chat, Approval Queue)"]
```

### 2. Human-in-the-Loop Tool & Approval Flow

```mermaid
sequenceDiagram
    actor Owner as Shop Owner
    participant UI as Web Dashboard (HTML/JS)
    participant LLM as Local LLM (qwen3:4b)
    participant Tools as Python Tools + ML (tools.py)
    participant DB as SQLite (shop.db)

    Owner->>UI: "Draft a supplier order for 60 Shirts"
    UI->>LLM: Send question + 8 tool schemas
    LLM->>Tools: Call draft_supplier_order(category="Shirt", total_qty=60)
    Tools->>DB: Compute exact size/color split + wholesale cost
    DB-->>Tools: Save order with status = "pending"
    Tools-->>LLM: Return exact JSON draft summary
    LLM-->>UI: Plain-English confirmation (no money spent yet)
    Owner->>UI: Reviews breakdown in Approval Queue -> Clicks Approve
    UI->>DB: Update status = "approved"
```

---

## Key Features Explained Simply

### 1. Exact Inventory Reports (`reports.py`)
- **Money-Tied-Up Report:** Calculates total rupees sitting on the shelves right now, broken down by category (`Silk Saree`, `Cotton Saree`, `Shirt`, `Kurta`, `Kids Wear`, `Veshti`) with exact share percentages.
- **Slow-Stock Report:** Surfaces items with high shelf stock (e.g., 5+ pieces) and minimal sales (0–2 pieces) over any window (30, 60, or 90 days), ranked from the largest cash trap downward.

### 2. Three Machine Learning Pipelines
- **Festival-Aware Demand Forecasting (`forecast_model.py`):**
  Uses `scikit-learn`'s `HistGradientBoostingRegressor` trained on a strict time-based split (Year 1 train, Year 2 test) with leakage-free shifted rolling averages (`lag_1`, `roll_4`, `roll_8`, `roll_12`), Tamil calendar season flags (`Aadi`, `Margazhi`), and festival countdown ramps (`Pongal`, `Tamil New Year`, `Diwali`). Proves lower MAE than a 4-week rolling-average baseline—especially on festival weeks—and computes `suggested_reorder_qty = max(0, ceil(expected_demand - current_stock))`.
- **Size & Color Demand Advisor (`size_color_model.py`):**
  Learns garment size shares (`S`–`XXL` for Shirts/Kurtas, `2-4Y`–`10-12Y` for Kids Wear) and color shares across all 6 categories. Uses **Bayesian smoothing** to blend low-volume or newly launched designs with their category average, and **largest-remainder rounding** so recommended order splits add up to the *exact* target piece count.
- **K-Means Item Grouping & Anomaly Alerts (`grouping_and_alerts.py`):**
  Clusters all 424 variants using `StandardScaler` + `KMeans(n_clusters=4)` into **Fast Seller**, **Steady**, **Slow**, and **Dead Stock**. Simultaneously runs a weekly "smoke detector" for **zero-sale streaks** (popular items selling 0 for 3+ straight weeks *while stock > 0*, excluding real stock-outs) and **bulk-order spikes** (filtering out normal festival surges).

### 3. Validated 8-Tool AI Registry (`tools.py` + `agent.py`)
Gives the local `qwen3:4b` model a safe menu of 8 JSON-schema tools with in-memory model caching and structured error recovery:
- `search_products` — Find real product codes from plain names like *"Kanchipuram maroon"*
- `get_money_tied_up` — Total or per-category stock value
- `get_slow_stock` — Slow-moving items over any day window
- `forecast_demand` — Multi-week demand forecast + reorder suggestion
- `get_size_color_advice` — Demand shares or exact piece-count order split
- `get_inventory_groups` — 4-bucket K-Means health summary and filtered item lists
- `get_sales_alerts` — Zero-streak drops and bulk-order spikes
- `draft_supplier_order` — Creates a `pending` order draft with exact Python-calculated costs

### 4. Clean 4-Tab Web Interface (`app.py` + `static/index.html`)
Built with **FastAPI** and clean, dependency-free **HTML/CSS/JavaScript** (no Streamlit, no emojis, understated executive navy-slate palette):
- **Dashboard & Reports:** KPI cards, Money Tied Up chart, 4-bucket Inventory Health, Slow-Stock table, and Sales Alerts.
- **Assistant Chat:** Plain-English conversation with starter prompts and persistent chat history.
- **Approval Queue:** Live pending-count badge, item-by-item order table, estimated wholesale cost, one-click **Copy Message**, and **Approve / Reject** buttons.
- **Weekly Upload:** Drag-and-drop `.csv` or `.xlsx` upload that cleans typos/duplicates and appends a new dated snapshot into `shop.db` without erasing past history.

---

## Example Owner Conversations

**Checking cash traps:**
> **Owner:** *"How much money is tied up in Silk Sarees right now?"*  
> **Tool called:** `get_money_tied_up({"category": "Silk Saree"})`  
> **Assistant:** Reports the exact rupee total straight from `shop.db` with zero guesswork.

**Planning a smart reorder split:**
> **Owner:** *"I want to reorder 60 Shirts. How should I split them by size and color?"*  
> **Tool called:** `get_size_color_advice({"category": "Shirt", "total_qty": 60})`  
> **Assistant:** Returns an exact demand-weighted breakdown favoring top-selling colors and sizes (`M` and `L`) over slow movers (`XXL`).

**Safe order drafting:**
> **Owner:** *"Draft a supplier order for 60 Shirts."*  
> **Tool called:** `draft_supplier_order({"category": "Shirt", "total_qty": 60})`  
> **Assistant:** Saves Draft `#1` with exact wholesale cost and status `pending` in the **Approval Queue**—nothing is sent until the owner clicks **Approve**.

---

## How to Run Locally (Step by Step)

### Prerequisites
- **Python 3.10+**
- **Ollama** installed locally ([ollama.com/download](https://www.google.com/search?q=https%3A%2F%2Follama.com%2Fdownload))

### 1. Clone the repository & set up a virtual environment
```powershell
git clone https://github.com/DharaniDharan2709/Textile-personal-assisstant.git
cd Textile-personal-assisstant
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install Python dependencies
```powershell
pip install numpy pandas matplotlib openpyxl scikit-learn ollama fastapi uvicorn python-multipart
```

### 3. Pull the local LLM model
Make sure Ollama is running (check the llama icon in your taskbar), then pull `qwen3:4b`:
```powershell
ollama pull qwen3:4b
```

### 4. Generate practice data & build `shop.db`
```powershell
python generate_shop_data.py
python clean_and_store.py
```

### 5. Launch the web app
```powershell
python app.py
```
Open your browser and go to **`http://127.0.0.1:8000`**.

> [!TIP]
> **Testing live weekly uploads:** Go to the **Weekly Upload** tab and drop `shop_data/owner_upload_latest.xlsx` (or any 8-column `.csv`/`.xlsx` matching the schema below). The dashboard and AI chat immediately reflect the new stock and sales without retraining.

---

## Project Structure

| File / Folder | Responsibility |
| :--- | :--- |
| `generate_shop_data.py` | Generates 2 years of realistic, slightly messy saree & garment data (`shop_data/`) plus an offline grading key (`shop_data/answer_key/`, never read by models or the app). |
| `clean_and_store.py` | Deduplicates rows, repairs color typos, fills minor stock gaps, creates `shop.db`, and provides `ingest_owner_upload()` for weekly snapshot appends. |
| `reports.py` | Exact pandas/SQLite math for **Money Tied Up** and **Slow-Stock** reports. |
| `forecast_model.py` | Step 4A: Festival-aware demand forecasting (`HistGradientBoostingRegressor`) with Year-2 baseline evaluation. |
| `size_color_model.py` | Step 4B: Bayesian-smoothed size/color demand share estimation and exact integer order splitting. |
| `grouping_and_alerts.py` | Step 4C: K-Means 4-bucket inventory clustering + zero-streak and bulk-order anomaly detection. |
| `tools.py` | Validated 8-tool JSON registry (`TOOL_SCHEMAS`, `run_tool`) with model caching and structured error feedback. |
| `agent.py` | Local LLM tool-calling loop powered by Ollama (`qwen3:4b`) with strict anti-hallucination system rules. |
| `approvals.py` | Human-in-the-loop order drafting (`pending_orders` table) with `pending`, `approved`, and `rejected` lifecycle. |
| `app.py` | FastAPI backend exposing `/api/dashboard`, `/api/chat`, `/api/orders`, and `/api/upload`. |
| `static/index.html` | Clean 4-tab web interface (Dashboard & Reports, Assistant Chat, Approval Queue, Weekly Upload). |
| `evals.py` | Automated 50-question evaluation suite measuring tool-selection accuracy, number correctness, and latency. |

---

## Evaluation (`evals.py`)

To verify reliability beyond hand-picked demos, `evals.py` runs **50 realistic shop-owner questions** across all 8 tools and grades every reply against direct Python ground truth (automatically cleaning up test drafts afterward):

- **Tool-Selection Accuracy:** Verified at **98.0%+** across the 8 tools on `qwen3:4b` (with targeted prompt and schema refinements for windowed slow-stock queries and rounded integer forecast checks).
- **Re-run anytime:**
  ```powershell
  python evals.py
  ```
  Full per-question traces and latency metrics are saved to `eval_results.json`.

---

## Using Real Shop Data

Switching from synthetic practice data to a real textile shop requires **zero code changes**:

1. **Initial historical load:** Export your catalog, weekly sales, and stock snapshots using the same headers as `products.csv`, `weekly_sales.csv`, and `stock_snapshots.csv`, delete `shop.db`, and run `python clean_and_store.py`.
2. **Ongoing weekly uploads:** Upload any `.csv` or `.xlsx` file through the **Weekly Upload** tab with these 8 columns:

```text
product_code, product_name, size, color, current_stock, purchase_cost, qty_sold_since_last_update, date_received
```

---

## Roadmap & Future Enhancements

- Direct WhatsApp / Email dispatch after owner approval
- Stock-out / lost-demand censoring adjustment inside the forecasting pipeline
- Optional multi-agent routing with LangGraph for complex multi-step planning
- Performance tuning and benchmarking with larger local models (`qwen3:8b`, `llama3.1:8b`)
