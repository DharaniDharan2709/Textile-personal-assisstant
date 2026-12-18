#!/usr/bin/env python3
"""
generate_shop_data.py
=====================
Makes FAKE-BUT-REALISTIC data for a silk & textile shop (sarees + garments),
so you can build and test your ML models before you have real shop data.

It writes these files into the folder  shop_data/  :

  products.csv            Notebook 1  - what the shop sells (a bit messy on purpose)
  weekly_sales.csv        Notebook 2  - units sold, per item per week (2 years)
  stock_snapshots.csv     Notebook 3  - stock left at the end of each week
  owner_upload_latest.csv   (and .xlsx if openpyxl is installed)
                          What the owner would upload on the latest update
  sanity_check.png        Quick charts to check the data looks realistic

  answer_key/             THE SECRET NOTEBOOK. Your models must NEVER read it.
      answer_key.json         every pattern we planted (dead stock, anomalies...)
      products_clean.csv      products table without the messiness
      true_weekly_demand.csv  the true demand behind every sale (incl. lost sales)

How to run:
    pip install numpy pandas matplotlib openpyxl
    python generate_shop_data.py

Same SEED  ->  exactly the same data every time. Change SEED for a new shop.
"""

import json
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

# =====================================================================
# 1. SETTINGS  (change these and re-run)
# =====================================================================
SEED = 42
START_DATE = date(2024, 12, 2)      # must be a Monday
N_WEEKS = 104                       # 2 years of weekly history
OUTPUT_DIR = "shop_data"

DEAD_STOCK_SHARE = 0.10             # 10% of designs almost never sell
RISING_SHARE = 0.12                 # designs whose sales slowly grow
FALLING_SHARE = 0.12                # designs whose sales slowly fade
NEW_DESIGN_SHARE = 0.10             # designs launched during the 2 years
N_ZERO_STREAKS = 8                  # planted "sudden 3 weeks of zero sales"
N_BULK_ORDERS = 5                   # planted "one huge bulk-order week"
RESTOCK_CHANCE = 0.6                # chance the owner reorders when stock is low

# Messiness (fractions of rows)
MESS_MISSING_DATE = 0.03
MESS_COLOR_SPELLING = 0.05
MESS_DUP_PRODUCTS = 0.01
MESS_DUP_SALES = 0.01
MESS_MISSING_STOCK = 0.003

rng = np.random.default_rng(SEED)
assert START_DATE.weekday() == 0, "START_DATE must be a Monday"
T = N_WEEKS
WEEK_STARTS = [START_DATE + timedelta(weeks=i) for i in range(T)]
WEEK_STR = np.array([d.isoformat() for d in WEEK_STARTS])
SNAPSHOT_STR = np.array([(d + timedelta(days=6)).isoformat() for d in WEEK_STARTS])

# =====================================================================
# 2. THE SHOP: categories, designs, sizes, colours
#    scale = typical total pieces sold per week for ONE design (all its
#            sizes/colours together) before festival/season effects
# =====================================================================
CATEGORIES = {
    "Silk Saree": dict(
        prefix="SSA", scale=4.0, cost=(2500, 9000), margin=(1.30, 1.45),
        n_colors=5, sizes=None, size_share=None,
        designs=["Kanchipuram Zari Border", "Kanchipuram Temple Border",
                 "Soft Silk Checks", "Banarasi Brocade", "Mysore Silk Plain",
                 "Arani Silk Stripes", "Kanchipuram Peacock Motif",
                 "Bridal Pattu Heavy Zari", "Dharmavaram Silk Contrast",
                 "Kanchipuram Mango Motif"]),
    "Cotton Saree": dict(
        prefix="CSA", scale=7.0, cost=(500, 1200), margin=(1.35, 1.60),
        n_colors=4, sizes=None, size_share=None,
        designs=["Kalamkari Print", "Chettinad Cotton Checks",
                 "Coimbatore Cotton Plain", "Madurai Sungudi",
                 "Handloom Cotton Stripes", "Kota Doria Cotton",
                 "Linen Blend Daily Wear", "Block Print Cotton"]),
    "Shirt": dict(
        prefix="SHI", scale=14.0, cost=(350, 700), margin=(1.50, 1.90),
        n_colors=3, sizes=["S", "M", "L", "XL", "XXL"],
        size_share=[0.15, 0.30, 0.30, 0.17, 0.08],
        designs=["Cotton Formal Plain", "Linen Casual", "Checked Cotton",
                 "Oxford Weave", "Printed Casual", "Striped Formal",
                 "Half Sleeve Cotton", "Mandarin Collar"]),
    "Kurta": dict(
        prefix="KUR", scale=12.0, cost=(400, 900), margin=(1.50, 1.85),
        n_colors=3, sizes=["S", "M", "L", "XL", "XXL"],
        size_share=[0.15, 0.30, 0.30, 0.17, 0.08],
        designs=["Cotton Straight Kurta", "Silk Blend Festive Kurta",
                 "Chikankari Kurta", "Short Kurta Daily",
                 "Jacquard Festive Kurta", "Nehru Kurta Set"]),
    "Kids Wear": dict(
        prefix="KID", scale=9.0, cost=(250, 600), margin=(1.55, 1.95),
        n_colors=3, sizes=["2-4Y", "4-6Y", "6-8Y", "8-10Y", "10-12Y"],
        size_share=[0.15, 0.25, 0.25, 0.20, 0.15],
        designs=["Boys Cotton Shirt", "Girls Silk Pavadai", "Boys Kurta Set",
                 "Girls Frock Cotton", "Boys Festive Dhoti Set",
                 "Girls Lehenga Set", "Kids T-shirt Pack",
                 "Kids Ethnic Jacket Set"]),
    "Veshti": dict(
        prefix="VES", scale=10.0, cost=(300, 1500), margin=(1.30, 1.50),
        n_colors=3, sizes=None, size_share=None,
        designs=["Cotton Veshti Plain", "Cotton Veshti with Border",
                 "Silk Veshti Zari Border", "Ready-made Veshti"]),
}

# TRUE colour popularity inside each category (a secret your model must learn)
COLOR_WEIGHTS = {
    "Silk Saree": {"Maroon": .22, "Royal Blue": .15, "Green": .15, "Mustard": .12,
                   "Pink": .12, "Purple": .10, "Black": .04, "Lime Green": .03,
                   "Orange": .07},
    "Cotton Saree": {"Maroon": .15, "Navy": .18, "Green": .15, "Yellow": .12,
                     "Pink": .14, "Grey": .10, "Lime Green": .03, "White": .13},
    "Shirt": {"Navy": .28, "White": .24, "Black": .18, "Sky Blue": .16,
              "Grey": .08, "Maroon": .04, "Lime Green": .02},
    "Kurta": {"White": .22, "Navy": .18, "Maroon": .16, "Cream": .16,
              "Green": .12, "Black": .12, "Lime Green": .04},
    "Kids Wear": {"Red": .20, "Yellow": .15, "Blue": .20, "Pink": .18,
                  "Green": .12, "Orange": .10, "Lime Green": .05},
    "Veshti": {"White": .55, "Cream": .30, "Off White": .15},
}

COLOR_CODE = {
    "Maroon": "MAR", "Royal Blue": "RBL", "Green": "GRN", "Mustard": "MUS",
    "Pink": "PNK", "Purple": "PUR", "Black": "BLK", "Lime Green": "LIM",
    "Orange": "ORG", "Navy": "NAV", "Yellow": "YEL", "Grey": "GRY",
    "White": "WHT", "Sky Blue": "SKY", "Cream": "CRM", "Red": "RED",
    "Blue": "BLU", "Off White": "OFW",
}

# =====================================================================
# 3. FESTIVALS AND SEASONS  (dates are approximate - edit as you like)
# =====================================================================
FESTIVALS = {
    "Pongal":         [date(2025, 1, 14), date(2026, 1, 14)],
    "Tamil New Year": [date(2025, 4, 14), date(2026, 4, 14)],
    "Diwali":         [date(2025, 10, 20), date(2026, 11, 8)],
}

# How many times higher sales are in the PEAK week before each festival
FESTIVAL_BOOST = {
    "Silk Saree":   {"Pongal": 1.8, "Tamil New Year": 2.0, "Diwali": 3.0},
    "Cotton Saree": {"Pongal": 1.8, "Tamil New Year": 1.5, "Diwali": 1.8},
    "Shirt":        {"Pongal": 2.0, "Tamil New Year": 1.6, "Diwali": 2.2},
    "Kurta":        {"Pongal": 1.6, "Tamil New Year": 1.4, "Diwali": 2.0},
    "Kids Wear":    {"Pongal": 2.2, "Tamil New Year": 1.8, "Diwali": 2.8},
    "Veshti":       {"Pongal": 3.0, "Tamil New Year": 1.5, "Diwali": 1.6},
}


def festival_ramp(week_start, fest_date):
    """0..1 shape: slow build-up for 4 weeks, peak the week before, small dip after."""
    d = (fest_date - week_start).days
    if 21 <= d <= 27:
        return 0.2
    if 14 <= d <= 20:
        return 0.5
    if 7 <= d <= 13:
        return 1.0          # peak week
    if 0 <= d <= 6:
        return 0.8          # festival week itself
    if -14 <= d <= -1:
        return -0.1         # small hangover dip after the festival
    return 0.0


def calendar_factor(category, week_start):
    """Normal-season effects: Aadi dip, Margazhi dip, wedding months for silk."""
    f = 1.0
    mid = week_start + timedelta(days=3)
    m, d = mid.month, mid.day
    if (m == 7 and d >= 17) or (m == 8 and d <= 16):
        f *= 0.60           # Aadi month: very quiet
    if (m == 12 and d >= 16) or (m == 1 and d <= 13):
        f *= 0.85           # Margazhi: slightly quiet
    if category == "Silk Saree" and m in (1, 2, 5, 6, 9, 11):
        f *= 1.25           # wedding months lift silk sarees
    return f


# =====================================================================
# 4. BUILD THE CATALOG (designs -> variants)
# =====================================================================
def build_catalog():
    designs = []
    for cat, cfg in CATEGORIES.items():
        names = list(COLOR_WEIGHTS[cat])
        w = np.array([COLOR_WEIGHTS[cat][n] for n in names])
        w = w / w.sum()
        for i, dname in enumerate(cfg["designs"], start=1):
            cost = int(round(rng.uniform(*cfg["cost"]) / 50) * 50)
            price = int(round(cost * rng.uniform(*cfg["margin"]) / 10) * 10)
            ncol = min(cfg["n_colors"], len(names))
            colors = [str(c) for c in rng.choice(names, size=ncol, replace=False, p=w)]
            designs.append(dict(
                design_id=len(designs), category=cat, design_no=i,
                design_name=dname, cost=cost, price=price,
                base_total=cfg["scale"] * float(rng.lognormal(0, 0.7)),
                colors=colors, dead=False, trend_g=0.0, launch_week=0,
                group="normal"))

    # Give some designs special secret traits (disjoint groups)
    n = len(designs)
    order = rng.permutation(n)
    groups = [("dead", round(DEAD_STOCK_SHARE * n)),
              ("rising", round(RISING_SHARE * n)),
              ("falling", round(FALLING_SHARE * n)),
              ("new", round(NEW_DESIGN_SHARE * n))]
    pos = 0
    for label, k in groups:
        for i in order[pos:pos + k]:
            d = designs[int(i)]
            d["group"] = label
            if label == "dead":
                d["dead"] = True
                d["base_total"] *= 0.03          # sells almost nothing
            elif label == "rising":
                d["trend_g"] = 0.45              # grows ~57% per year
            elif label == "falling":
                d["trend_g"] = -0.60             # shrinks ~45% per year
            elif label == "new":
                d["launch_week"] = int(rng.integers(10, 70))
        pos += k

    # Expand every design into variants (size x colour)
    variants = []
    for d in designs:
        cat, cfg = d["category"], CATEGORIES[d["category"]]
        cw = np.array([COLOR_WEIGHTS[cat][c] for c in d["colors"]])
        cw = cw * rng.lognormal(0, 0.25, len(cw))
        cw = cw / cw.sum()
        combos = []
        if cfg["sizes"]:
            for si, s in enumerate(cfg["sizes"]):
                for ci, c in enumerate(d["colors"]):
                    combos.append((s, c, cfg["size_share"][si] * cw[ci]))
        else:
            for ci, c in enumerate(d["colors"]):
                combos.append(("", c, cw[ci]))
        shares = np.array([x[2] for x in combos]) * rng.lognormal(0, 0.15, len(combos))
        shares = shares / shares.sum()
        for (s, c, _), sh in zip(combos, shares):
            code = f"{cfg['prefix']}{d['design_no']:02d}-{COLOR_CODE[c]}"
            if s:
                code += "-" + s.replace("-", "to")
            variants.append(dict(
                product_code=code, design_id=d["design_id"], category=cat,
                product_name=d["design_name"], size=s, color=c,
                cost=d["cost"], price=d["price"], share=float(sh)))
    return designs, variants


# =====================================================================
# 5. SIMULATE: demand -> sales -> stock, week by week
# =====================================================================
def simulate(designs, variants):
    V = len(variants)
    D = len(designs)
    cats = np.array([v["category"] for v in variants])
    design_of = np.array([v["design_id"] for v in variants])
    dead_v = np.array([designs[i]["dead"] for i in design_of])
    launch = np.array([designs[i]["launch_week"] for i in design_of])
    g = np.array([designs[i]["trend_g"] for i in design_of])
    lam_base = np.array([designs[i]["base_total"] * v["share"]
                         for i, v in zip(design_of, variants)])
    t_idx = np.arange(T)

    # --- true (realised) festival boosts: a little different every year
    realised = {}
    for cat in CATEGORIES:
        for fest, dates in FESTIVALS.items():
            for fd in dates:
                realised[(cat, fest, fd.year)] = (
                    FESTIVAL_BOOST[cat][fest] * float(rng.lognormal(0, 0.08)))

    # --- one "season curve" per category (festivals x calendar effects)
    curve_cat = {}
    for cat in CATEGORIES:
        curve = np.ones(T)
        for fest, dates in FESTIVALS.items():
            for fd in dates:
                peak = realised[(cat, fest, fd.year)]
                for t, ws in enumerate(WEEK_STARTS):
                    curve[t] *= 1 + (peak - 1) * festival_ramp(ws, fd)
        for t, ws in enumerate(WEEK_STARTS):
            curve[t] *= calendar_factor(cat, ws)
        curve_cat[cat] = curve
    curve = np.vstack([curve_cat[c] for c in cats])

    trend = np.exp(g[:, None] * t_idx[None, :] / 52.0)
    design_noise = rng.lognormal(0, 0.15, size=(D, T))[design_of, :]
    active = t_idx[None, :] >= launch[:, None]
    lam = lam_base[:, None] * trend * curve * design_noise * active

    # --- randomness: even with the same average, weeks differ (3, 6, 2, 5...)
    demand = rng.poisson(lam).astype(np.int64)

    # --- planted anomalies (only on fast-moving, normal, old variants)
    lam_mean = lam.sum(axis=1) / np.maximum(active.sum(axis=1), 1)
    ok = (~dead_v) & (launch <= 5)
    thresh = np.quantile(lam_mean[ok], 0.85)
    eligible = np.where(ok & (lam_mean >= thresh))[0]
    chosen = rng.choice(eligible, size=N_ZERO_STREAKS + N_BULK_ORDERS, replace=False)

    zero_streaks, bulk_orders = [], []
    arrivals = np.zeros((V, T), dtype=np.int64)       # everything that arrives
    restock_arr = np.zeros((V, T), dtype=np.int64)    # arrivals after the first batch

    for v in chosen[:N_ZERO_STREAKS]:
        start = int(rng.integers(25, T - 8))
        demand[v, start:start + 3] = 0
        zero_streaks.append(dict(
            product_code=variants[v]["product_code"],
            weeks=[WEEK_STR[start + k] for k in range(3)],
            normal_weekly_demand=round(float(lam_mean[v]), 2)))

    for v in chosen[N_ZERO_STREAKS:]:
        wk = int(rng.integers(20, T - 6))
        extra = int(rng.integers(15, 31))
        demand[v, wk] += extra
        arrivals[v, wk] += extra + 5                  # owner had stock ready
        restock_arr[v, wk] += extra + 5
        bulk_orders.append(dict(
            product_code=variants[v]["product_code"],
            week_start=WEEK_STR[wk], extra_units=extra))

    # --- first batch of stock
    init_qty = (np.ceil(lam_base * rng.uniform(6, 12, V)).astype(int)
                + rng.integers(2, 6, V))
    init_qty = np.where(dead_v, rng.integers(10, 30, V), init_qty)
    arrivals[np.arange(V), launch] += init_qty

    # --- the owner's (imperfect) reordering habit: gut feeling, no forecast
    reorder_pt = np.maximum(1, np.ceil(lam_base * 2.0)).astype(int)
    stock = np.zeros(V, dtype=np.int64)
    pending_until = np.full(V, -1)
    sales = np.zeros((V, T), dtype=np.int64)
    stock_end = np.zeros((V, T), dtype=np.int64)
    stockout = np.zeros((V, T), dtype=bool)

    for t in range(T):
        stock = stock + arrivals[:, t]
        sold = np.minimum(demand[:, t], stock)
        stockout[:, t] = (demand[:, t] > stock) & (t >= launch)
        stock = stock - sold
        sales[:, t] = sold
        stock_end[:, t] = stock

        can = (~dead_v) & (t >= launch) & (pending_until <= t)
        need = can & (stock <= reorder_pt)
        go = need & (rng.random(V) < RESTOCK_CHANCE)
        lead = rng.integers(2, 4, V)
        qty = np.maximum(3, np.round(lam_base * rng.uniform(6, 10, V))).astype(int)
        for v in np.where(go)[0]:
            a = t + int(lead[v])
            if a < T:
                arrivals[v, a] += qty[v]
                restock_arr[v, a] += qty[v]
            pending_until[v] = a

    # --- "date received" = date of the most recent batch
    date_received = []
    for v in range(V):
        weeks = np.where(restock_arr[v] > 0)[0]
        if len(weeks):
            d = WEEK_STARTS[int(weeks[-1])]
        elif launch[v] > 0:
            d = WEEK_STARTS[int(launch[v])]
        else:
            back = int(rng.integers(500, 900)) if dead_v[v] else int(rng.integers(28, 280))
            d = START_DATE - timedelta(days=back)
        date_received.append(d.isoformat())

    return dict(V=V, cats=cats, design_of=design_of, dead_v=dead_v,
                launch=launch, lam=lam, demand=demand, sales=sales,
                stock_end=stock_end, stockout=stockout, active=active,
                date_received=date_received, realised=realised,
                zero_streaks=zero_streaks, bulk_orders=bulk_orders)


# =====================================================================
# 6. MAKE THE TABLES (+ messiness)
# =====================================================================
def color_typo(name):
    r = rng.random()
    if r < 0.34:
        return name.lower()
    if r < 0.67:
        return name + " "
    i = int(rng.integers(1, len(name)))
    return name[:i] + name[i + 1:]


def make_tables(designs, variants, sim):
    V, active = sim["V"], sim["active"]
    codes = np.array([v["product_code"] for v in variants])

    products_clean = pd.DataFrame(dict(
        product_code=codes,
        product_name=[v["product_name"] for v in variants],
        category=sim["cats"],
        size=[v["size"] for v in variants],
        color=[v["color"] for v in variants],
        purchase_cost=[v["cost"] for v in variants],
        selling_price=[v["price"] for v in variants],
        date_received=sim["date_received"]))

    # --- messy copy (this is what your pipeline will receive)
    messy = products_clean.copy()
    m = rng.random(V) < MESS_COLOR_SPELLING
    messy.loc[m, "color"] = [color_typo(c) for c in messy.loc[m, "color"]]
    m = rng.random(V) < MESS_MISSING_DATE
    messy.loc[m, "date_received"] = ""
    messy_for_upload = messy.copy()
    dup_idx = rng.choice(V, size=int(V * MESS_DUP_PRODUCTS), replace=False)
    products_messy = (pd.concat([messy, messy.iloc[dup_idx]])
                      .sort_values("product_code", kind="stable")
                      .reset_index(drop=True))

    # --- weekly sales
    v_i, t_i = np.where(active)
    sales_df = pd.DataFrame(dict(
        week_start=WEEK_STR[t_i], product_code=codes[v_i],
        units_sold=sim["sales"][v_i, t_i]))
    dup_idx = rng.choice(len(sales_df), size=int(len(sales_df) * MESS_DUP_SALES),
                         replace=False)
    sales_messy = (pd.concat([sales_df, sales_df.iloc[dup_idx]])
                   .sort_values(["week_start", "product_code"], kind="stable")
                   .reset_index(drop=True))

    # --- stock snapshots
    snap_df = pd.DataFrame(dict(
        snapshot_date=SNAPSHOT_STR[t_i], product_code=codes[v_i],
        current_stock=sim["stock_end"][v_i, t_i])).astype({"current_stock": "Int64"})
    m = rng.random(len(snap_df)) < MESS_MISSING_STOCK
    snap_df.loc[m, "current_stock"] = pd.NA

    # --- the owner's latest upload (last week only)
    last = T - 1
    live = np.where(active[:, last])[0]
    upload = pd.DataFrame(dict(
        product_code=codes[live],
        product_name=messy_for_upload["product_name"].values[live],
        size=messy_for_upload["size"].values[live],
        color=messy_for_upload["color"].values[live],
        current_stock=sim["stock_end"][live, last],
        purchase_cost=messy_for_upload["purchase_cost"].values[live],
        qty_sold_since_last_update=sim["sales"][live, last],
        date_received=messy_for_upload["date_received"].values[live]))

    # --- true demand (answer key)
    true_df = pd.DataFrame(dict(
        week_start=WEEK_STR[t_i], product_code=codes[v_i],
        category=sim["cats"][v_i],
        expected_demand=np.round(sim["lam"][v_i, t_i], 3),
        true_demand=sim["demand"][v_i, t_i],
        units_sold=sim["sales"][v_i, t_i],
        stocked_out=sim["stockout"][v_i, t_i]))

    return products_clean, products_messy, sales_messy, snap_df, upload, true_df


# =====================================================================
# 7. WRITE FILES
# =====================================================================
def write_all(designs, variants, sim, tables):
    products_clean, products_messy, sales_messy, snap_df, upload, true_df = tables
    key_dir = os.path.join(OUTPUT_DIR, "answer_key")
    os.makedirs(key_dir, exist_ok=True)

    products_messy.to_csv(os.path.join(OUTPUT_DIR, "products.csv"), index=False)
    sales_messy.to_csv(os.path.join(OUTPUT_DIR, "weekly_sales.csv"), index=False)
    snap_df.to_csv(os.path.join(OUTPUT_DIR, "stock_snapshots.csv"), index=False)
    upload.to_csv(os.path.join(OUTPUT_DIR, "owner_upload_latest.csv"), index=False)
    try:
        upload.to_excel(os.path.join(OUTPUT_DIR, "owner_upload_latest.xlsx"), index=False)
    except ImportError:
        print("(openpyxl not installed - skipped the .xlsx copy; the .csv is fine)")

    products_clean.to_csv(os.path.join(key_dir, "products_clean.csv"), index=False)
    true_df.to_csv(os.path.join(key_dir, "true_weekly_demand.csv"), index=False)

    codes_by_design = {}
    for v in variants:
        codes_by_design.setdefault(v["design_id"], []).append(v["product_code"])

    def describe(group):
        return [dict(design=d["design_name"], category=d["category"],
                     variants=codes_by_design[d["design_id"]],
                     **({"launch_week_start": WEEK_STR[d["launch_week"]]}
                        if group == "new" else {}))
                for d in designs if d["group"] == group]

    key = dict(
        settings=dict(seed=SEED, start_date=START_DATE.isoformat(), n_weeks=N_WEEKS),
        festival_calendar={f: [d.isoformat() for d in ds] for f, ds in FESTIVALS.items()},
        true_festival_peak_boost={f"{c} | {f} | {y}": round(v, 3)
                                  for (c, f, y), v in sim["realised"].items()},
        true_size_share={c: dict(zip(cfg["sizes"], cfg["size_share"]))
                         for c, cfg in CATEGORIES.items() if cfg["sizes"]},
        true_color_weights=COLOR_WEIGHTS,
        dead_stock_designs=describe("dead"),
        rising_designs=describe("rising"),
        falling_designs=describe("falling"),
        new_designs_launched_in_window=describe("new"),
        planted_zero_streaks=sim["zero_streaks"],
        planted_bulk_orders=sim["bulk_orders"],
        notes=[
            "Sizes are blank for sarees and veshti (free size).",
            "Sales are capped by stock: when stocked_out is True in "
            "true_weekly_demand.csv, real demand was higher than units sold.",
            "date_received is the date of the most recent batch.",
            "A zero-streak may overlap with a stock-out; check the stock table.",
        ])
    with open(os.path.join(key_dir, "answer_key.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2, ensure_ascii=False)


# =====================================================================
# 8. SANITY CHECK  (does the fake shop behave like a real one?)
# =====================================================================
def sanity_check(designs, variants, sim, tables):
    products_clean, _, sales_messy, _, _, true_df = tables
    cats = sim["cats"]
    V = sim["V"]
    sales, demand = sim["sales"], sim["demand"]
    cost = np.array([v["cost"] for v in variants])
    sizes = np.array([v["size"] for v in variants])

    print("\n" + "=" * 62)
    print("SANITY CHECK")
    print("=" * 62)
    print(f"Variants (rows in products): {V}")
    print(f"Weeks of history: {T}   ({WEEK_STARTS[0]} to {WEEK_STARTS[-1]})")
    print(f"Rows in weekly_sales.csv (incl. duplicates): {len(sales_messy)}")

    print("\n1) Units sold per category (whole 2 years)")
    print(pd.Series({c: int(sales[cats == c].sum()) for c in CATEGORIES}).to_string())

    print("\n2) Size share of units sold, Shirt + Kurta (M and L should lead)")
    mask = np.isin(cats, ["Shirt", "Kurta"])
    sz = pd.Series({s: int(sales[mask & (sizes == s)].sum())
                    for s in ["S", "M", "L", "XL", "XXL"]})
    print((sz / sz.sum()).round(3).to_string())

    print("\n3) Festival lift: demand in PEAK week / median week of that category")
    rows = {}
    for cat in CATEGORIES:
        series = demand[cats == cat].sum(axis=0).astype(float)
        med = np.median(series[series > 0])
        r = {}
        for fest, dates in FESTIVALS.items():
            for fd in dates:
                ti = [t for t, ws in enumerate(WEEK_STARTS)
                      if 7 <= (fd - ws).days <= 13]
                if ti:
                    r[f"{fest} {fd.year}"] = round(series[ti[0]] / med, 2)
        rows[cat] = r
    print(pd.DataFrame(rows).T.to_string())

    print("\n4) Dead stock (money tied up at the last snapshot)")
    final_value = sim["stock_end"][:, -1] * cost
    dead = sim["dead_v"]
    print(f"   Dead-stock variants: {int(dead.sum())} of {V}")
    print(f"   Money in dead stock: Rs {int(final_value[dead].sum()):,}  "
          f"({final_value[dead].sum() / final_value.sum():.0%} of all stock value)")

    print("\n5) Stock-outs (lost sales)")
    print(f"   Variant-weeks with a stock-out: {int(sim['stockout'].sum())} "
          f"of {int(sim['active'].sum())}")

    print("\n6) Planted anomalies")
    print(f"   {len(sim['zero_streaks'])} zero-streaks, {len(sim['bulk_orders'])} bulk orders "
          f"(see answer_key/answer_key.json)")

    # ---- charts (optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed - skipped sanity_check.png)")
        return

    dates = pd.to_datetime(WEEK_STR)
    fig, ax = plt.subplots(3, 1, figsize=(11, 12))
    for cat in CATEGORIES:
        ax[0].plot(dates, sales[cats == cat].sum(axis=0), label=cat)
    for fest, ds in FESTIVALS.items():
        for fd in ds:
            ax[0].axvline(pd.Timestamp(fd), color="grey", ls="--", lw=0.8)
            ax[0].text(pd.Timestamp(fd), ax[0].get_ylim()[1] * 0.97, fest,
                       rotation=90, va="top", ha="right", fontsize=7)
    ax[0].set_title("Weekly units sold by category (dashed lines = festivals)")
    ax[0].legend(ncol=3, fontsize=8)

    (sz / sz.sum()).plot(kind="bar", ax=ax[1], color="#7a3b69")
    ax[1].set_title("Share of units sold by size (Shirt + Kurta)")
    ax[1].set_ylabel("share")

    val = pd.DataFrame(dict(cat=cats, value=final_value, dead=dead))
    piv = val.groupby(["cat", "dead"])["value"].sum().unstack(fill_value=0)
    piv = piv.rename(columns={False: "normal items", True: "dead-stock items"})
    piv.plot(kind="bar", stacked=True, ax=ax[2], color=["#4c8c6b", "#c0504d"])
    ax[2].set_title("Money tied up in stock at last snapshot (Rs)")
    ax[2].tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "sanity_check.png"), dpi=110)
    print(f"\nSaved chart: {os.path.join(OUTPUT_DIR, 'sanity_check.png')}")


# =====================================================================
# 9. MAIN
# =====================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    designs, variants = build_catalog()
    sim = simulate(designs, variants)
    tables = make_tables(designs, variants, sim)
    write_all(designs, variants, sim, tables)
    sanity_check(designs, variants, sim, tables)
    print(f"\nDone. Files are in the folder: {OUTPUT_DIR}/")
    print("Reminder: never let your models read the answer_key folder.")


if __name__ == "__main__":
    main()
