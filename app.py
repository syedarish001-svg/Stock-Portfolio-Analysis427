"""
NIFTY 50 Stock Screener & Portfolio Analyzer
============================================
Web version of the Colab notebook "NIFTY_50_stocks_portfolio_analysis.ipynb".

Stack  : FastAPI (JSON API + one HTML page) + Plotly.js in the browser.
         (Chosen over Dash because Dash + Plotly + pandas is very close to
         Vercel's 250 MB function-size limit; this stack is much lighter.)
Run    : uvicorn app:app --reload          (local)
Deploy : push to GitHub and import the repo in Vercel (see vercel.json).

Repository layout
-----------------
    app.py
    requirements.txt
    vercel.json
    data/
        TCS 1(Customization).csv, Infosys.xlsx, HCL Technologies.xlsx, ...   <- fundamentals
        TCS_prices.csv, Infosys_prices.csv, "HCL Tech_prices.csv", ...       <- price history

The price CSVs are exactly the files the notebook's first cell writes
("<Company>_prices.csv").  They are read from disk, so the deployed app never
calls Yahoo Finance (cloud IPs are often rate-limited and downloads are slow).
"""
import math
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

# --------------------------------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")  # relative to the repo, not /content/sample_data

# company -> (NSE ticker, fundamentals file name, sector)   [same mapping as the notebook]
COMPANIES: Dict[str, Tuple[str, str, str]] = {
    "TCS": ("TCS.NS", "TCS 1(Customization).csv", "IT"),
    "Infosys": ("INFY.NS", "Infosys.xlsx", "IT"),
    "HCL Tech": ("HCLTECH.NS", "HCL Technologies.xlsx", "IT"),
    "Maruti Suzuki": ("MARUTI.NS", "Maruti Suzuki.xlsx", "Auto"),
    "M&M": ("M&M.NS", "M & M.xlsx", "Auto"),
    "Eicher Motors": ("EICHERMOT.NS", "Eicher Motors.xlsx", "Auto"),
    "ITC": ("ITC.NS", "ITC.xlsx", "FMCG"),
    "HUL": ("HINDUNILVR.NS", "Hind. Unilever.xlsx", "FMCG"),
    "Nestle India": ("NESTLEIND.NS", "Nestle India.xlsx", "FMCG"),
    "ONGC": ("ONGC.NS", "O N G C.xlsx", "Energy"),
    "Reliance": ("RELIANCE.NS", "Reliance Industries.xlsx", "Energy"),
    "Coal India": ("COALINDIA.NS", "Coal India.xlsx", "Energy"),
    "Sun Pharma": ("SUNPHARMA.NS", "Sun Pharma.Inds.xlsx", "Pharma"),
    "Cipla": ("CIPLA.NS", "Cipla.xlsx", "Pharma"),
    "Dr Reddy": ("DRREDDY.NS", "Dr Reddy's Labs.xlsx", "Pharma"),
}

# Same fallback values the notebook used when a metric could not be read.
FALLBACK = {"roe": 15.0, "roce": 18.0, "pe": 25.0, "de": 0.2}
TRADING_DAYS = 252

app = FastAPI(title="NIFTY 50 Screener & Portfolio Analyzer")


# --------------------------------------------------------------------------
# 2. FILE DISCOVERY (case/space-insensitive, so "M & M.xlsx" == "m&m.XLSX")
# --------------------------------------------------------------------------
def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9&]", "", name.lower())


def _list_data_files() -> List[str]:
    """All files in data/ and data/prices/ (one level), as full paths."""
    out: List[str] = []
    for folder in (DATA_DIR, os.path.join(DATA_DIR, "prices")):
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                p = os.path.join(folder, f)
                if os.path.isfile(p):
                    out.append(p)
    return out


def _find_price_file(company: str) -> Optional[str]:
    wanted = _norm(company + "_prices")
    for p in _list_data_files():
        if _norm(os.path.splitext(os.path.basename(p))[0]) == wanted:
            return p
    return None


def _find_fund_file(company: str, mapped_name: str) -> Optional[str]:
    wanted = {_norm(os.path.splitext(mapped_name)[0]), _norm(company)}
    for p in _list_data_files():
        stem = os.path.splitext(os.path.basename(p))[0]
        ext = os.path.splitext(p)[1].lower()
        if ext not in (".xlsx", ".xlsm", ".csv") or stem.lower().endswith("prices"):
            continue
        if _norm(stem) in wanted:
            return p
    return None


# --------------------------------------------------------------------------
# 3. PRICE DATA + TECHNICAL INDICATORS  (logic copied from notebook cell 3)
# --------------------------------------------------------------------------
def _read_prices(path: str) -> pd.Series:
    """Read a '<Company>_prices.csv' written by the notebook into a Close series."""
    raw = pd.read_csv(path)
    lower = {str(c).strip().lower(): c for c in raw.columns}
    date_col = lower.get("date") or lower.get("datetime") or raw.columns[0]
    close_col = lower.get("close") or lower.get("adj close")
    if close_col is None:
        raise ValueError("no 'Close' column")
    # Keep only 'YYYY-MM-DD' (avoids timezone shifts); stray header rows become NaT and are dropped.
    dates = pd.to_datetime(raw[date_col].astype(str).str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    close = pd.to_numeric(raw[close_col], errors="coerce")
    s = pd.Series(close.values, index=dates).dropna()
    s = s[~s.index.isna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if len(s) < 30:
        raise ValueError("fewer than 30 valid rows")
    return s


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """SMA50/200, RSI(14, simple rolling mean as in the notebook), MACD(12,26,9)."""
    df = df.copy()
    close = df["Close"]
    df["SMA50"] = close.rolling(window=50).mean()
    df["SMA200"] = close.rolling(window=200).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()
    return df


@lru_cache(maxsize=1)
def load_prices() -> Dict[str, Any]:
    """Load every price file once per server instance."""
    closes: Dict[str, pd.Series] = {}
    indicators: Dict[str, pd.DataFrame] = {}
    problems: Dict[str, str] = {}
    for company in COMPANIES:
        path = _find_price_file(company)
        if path is None:
            problems[company] = f"price file '{company}_prices.csv' not found in data/"
            continue
        try:
            s = _read_prices(path)
        except Exception as exc:  # noqa: BLE001 - report any parse problem to the UI
            problems[company] = f"could not read {os.path.basename(path)}: {exc}"
            continue
        closes[company] = s
        indicators[company] = calculate_indicators(pd.DataFrame({"Close": s}))
    return {
        "closes": pd.DataFrame(closes).sort_index(),
        "indicators": indicators,
        "problems": problems,
    }


@lru_cache(maxsize=1)
def technical_table() -> pd.DataFrame:
    """Latest technical signals per stock (notebook cell 3)."""
    rows = []
    for company, df in load_prices()["indicators"].items():
        latest = df.iloc[-1]
        trend = "Bullish" if latest["Close"] > latest["SMA50"] > latest["SMA200"] else "Bearish"
        rsi = latest["RSI"]
        rsi_zone = "Oversold" if rsi < 30 else ("Overbought" if rsi > 70 else "Neutral")
        macd = "Bullish" if latest["MACD"] > latest["Signal_Line"] else "Bearish"
        rows.append(
            {
                "Company": company,
                "price": round(float(latest["Close"]), 2),
                "rsi": round(float(rsi), 2) if pd.notna(rsi) else None,
                "trend": trend,
                "rsi_zone": rsi_zone,
                "macd": macd,
                "as_of": df.index[-1].strftime("%Y-%m-%d"),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. FUNDAMENTALS PARSER
#    The notebook only looked for column headers and silently fell back to
#    default numbers.  This parser also understands:
#      (a) metrics stored as ROW labels   ("ROE %" | 12.1 | 13.4 | ...)
#      (b) Screener.in "Data Sheet" exports (ratios are computed from
#          Net profit, Equity, Reserves, Borrowings, Market Cap, ...)
#    and records exactly where every number came from.
# --------------------------------------------------------------------------
METRIC_RE = {
    "roe": re.compile(r"(^|[^a-z])roe([^a-z]|$)|return on (average )?(net ?worth|equity)"),
    "roce": re.compile(r"(^|[^a-z])roce([^a-z]|$)|return on (average )?capital"),
    "pe": re.compile(r"(^|[^a-z])p\s*/\s*e([^a-z]|$)|(^|[^a-z])pe ratio|price[ /-]*(to)?[ /-]*earnings?"),
    "de": re.compile(r"(^|[^a-z])d\s*/\s*e([^a-z]|$)|debt[ /-]*(to)?[ /-]*equity"),
}
NUM_RE = re.compile(r"^[-+]?\d+(\.\d+)?$|^[-+]?\.\d+$")


def _to_float(v: Any) -> Optional[float]:
    """Convert a spreadsheet cell to float, or None if it is not a number."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        s = v.strip().replace(",", "").replace("%", "").replace("₹", "").replace(" ", "")
        neg = s.startswith("(") and s.endswith(")")
        s = s.strip("()")
        if NUM_RE.match(s):
            f = float(s)
            return -f if neg else f
    return None


def _read_grids(path: str) -> Dict[str, np.ndarray]:
    """Return {sheet_name: 2-D object array} for an .xlsx or .csv file."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, header=None, dtype=object, on_bad_lines="skip", encoding_errors="replace")
        return {"csv": df.to_numpy(dtype=object)}
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object, engine="openpyxl")
    return {name: df.to_numpy(dtype=object) for name, df in sheets.items()}


def _last(values) -> Optional[float]:
    nums = [x for x in (_to_float(v) for v in values) if x is not None]
    return nums[-1] if nums else None


def _find_metric(grid: np.ndarray, key: str) -> Optional[Tuple[float, str]]:
    """Find a label cell matching the metric; take the latest number beside/below it."""
    pat = METRIC_RE[key]
    n_rows, n_cols = grid.shape
    for r in range(n_rows):
        for c in range(n_cols):
            cell = grid[r, c]
            if not isinstance(cell, str):
                continue
            s = cell.strip().lower()
            if not s or len(s) > 60 or not pat.search(s):
                continue
            right = _last(grid[r, c + 1:])
            if right is not None:  # metric stored as a row label
                return right, f"row {r + 1}"
            below: List[float] = []  # metric stored as a column header
            for rr in range(r + 1, min(n_rows, r + 400)):
                v = grid[rr, c]
                f = _to_float(v)
                if f is not None:
                    below.append(f)
                elif isinstance(v, str) and v.strip():
                    break
            if below:
                return below[-1], f"column {c + 1}"
    return None


def _row_last(grid: np.ndarray, label: str) -> Optional[float]:
    """Latest value of the first row whose label (col A/B) equals `label` (Screener layout)."""
    for r in range(grid.shape[0]):
        for c in range(min(2, grid.shape[1])):
            cell = grid[r, c]
            if isinstance(cell, str) and cell.strip().lower().rstrip(":") == label:
                v = _last(grid[r, c + 1:])
                if v is not None:
                    return v
    return None


def _compute_from_statements(grid: np.ndarray) -> Dict[str, float]:
    """Screener.in 'Data Sheet': derive ratios from the raw statements (approximations)."""
    g = lambda label: _row_last(grid, label)  # noqa: E731
    net_profit, pbt, interest = g("net profit"), g("profit before tax"), g("interest")
    equity, reserves, borrowings = g("equity share capital"), g("reserves"), g("borrowings")
    mcap, price, shares = g("market capitalization"), g("current price"), g("adjusted equity shares in cr")
    out: Dict[str, float] = {}
    if None not in (equity, reserves):
        net_worth = equity + reserves
        if net_worth > 0:
            if net_profit is not None:
                out["roe"] = net_profit / net_worth * 100
            if borrowings is not None:
                out["de"] = borrowings / net_worth
                if pbt is not None and interest is not None:
                    out["roce"] = (pbt + interest) / (net_worth + borrowings) * 100
    if net_profit and net_profit > 0:
        if mcap:
            out["pe"] = mcap / net_profit
        elif price and shares:
            out["pe"] = price / (net_profit / shares)
    return out


def _parse_fundamentals(path: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {"file": os.path.basename(path), "values": {}, "sources": {}, "error": None}
    try:
        grids = _read_grids(path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    # Pass 1: ratios that exist in the file as labelled numbers.
    for key in METRIC_RE:
        for sheet, grid in grids.items():
            hit = _find_metric(grid, key)
            if hit is not None:
                result["values"][key] = hit[0]
                result["sources"][key] = f"file ({sheet}, {hit[1]})"
                break
    # Pass 2: anything still missing -> compute from raw statements.
    if len(result["values"]) < 4:
        for sheet, grid in grids.items():
            for key, val in _compute_from_statements(grid).items():
                if key not in result["values"]:
                    result["values"][key] = val
                    result["sources"][key] = f"computed from statements ({sheet})"
    return result


@lru_cache(maxsize=1)
def load_fundamentals() -> Dict[str, Any]:
    """Parse all fundamentals files; fill gaps; flag where numbers came from."""
    universe = list(load_prices()["closes"].columns)
    parsed: Dict[str, Dict[str, Any]] = {}
    report: Dict[str, Any] = {}
    for company in universe:
        path = _find_fund_file(company, COMPANIES[company][1])
        if path is None:
            parsed[company] = {"values": {}, "sources": {}}
            report[company] = {"file": None, "sources": {}, "missing": list(METRIC_RE), "error": "file not found in data/"}
            continue
        res = _parse_fundamentals(path)
        parsed[company] = res
        report[company] = {
            "file": res["file"],
            "sources": res["sources"],
            "missing": [k for k in METRIC_RE if k not in res["values"]],
            "error": res["error"],
        }

    rows = []
    for company in universe:
        vals = parsed[company]["values"]
        rows.append({"Company": company, **{k: vals.get(k, np.nan) for k in METRIC_RE}})
    df = pd.DataFrame(rows)

    # If ratios are stored as fractions (0.18 instead of 18) convert to percent.
    for k in ("roe", "roce"):
        col = df[k].dropna()
        if len(col) and col.abs().max() <= 1.5:
            df[k] = df[k] * 100
    # A non-positive P/E means losses; treat it as the worst (highest) P/E, not the best.
    loss_making = df["pe"] <= 0
    if loss_making.any():
        df.loc[loss_making, "pe"] = df.loc[~loss_making, "pe"].max() if (~loss_making).any() else np.nan

    n_parsed = df[list(METRIC_RE)].notna().sum(axis=1)
    df["fund_source"] = np.where(n_parsed == 4, "files", np.where(n_parsed == 0, "default", "partial"))

    warnings: List[str] = []
    for k in METRIC_RE:
        if df[k].notna().sum() == 0:
            df[k] = FALLBACK[k]
            warnings.append(
                f"No {k.upper().replace('PE', 'P/E').replace('DE', 'D/E')} value could be read from any file in data/; "
                f"notebook default ({FALLBACK[k]}) is used for every stock."
            )
        else:
            fill = df[k].median()
            df[k] = df[k].fillna(fill)
    if df["fund_source"].eq("default").all():  # one clear message instead of four
        warnings = ["None of the fundamentals files could be parsed, so every stock has identical fundamentals "
                    "(notebook defaults) and the ranking is driven only by the technical score. "
                    "Open the Data Quality panel to see why."]
    return {"df": df, "report": report, "warnings": warnings}


# --------------------------------------------------------------------------
# 5. SCORING & SHORTLISTING  (notebook cell 4, with user-adjustable weights)
# --------------------------------------------------------------------------
TECH_MAP = {"Bullish": 100, "Neutral": 50, "Bearish": 0}


def build_ranking(w_fund_pct: float) -> pd.DataFrame:
    """Fundamental score (rank-based, 0-100) + technical score, blended by w_fund."""
    fund = load_fundamentals()["df"]
    df = fund.merge(technical_table(), on="Company")
    df["Fund_Score"] = (
        df["roe"].rank(pct=True) * 25
        + df["roce"].rank(pct=True) * 25
        + df["pe"].rank(pct=True, ascending=False) * 25  # lower P/E = better
        + df["de"].rank(pct=True, ascending=False) * 25  # lower D/E = better
    )
    df["Tech_Score"] = df["trend"].map(TECH_MAP) * 0.5 + df["macd"].map(TECH_MAP) * 0.5
    wf = min(max(w_fund_pct, 0.0), 100.0) / 100.0
    df["Total_Score"] = df["Fund_Score"] * wf + df["Tech_Score"] * (1 - wf)
    df["sector"] = df["Company"].map(lambda c: COMPANIES[c][2])
    return df.sort_values(["Total_Score", "Fund_Score"], ascending=False, kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------
# 6. JSON HELPERS
# --------------------------------------------------------------------------
def clean(o: Any) -> Any:
    """Make numpy/pandas values JSON-safe (NaN/inf -> null)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _require_data() -> None:
    data = load_prices()
    if data["closes"].empty:
        raise HTTPException(
            status_code=503,
            detail="No price files found. Put '<Company>_prices.csv' files (written by notebook cell 1) in the data/ folder.",
        )


# --------------------------------------------------------------------------
# 7. API ENDPOINTS
# --------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return JSONResponse(clean({"status": "ok", "stocks_loaded": int(load_prices()["closes"].shape[1])}))


@app.get("/api/meta")
def meta():
    """Static info for the UI: stock list, data quality, price date range."""
    _require_data()
    prices = load_prices()
    fund = load_fundamentals()
    closes = prices["closes"]
    return JSONResponse(
        clean(
            {
                "companies": [{"name": c, "sector": COMPANIES[c][2]} for c in closes.columns],
                "price_range": [closes.index.min().strftime("%Y-%m-%d"), closes.index.max().strftime("%Y-%m-%d")],
                "warnings": fund["warnings"] + [f"{c}: {m}" for c, m in prices["problems"].items()],
                "data_quality": fund["report"],
            }
        )
    )


@app.get("/api/screener")
def screener(
    min_roe: float = 0.0,
    min_roce: float = 0.0,
    max_pe: float = 1000.0,
    max_de: float = 100.0,
    w_fund: float = 60.0,
    trend: str = "all",  # all | bullish
    rsi: str = "all",  # all | not_overbought
    top_n: int = 3,
):
    """Rank all stocks and mark which pass the user's filters."""
    _require_data()
    df = build_ranking(w_fund)
    ok = (df["roe"] >= min_roe) & (df["roce"] >= min_roce) & (df["pe"] > 0) & (df["pe"] <= max_pe) & (df["de"] <= max_de)
    if trend == "bullish":
        ok &= df["trend"] == "Bullish"
    if rsi == "not_overbought":
        ok &= df["rsi_zone"] != "Overbought"
    df["eligible"] = ok
    top_n = max(1, min(int(top_n), len(df)))
    selected = df[df["eligible"]].head(top_n)["Company"].tolist()
    df["selected"] = df["Company"].isin(selected)
    df["rank"] = np.arange(1, len(df) + 1)
    cols = ["rank", "Company", "sector", "roe", "roce", "pe", "de", "price", "rsi", "trend", "rsi_zone", "macd",
            "Fund_Score", "Tech_Score", "Total_Score", "eligible", "selected", "fund_source", "as_of"]
    return JSONResponse(
        clean(
            {
                "rows": df[cols].round(2).to_dict(orient="records"),
                "selected": selected,
                "eligible_count": int(df["eligible"].sum()),
                "universe": len(df),
            }
        )
    )


@app.get("/api/stock")
def stock(company: str, years: int = 2):
    """Price + SMA50/200, RSI and MACD series for one stock (notebook cell 5)."""
    _require_data()
    ind = load_prices()["indicators"].get(company)
    if ind is None:
        raise HTTPException(status_code=400, detail=f"Unknown stock '{company}'.")
    if years > 0:
        ind = ind[ind.index >= ind.index.max() - pd.DateOffset(years=years)]
    return JSONResponse(
        clean(
            {
                "company": company,
                "dates": [d.strftime("%Y-%m-%d") for d in ind.index],
                "close": ind["Close"].round(2).tolist(),
                "sma50": ind["SMA50"].round(2).tolist(),
                "sma200": ind["SMA200"].round(2).tolist(),
                "rsi": ind["RSI"].round(2).tolist(),
                "macd": ind["MACD"].round(3).tolist(),
                "signal": ind["Signal_Line"].round(3).tolist(),
            }
        )
    )


@app.get("/api/portfolio")
def portfolio(
    companies: List[str] = Query(default=[]),
    scheme: str = "equal",  # equal | score | invvol | custom
    weights: List[float] = Query(default=[]),  # custom weights, same order as `companies`
    w_fund: float = 60.0,
    rf: float = 6.5,  # risk-free rate, % per year
    years: int = 3,  # look-back window; 0 = all history
    amount: float = 100000.0,
    rebalance: str = "none",  # none (buy & hold) | daily
):
    """Build a portfolio from the chosen stocks and compute performance & risk."""
    _require_data()
    closes_all = load_prices()["closes"]
    companies = list(dict.fromkeys(companies))  # de-duplicate, keep order
    if not companies:
        raise HTTPException(status_code=400, detail="Select at least one stock.")
    unknown = [c for c in companies if c not in closes_all.columns]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown stock(s): {', '.join(unknown)}")
    if amount <= 0:
        raise HTTPException(status_code=400, detail="Investment amount must be positive.")

    window = closes_all
    if years > 0:
        window = closes_all[closes_all.index >= closes_all.index.max() - pd.DateOffset(years=years)]
    px = window[companies].dropna()
    if len(px) < 30:
        raise HTTPException(status_code=400, detail="Fewer than 30 common trading days for this selection / window.")
    rets = px.pct_change().dropna()

    ann_vol_each = rets.std() * math.sqrt(TRADING_DAYS)
    ann_ret_each = (px.iloc[-1] / px.iloc[0]) ** (365.25 / max((px.index[-1] - px.index[0]).days, 1)) - 1

    # ---- weights ----
    n = len(companies)
    if scheme == "score":
        rank = build_ranking(w_fund).set_index("Company")["Total_Score"]
        raw = np.array([max(float(rank.get(c, 0.0)), 0.0) for c in companies])
    elif scheme == "invvol":
        raw = np.array([1.0 / v if v and v > 0 else 0.0 for v in ann_vol_each.values])
    elif scheme == "custom":
        if len(weights) != n:
            raise HTTPException(status_code=400, detail="Provide one custom weight per selected stock.")
        raw = np.clip(np.array(weights, dtype=float), 0, None)
    elif scheme == "equal":
        raw = np.ones(n)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown weighting scheme '{scheme}'.")
    w = raw / raw.sum() if raw.sum() > 0 else np.ones(n) / n

    # ---- portfolio value path ----
    if rebalance == "daily":
        port_ret = (rets * w).sum(axis=1)
        growth = (1 + port_ret).cumprod()
        growth = pd.concat([pd.Series([1.0], index=[px.index[0]]), growth])
    else:  # buy & hold
        growth = (px / px.iloc[0] * w).sum(axis=1)
    value = growth * amount
    daily = value.pct_change().dropna()

    # ---- benchmark: equal-weight basket of the whole universe, daily rebalanced ----
    bench_ret = window.pct_change().mean(axis=1, skipna=True).reindex(value.index).fillna(0.0)
    bench_ret.iloc[0] = 0.0
    bench_value = (1 + bench_ret).cumprod() * amount

    # ---- metrics ----
    years_span = max((value.index[-1] - value.index[0]).days / 365.25, 1e-9)
    total_ret = value.iloc[-1] / value.iloc[0] - 1
    cagr = (1 + total_ret) ** (1 / years_span) - 1 if total_ret > -1 else -1.0
    ann_vol = daily.std() * math.sqrt(TRADING_DAYS)
    ann_mean = daily.mean() * TRADING_DAYS
    sharpe = (ann_mean - rf / 100.0) / ann_vol if ann_vol > 0 else None
    dd = value / value.cummax() - 1
    bench_total = bench_value.iloc[-1] / bench_value.iloc[0] - 1
    weighted_vol = float((w * ann_vol_each.values).sum())

    alloc = []
    for c, wi in zip(companies, w):
        alloc.append(
            {
                "company": c,
                "sector": COMPANIES[c][2],
                "weight": wi * 100,
                "amount": wi * amount,
                "price": float(closes_all[c].dropna().iloc[-1]),
                "shares": int(wi * amount // float(closes_all[c].dropna().iloc[-1])),
                "ann_return": ann_ret_each[c] * 100,
                "ann_vol": ann_vol_each[c] * 100,
            }
        )

    corr = rets.corr()
    return JSONResponse(
        clean(
            {
                "allocation": alloc,
                "metrics": {
                    "total_return": total_ret * 100,
                    "cagr": cagr * 100,
                    "ann_vol": ann_vol * 100,
                    "sharpe": sharpe,
                    "max_drawdown": dd.min() * 100,
                    "best_day": daily.max() * 100,
                    "worst_day": daily.min() * 100,
                    "final_value": value.iloc[-1],
                    "bench_total_return": bench_total * 100,
                    "diversification_ratio": weighted_vol / ann_vol if ann_vol > 0 else None,
                    "days": int(len(value)),
                    "start": value.index[0].strftime("%Y-%m-%d"),
                    "end": value.index[-1].strftime("%Y-%m-%d"),
                },
                "series": {
                    "dates": [d.strftime("%Y-%m-%d") for d in value.index],
                    "portfolio": value.round(2).tolist(),
                    "benchmark": bench_value.round(2).tolist(),
                    "drawdown": (dd * 100).round(2).tolist(),
                },
                "corr": {"labels": companies, "z": corr.round(3).values.tolist()},
            }
        )
    )


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(INDEX_HTML)


# --------------------------------------------------------------------------
# 8. FRONT END (single HTML page, Plotly.js from CDN)
# --------------------------------------------------------------------------
INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NIFTY 50 Screener &amp; Portfolio</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
:root{--bg:#f5f7fa;--card:#fff;--text:#1b2430;--muted:#5d6978;--line:#e2e7ee;--accent:#2f6fdf;--good:#1b8a4b;--bad:#c0392b;--warn:#b7791f;--chip:#eef2f8}
@media (prefers-color-scheme:dark){:root{--bg:#10151c;--card:#18202b;--text:#e8edf3;--muted:#9aa7b6;--line:#2a3441;--accent:#6ea0ff;--good:#4cc786;--bad:#f0776a;--warn:#e3b04b;--chip:#222c39}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{padding:18px 24px 0}
h1{margin:0;font-size:20px} .sub{color:var(--muted);margin-top:2px;font-size:12.5px}
.tabs{display:flex;gap:4px;padding:14px 24px 0;border-bottom:1px solid var(--line)}
.tab{border:0;background:none;color:var(--muted);padding:10px 16px;font:inherit;font-weight:600;cursor:pointer;border-bottom:3px solid transparent}
.tab[aria-selected=true]{color:var(--accent);border-bottom-color:var(--accent)}
main{padding:18px 24px 40px;max-width:1400px;margin:auto}
.panel{display:none}.panel.active{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:16px}
.card h2{font-size:14px;margin:0 0 10px}
.grid{display:grid;gap:16px}
.g2{grid-template-columns:1fr 1fr}.g3{grid-template-columns:repeat(3,1fr)}
.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px 22px}
.ctl label{display:flex;justify-content:space-between;font-weight:600;font-size:12.5px;margin-bottom:4px}
.ctl label span{color:var(--accent);font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--accent)}
select,input[type=number]{width:100%;padding:7px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--text);font:inherit}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.kpi small{color:var(--muted);display:block;font-size:11.5px}.kpi b{font-size:20px;font-variant-numeric:tabular-nums}
.pos{color:var(--good)}.neg{color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th{text-align:right;color:var(--muted);font-weight:600;padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3){text-align:left}
tr.out td{opacity:.45}
.scroll{overflow-x:auto}
.badge{display:inline-block;padding:1px 8px;border-radius:20px;font-size:11.5px;font-weight:600;background:var(--chip)}
.b-good{color:var(--good)}.b-bad{color:var(--bad)}.b-warn{color:var(--warn)}.b-acc{background:var(--accent);color:#fff}
.picks{display:flex;flex-wrap:wrap;gap:8px}
.pick{display:flex;align-items:center;gap:6px;background:var(--chip);border-radius:20px;padding:4px 12px;cursor:pointer;user-select:none}
.pick input{accent-color:var(--accent)}
.alert{background:color-mix(in srgb,var(--warn) 14%,transparent);border:1px solid var(--warn);border-radius:8px;padding:8px 12px;margin-bottom:12px;font-size:13px}
.error{background:color-mix(in srgb,var(--bad) 14%,transparent);border:1px solid var(--bad);border-radius:8px;padding:8px 12px;margin-bottom:12px}
button.sm{border:1px solid var(--line);background:var(--card);color:var(--text);border-radius:6px;padding:5px 10px;font:inherit;cursor:pointer}
details summary{cursor:pointer;font-weight:600}
.note{color:var(--muted);font-size:12px;margin-top:8px}
@media(max-width:900px){.g2,.g3{grid-template-columns:1fr}main{padding:14px}}
</style>
</head>
<body>
<header>
  <h1>NIFTY 50 Stock Screener &amp; Portfolio Analyzer</h1>
  <div class="sub" id="subtitle">Fundamental + technical ranking, then portfolio construction. Educational tool, not investment advice.</div>
</header>
<div class="tabs" role="tablist">
  <button class="tab" role="tab" id="tab1" aria-selected="true" data-panel="p1">Stock Screener &amp; Rankings</button>
  <button class="tab" role="tab" id="tab2" aria-selected="false" data-panel="p2">Portfolio Allocation &amp; Analysis</button>
</div>
<main>
<div id="warnings"></div>
<div id="errbox"></div>

<!-- ============================ TAB 1 ============================ -->
<section class="panel active" id="p1">
  <div class="card">
    <h2>Screening parameters</h2>
    <div class="controls">
      <div class="ctl"><label>Min ROE (%) <span id="v_roe"></span></label><input type="range" id="roe" min="0" max="50" step="0.5" value="10"></div>
      <div class="ctl"><label>Min ROCE (%) <span id="v_roce"></span></label><input type="range" id="roce" min="0" max="60" step="0.5" value="10"></div>
      <div class="ctl"><label>Max P/E <span id="v_pe"></span></label><input type="range" id="pe" min="5" max="150" step="1" value="60"></div>
      <div class="ctl"><label>Max Debt/Equity <span id="v_de"></span></label><input type="range" id="de" min="0" max="5" step="0.05" value="1.5"></div>
      <div class="ctl"><label>Fundamental weight <span id="v_wfund"></span></label><input type="range" id="wfund" min="0" max="100" step="5" value="60"></div>
      <div class="ctl"><label>Shortlist size (Top N) <span id="v_topn"></span></label><input type="range" id="topn" min="1" max="10" step="1" value="3"></div>
      <div class="ctl"><label>Trend filter</label><select id="trend"><option value="all">All stocks</option><option value="bullish">Bullish only (Close &gt; SMA50 &gt; SMA200)</option></select></div>
      <div class="ctl"><label>RSI filter</label><select id="rsi"><option value="all">All stocks</option><option value="not_overbought">Exclude overbought (RSI &gt; 70)</option></select></div>
    </div>
    <div class="note">Total score = fundamental weight × Fundamental score (ROE, ROCE, P/E, D/E ranks) + remaining weight × Technical score (SMA trend, MACD). Notebook default is 60 / 40. Stocks that fail a filter stay in the table (greyed) but cannot be shortlisted.</div>
  </div>

  <div class="kpis" id="kpis1"></div>

  <div class="card"><h2>Rankings</h2><div class="scroll"><table id="rank_table"></table></div></div>

  <div class="grid g2">
    <div class="card"><h2>Total score breakdown</h2><div id="ch_scores" style="height:420px"></div></div>
    <div class="card"><h2>Fundamental vs technical score</h2><div id="ch_scatter" style="height:420px"></div></div>
  </div>

  <div class="card">
    <h2>Technical analysis</h2>
    <div class="controls" style="margin-bottom:8px;max-width:520px">
      <div class="ctl"><label>Stock</label><select id="stock_sel"></select></div>
      <div class="ctl"><label>History</label><select id="stock_years"><option value="1">1 year</option><option value="2" selected>2 years</option><option value="5">5 years</option><option value="0">All</option></select></div>
    </div>
    <div id="ch_tech" style="height:640px"></div>
  </div>

  <div class="card"><details><summary>Data quality: where did each fundamental number come from?</summary>
    <div class="scroll" style="margin-top:10px"><table id="dq_table"></table></div>
    <div class="note">"file" = read directly from your Excel/CSV; "computed" = derived from raw statements (ROE = Net profit / (Equity + Reserves); ROCE = (PBT + Interest) / (Equity + Reserves + Borrowings); D/E = Borrowings / (Equity + Reserves); P/E = Market cap / Net profit). Missing values are replaced by the median of the other stocks, or by the notebook defaults if nothing was readable.</div>
  </details></div>
</section>

<!-- ============================ TAB 2 ============================ -->
<section class="panel" id="p2">
  <div class="card">
    <h2>Stocks in the portfolio</h2>
    <div class="picks" id="picks"></div>
    <div style="margin-top:10px"><button class="sm" id="reset_picks">Reset to Top N from screener</button>
      <span class="note" id="pick_note"></span></div>
  </div>
  <div class="card">
    <h2>Portfolio parameters</h2>
    <div class="controls">
      <div class="ctl"><label>Weighting scheme</label><select id="scheme">
        <option value="equal">Equal weight</option>
        <option value="score">Score-weighted (by Total score)</option>
        <option value="invvol">Inverse volatility (risk parity-style)</option>
        <option value="custom">Custom weights (sliders below)</option></select></div>
      <div class="ctl"><label>Look-back period</label><select id="years"><option value="1">1 year</option><option value="3" selected>3 years</option><option value="5">5 years</option><option value="0">All available</option></select></div>
      <div class="ctl"><label>Rebalancing</label><select id="rebalance"><option value="none">None (buy &amp; hold)</option><option value="daily">Daily to target weights</option></select></div>
      <div class="ctl"><label>Investment amount (₹)</label><input type="number" id="amount" value="100000" min="1000" step="1000"></div>
      <div class="ctl"><label>Risk-free rate (% p.a.) <span id="v_rf"></span></label><input type="range" id="rf" min="0" max="12" step="0.25" value="6.5"></div>
    </div>
    <div id="custom_box" style="display:none;margin-top:14px"><div class="controls" id="custom_sliders"></div>
      <div class="note">Custom weights are normalised to 100%.</div></div>
  </div>

  <div class="kpis" id="kpis2"></div>

  <div class="grid g2">
    <div class="card"><h2>Allocation</h2><div id="ch_alloc" style="height:340px"></div></div>
    <div class="card"><h2>Allocation details</h2><div class="scroll"><table id="alloc_table"></table></div></div>
  </div>
  <div class="card"><h2>Growth of investment vs equal-weight basket of all stocks</h2><div id="ch_growth" style="height:380px"></div></div>
  <div class="grid g2">
    <div class="card"><h2>Drawdown</h2><div id="ch_dd" style="height:320px"></div></div>
    <div class="card"><h2>Correlation of daily returns</h2><div id="ch_corr" style="height:320px"></div></div>
  </div>
  <div class="card"><h2>Risk vs return (annualised, selected period)</h2><div id="ch_risk" style="height:360px"></div>
    <div class="note">Sharpe = (annualised mean daily return − risk-free rate) ÷ annualised volatility. Volatility uses 252 trading days. Past performance does not predict future returns.</div></div>
</section>
</main>

<script>
"use strict";
const $ = id => document.getElementById(id);
const state = { meta: null, rows: [], selected: [], picks: new Set(), manual: false, custom: {} };
const COLORS = ["#2f6fdf","#e67e22","#1b9e77","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"];
const inr = v => Number(v).toLocaleString("en-IN", { maximumFractionDigits: 0 });
const fx = (v, d = 2) => (v === null || v === undefined || isNaN(v)) ? "–" : Number(v).toFixed(d);
const cls = v => v > 0 ? "pos" : (v < 0 ? "neg" : "");
const debounce = (fn, ms = 250) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function showError(msg) { const b = $("errbox"); b.innerHTML = ""; if (msg) { const d = document.createElement("div"); d.className = "error"; d.textContent = msg; b.appendChild(d); } }

async function api(path, params = {}) {
  const u = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) { if (Array.isArray(v)) v.forEach(x => u.append(k, x)); else u.append(k, v); }
  const r = await fetch(path + "?" + u.toString());
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (e) {} throw new Error(m); }
  return r.json();
}

function layout(extra = {}) {
  const t = css("--text"), g = css("--line");
  return Object.assign({ paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: t, size: 12 },
    margin: { l: 55, r: 20, t: 20, b: 45 }, xaxis: { gridcolor: g }, yaxis: { gridcolor: g }, legend: { orientation: "h", y: -0.2 } }, extra);
}
const plot = (id, data, lay, cfg) => Plotly.react(id, data, lay, Object.assign({ responsive: true, displaylogo: false }, cfg || {}));

/* ----------------------------- tabs ----------------------------- */
document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(x => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === b.dataset.panel));
  setTimeout(() => document.querySelectorAll(".panel.active .js-plotly-plot").forEach(el => Plotly.Plots.resize(el)), 30);
}));

/* ------------------------- tab 1: screener ------------------------- */
function syncLabels() {
  $("v_roe").textContent = $("roe").value + "%"; $("v_roce").textContent = $("roce").value + "%";
  $("v_pe").textContent = $("pe").value + "×"; $("v_de").textContent = $("de").value;
  $("v_wfund").textContent = $("wfund").value + " / " + (100 - $("wfund").value);
  $("v_topn").textContent = $("topn").value; $("v_rf").textContent = $("rf").value + "%";
}

const screenerParams = () => ({ min_roe: $("roe").value, min_roce: $("roce").value, max_pe: $("pe").value, max_de: $("de").value,
  w_fund: $("wfund").value, trend: $("trend").value, rsi: $("rsi").value, top_n: $("topn").value });

async function loadScreener() {
  try {
    showError("");
    const d = await api("/api/screener", screenerParams());
    state.rows = d.rows; state.selected = d.selected;
    renderScreener(d);
    if (!state.manual) { state.picks = new Set(d.selected); }
    renderPicks();
    await Promise.all([loadStock(), loadPortfolio()]);
  } catch (e) { showError(e.message); }
}

function renderScreener(d) {
  const rows = d.rows, wf = $("wfund").value / 100;
  const top = rows.find(r => r.selected);
  $("kpis1").innerHTML = [
    ["Stocks analysed", d.universe], ["Pass all filters", d.eligible_count],
    ["Top pick", top ? top.Company : "none"], ["Top score", top ? fx(top.Total_Score, 1) : "–"],
    ["Shortlist", d.selected.length ? d.selected.join(", ") : "none"]
  ].map(([k, v]) => `<div class="kpi"><small>${k}</small><b style="font-size:${String(v).length > 14 ? 14 : 20}px">${v}</b></div>`).join("");

  const head = ["#","Company","Sector","ROE %","ROCE %","P/E","D/E","Price ₹","RSI","Trend","MACD","Fund","Tech","Total","Status"];
  const tag = t => `<span class="badge ${t === "Bullish" ? "b-good" : t === "Bearish" ? "b-bad" : "b-warn"}">${t}</span>`;
  const src = r => r.fund_source === "files" ? "" : ` title="Fundamentals ${r.fund_source === "default" ? "defaulted" : "partly estimated"}: see Data Quality" style="cursor:help"`;
  $("rank_table").innerHTML = "<thead><tr>" + head.map(h => `<th>${h}</th>`).join("") + "</tr></thead><tbody>" +
    rows.map(r => `<tr class="${r.eligible ? "" : "out"}"><td>${r.rank}</td><td><b>${r.Company}</b>${r.fund_source === "files" ? "" : ` <span class="badge b-warn"${src(r)}>est.</span>`}</td><td>${r.sector}</td>
      <td>${fx(r.roe,1)}</td><td>${fx(r.roce,1)}</td><td>${fx(r.pe,1)}</td><td>${fx(r.de,2)}</td><td>${fx(r.price,2)}</td><td>${fx(r.rsi,1)}</td>
      <td>${tag(r.trend)}</td><td>${tag(r.macd)}</td><td>${fx(r.Fund_Score,1)}</td><td>${fx(r.Tech_Score,0)}</td><td><b>${fx(r.Total_Score,1)}</b></td>
      <td>${r.selected ? '<span class="badge b-acc">Shortlisted</span>' : r.eligible ? '<span class="badge">Eligible</span>' : '<span class="badge b-bad">Filtered out</span>'}</td></tr>`).join("") + "</tbody>";

  const names = rows.map(r => r.Company);
  plot("ch_scores", [
    { type: "bar", orientation: "h", name: "Fundamental", y: names, x: rows.map(r => r.Fund_Score * wf), marker: { color: "#2f6fdf" } },
    { type: "bar", orientation: "h", name: "Technical", y: names, x: rows.map(r => r.Tech_Score * (1 - wf)), marker: { color: "#e67e22" } }
  ], layout({ barmode: "stack", yaxis: { autorange: "reversed", gridcolor: css("--line") }, xaxis: { title: "Weighted score (max 100)", gridcolor: css("--line") }, margin: { l: 100, r: 20, t: 10, b: 55 } }));

  plot("ch_scatter", [{
    type: "scatter", mode: "markers+text", x: rows.map(r => r.Fund_Score), y: rows.map(r => r.Tech_Score), text: names, textposition: "top center",
    marker: { size: rows.map(r => 10 + r.Total_Score / 5), color: rows.map(r => r.selected ? "#2f6fdf" : r.eligible ? "#8aa0bd" : "#c9cfd8"), line: { width: 1, color: css("--card") } },
    hovertemplate: "%{text}<br>Fund %{x:.1f} · Tech %{y:.0f}<extra></extra>"
  }], layout({ xaxis: { title: "Fundamental score", range: [0, 105], gridcolor: css("--line") }, yaxis: { title: "Technical score", range: [-12, 112], gridcolor: css("--line") }, showlegend: false }));
}

function renderDQ() {
  const dq = state.meta.data_quality, head = ["Stock", "File", "ROE", "ROCE", "P/E", "D/E"];
  const cell = (c, k) => dq[c].sources[k] ? `<span class="b-good">${dq[c].sources[k]}</span>` : `<span class="b-warn">missing</span>`;
  $("dq_table").innerHTML = "<thead><tr>" + head.map(h => `<th>${h}</th>`).join("") + "</tr></thead><tbody>" +
    Object.keys(dq).map(c => `<tr><td><b>${c}</b></td><td>${dq[c].file || "<span class='b-bad'>not found</span>"}${dq[c].error ? " – " + dq[c].error : ""}</td>` +
      ["roe","roce","pe","de"].map(k => `<td>${cell(c, k)}</td>`).join("") + "</tr>").join("") + "</tbody>";
}

async function loadStock() {
  const sel = $("stock_sel"); if (!sel.value) return;
  try {
    const d = await api("/api/stock", { company: sel.value, years: $("stock_years").value });
    const g = css("--line");
    plot("ch_tech", [
      { x: d.dates, y: d.close, name: "Close", line: { color: css("--text"), width: 1.5 }, xaxis: "x", yaxis: "y" },
      { x: d.dates, y: d.sma50, name: "SMA 50", line: { color: "#2f6fdf", dash: "dash", width: 1.2 }, xaxis: "x", yaxis: "y" },
      { x: d.dates, y: d.sma200, name: "SMA 200", line: { color: "#d62728", dash: "dash", width: 1.2 }, xaxis: "x", yaxis: "y" },
      { x: d.dates, y: d.rsi, name: "RSI (14)", line: { color: "#9467bd", width: 1.2 }, xaxis: "x2", yaxis: "y2" },
      { x: d.dates, y: d.macd.map((m, i) => m - d.signal[i]), name: "Histogram", type: "bar", marker: { color: "rgba(140,150,165,.5)" }, xaxis: "x3", yaxis: "y3" },
      { x: d.dates, y: d.macd, name: "MACD", line: { color: "#2f6fdf", width: 1.2 }, xaxis: "x3", yaxis: "y3" },
      { x: d.dates, y: d.signal, name: "Signal", line: { color: "#e67e22", width: 1.2 }, xaxis: "x3", yaxis: "y3" }
    ], layout({
      title: { text: d.company + " – Technical Analysis", font: { size: 14 } }, margin: { l: 55, r: 20, t: 40, b: 30 },
      yaxis: { domain: [0.40, 1], title: "Price (₹)", gridcolor: g }, yaxis2: { domain: [0.21, 0.36], title: "RSI", range: [0, 100], gridcolor: g }, yaxis3: { domain: [0, 0.17], title: "MACD", gridcolor: g },
      xaxis: { anchor: "y", gridcolor: g }, xaxis2: { anchor: "y2", matches: "x", gridcolor: g }, xaxis3: { anchor: "y3", matches: "x", gridcolor: g },
      shapes: [30, 70].map(v => ({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y2", y0: v, y1: v, line: { color: v === 70 ? "#d62728" : "#1b9e77", dash: "dot", width: 1 } })),
      legend: { orientation: "h", y: -0.07 }
    }));
  } catch (e) { showError(e.message); }
}

/* ------------------------- tab 2: portfolio ------------------------- */
function renderPicks() {
  const box = $("picks"); box.innerHTML = "";
  state.meta.companies.forEach(c => {
    const lab = document.createElement("label"); lab.className = "pick";
    const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = state.picks.has(c.name);
    cb.addEventListener("change", () => { cb.checked ? state.picks.add(c.name) : state.picks.delete(c.name); state.manual = true; renderCustom(); loadPortfolio(); });
    lab.appendChild(cb); lab.appendChild(document.createTextNode(c.name + " · " + c.sector)); box.appendChild(lab);
  });
  $("pick_note").textContent = state.manual ? " Manual selection active." : " Following the screener shortlist.";
  renderCustom();
}

function renderCustom() {
  const picks = [...state.picks], box = $("custom_sliders");
  $("custom_box").style.display = $("scheme").value === "custom" ? "block" : "none";
  box.innerHTML = "";
  picks.forEach(c => {
    if (state.custom[c] === undefined) state.custom[c] = 50;
    const d = document.createElement("div"); d.className = "ctl";
    d.innerHTML = `<label>${c} <span>${state.custom[c]}</span></label><input type="range" min="0" max="100" step="1" value="${state.custom[c]}">`;
    const inp = d.querySelector("input"), sp = d.querySelector("span");
    inp.addEventListener("input", () => { state.custom[c] = +inp.value; sp.textContent = inp.value; loadPortfolioDebounced(); });
    box.appendChild(d);
  });
}

async function loadPortfolio() {
  const picks = [...state.picks];
  if (!picks.length) { showError("Select at least one stock for the portfolio."); return; }
  try {
    showError("");
    const scheme = $("scheme").value;
    const params = { companies: picks, scheme, w_fund: $("wfund").value, rf: $("rf").value, years: $("years").value, amount: $("amount").value || 100000, rebalance: $("rebalance").value };
    if (scheme === "custom") params.weights = picks.map(c => state.custom[c] ?? 0);
    renderPortfolio(await api("/api/portfolio", params));
  } catch (e) { showError(e.message); }
}
const loadPortfolioDebounced = debounce(loadPortfolio, 250);

function renderPortfolio(d) {
  const m = d.metrics, al = d.allocation, g = css("--line");
  const k = (label, val, c = "") => `<div class="kpi"><small>${label}</small><b class="${c}">${val}</b></div>`;
  $("kpis2").innerHTML = [
    k("Final value", "₹" + inr(m.final_value)), k("Total return", fx(m.total_return, 1) + "%", cls(m.total_return)),
    k("CAGR", fx(m.cagr, 1) + "%", cls(m.cagr)), k("Volatility (ann.)", fx(m.ann_vol, 1) + "%"),
    k("Sharpe ratio", fx(m.sharpe, 2), cls(m.sharpe)), k("Max drawdown", fx(m.max_drawdown, 1) + "%", "neg"),
    k("Basket return", fx(m.bench_total_return, 1) + "%", cls(m.bench_total_return)), k("Diversification ratio", fx(m.diversification_ratio, 2))
  ].join("");

  plot("ch_alloc", [{ type: "pie", hole: 0.55, labels: al.map(a => a.company), values: al.map(a => a.weight), marker: { colors: COLORS },
    textinfo: "label+percent", hovertemplate: "%{label}<br>%{value:.1f}%<extra></extra>", sort: false }],
    layout({ showlegend: false, margin: { l: 10, r: 10, t: 10, b: 10 } }));

  $("alloc_table").innerHTML = "<thead><tr><th>Stock</th><th>Sector</th><th>Weight</th><th>Amount ₹</th><th>Price ₹</th><th>Shares</th><th>Return p.a.</th><th>Vol p.a.</th></tr></thead><tbody>" +
    al.map(a => `<tr><td><b>${a.company}</b></td><td>${a.sector}</td><td>${fx(a.weight, 1)}%</td><td>${inr(a.amount)}</td><td>${fx(a.price, 2)}</td><td>${a.shares}</td><td class="${cls(a.ann_return)}">${fx(a.ann_return, 1)}%</td><td>${fx(a.ann_vol, 1)}%</td></tr>`).join("") + "</tbody>";

  plot("ch_growth", [
    { x: d.series.dates, y: d.series.portfolio, name: "Portfolio", line: { color: "#2f6fdf", width: 2 } },
    { x: d.series.dates, y: d.series.benchmark, name: "Equal-weight basket (all stocks)", line: { color: "#8aa0bd", width: 1.5, dash: "dot" } }
  ], layout({ yaxis: { title: "Value (₹)", gridcolor: g }, xaxis: { gridcolor: g } }));

  plot("ch_dd", [{ x: d.series.dates, y: d.series.drawdown, type: "scatter", fill: "tozeroy", line: { color: "#c0392b", width: 1 }, name: "Drawdown" }],
    layout({ yaxis: { title: "Drawdown (%)", gridcolor: g }, xaxis: { gridcolor: g }, showlegend: false }));

  plot("ch_corr", [{ type: "heatmap", z: d.corr.z, x: d.corr.labels, y: d.corr.labels, zmin: -1, zmax: 1, colorscale: "RdBu", reversescale: true,
    text: d.corr.z.map(r => r.map(v => v.toFixed(2))), texttemplate: "%{text}", hovertemplate: "%{x} / %{y}: %{z:.2f}<extra></extra>" }],
    layout({ margin: { l: 90, r: 10, t: 10, b: 80 }, yaxis: { autorange: "reversed" } }));

  plot("ch_risk", [
    { type: "scatter", mode: "markers+text", name: "Stocks", x: al.map(a => a.ann_vol), y: al.map(a => a.ann_return), text: al.map(a => a.company), textposition: "top center",
      marker: { size: al.map(a => 8 + a.weight / 2), color: "#8aa0bd" } },
    { type: "scatter", mode: "markers+text", name: "Portfolio", x: [m.ann_vol], y: [m.cagr], text: ["Portfolio"], textposition: "bottom center",
      marker: { size: 18, symbol: "star", color: "#2f6fdf" } }
  ], layout({ xaxis: { title: "Volatility (% p.a.)", gridcolor: g }, yaxis: { title: "Return (% p.a.)", gridcolor: g, zeroline: true } }));
}

/* ------------------------------ boot ------------------------------ */
async function init() {
  try {
    state.meta = await api("/api/meta");
    $("subtitle").textContent = `Fundamental + technical ranking, then portfolio construction · prices ${state.meta.price_range[0]} to ${state.meta.price_range[1]} · Educational tool, not investment advice.`;
    $("warnings").innerHTML = "";
    state.meta.warnings.forEach(w => { const d = document.createElement("div"); d.className = "alert"; d.textContent = "⚠ " + w; $("warnings").appendChild(d); });
    $("stock_sel").innerHTML = state.meta.companies.map(c => `<option>${c.name}</option>`).join("");
    renderDQ(); syncLabels();
    const refresh = debounce(() => { syncLabels(); loadScreener(); }, 250);
    ["roe","roce","pe","de","wfund","topn"].forEach(id => $(id).addEventListener("input", () => { syncLabels(); refresh(); }));
    ["trend","rsi"].forEach(id => $(id).addEventListener("change", refresh));
    $("stock_sel").addEventListener("change", loadStock); $("stock_years").addEventListener("change", loadStock);
    ["scheme","years","rebalance"].forEach(id => $(id).addEventListener("change", () => { renderCustom(); loadPortfolio(); }));
    $("amount").addEventListener("input", loadPortfolioDebounced);
    $("rf").addEventListener("input", () => { syncLabels(); loadPortfolioDebounced(); });
    $("reset_picks").addEventListener("click", () => { state.manual = false; state.picks = new Set(state.selected); renderPicks(); loadPortfolio(); });
    await loadScreener();
    if (!$("stock_sel").dataset.init && state.selected.length) { $("stock_sel").value = state.selected[0]; $("stock_sel").dataset.init = 1; loadStock(); }
  } catch (e) { showError(e.message); }
}
init();
</script>
</body>
</html>
"""
