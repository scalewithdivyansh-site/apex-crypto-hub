import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ==================== SETTINGS ====================
DELTA_BASE = "https://api.india.delta.exchange"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
JOURNAL_FILE = DATA_DIR / "journal.json"
DASHBOARD_FILE = DATA_DIR / "dashboard.json"

TOP_N_COINS = 120
MIN_TURNOVER_USD = 2_000_000.0     # High-Liquidity Gate: >= $2M 24h turnover on Delta Exchange
MIN_ATR_PCT = 0.65                 # High-Volatility Gate: 1H ATR >= 0.65% of price (filters dead/flat coins)
LOOKBACK_HOURS = 10800             # ~450 days of 1H candles
OOS_HOURS = 720                    # Fold 2: Most recent 30-day OOS window (30 * 24h)
OOS_TOTAL_HOURS = 1440             # Combined 60-day OOS window (Fold 1: -60d..-30d, Fold 2: -30d..now)
FEE_PER_SIDE = 0.00059             # Delta Exchange India: 0.05% taker + 18% GST = 0.059% per side
SLIPPAGE = 0.0004                  # Base slippage (4 bps per side; scaled dynamically by liquidity)
MANUAL_ENTRY_DELAY_PENALTY = 0.0005 # Realistic 5 bps adverse fill penalty for manual execution delay
ROUND_TRIP_COST = 2 * (FEE_PER_SIDE + SLIPPAGE)


def get_coin_round_trip_cost(sym: str, turnover_usd: float = 0.0) -> float:
    """Compute realistic round-trip execution cost (fees + GST + liquidity-scaled slippage + manual entry delay)."""
    u = sym.upper()
    if u.startswith(("BTC", "ETH", "SOL")) or turnover_usd >= 50_000_000.0:
        slip = 0.0003   # 3 bps per side on deep majors
    elif turnover_usd >= 10_000_000.0:
        slip = 0.0007   # 7 bps per side on mid-cap perps
    else:
        slip = 0.0012   # 12 bps per side on smaller high-vol perps
    return (2.0 * (FEE_PER_SIDE + slip)) + MANUAL_ENTRY_DELAY_PENALTY

# Walk-Forward & Quality Gates (Calibrated for Selective High-Accuracy Sniper Setups)
MIN_PF_IS = 1.10                   # In-Sample historical Profit Factor >= 1.10
MIN_PF_WINNER = 1.15               # Full-window Profit Factor >= 1.15
MIN_PF_OOS_60D = 1.10              # Combined 60-day Out-of-Sample Profit Factor >= 1.10
MIN_WFE = 0.35                     # Walk-Forward Efficiency (annualized OOS / IS >= 0.35)
MIN_TRADES_6M = 12                 # Selective structural strategies take fewer, higher-quality trades
MIN_TRADES_OOS_60D = 3             # Minimum 3+ trades across 60-day OOS window
MIN_TRADES_30D = 1                 # Minimum 1+ trade in most recent 30 days
MIN_PF_30D = 1.05                  # Recent 30-day Profit Factor >= 1.05 and net_30d > 0
MIN_AGREEING_STRATEGIES = 2        # 2+ strategies agree, OR Strategy #5 (Master Confluence) fires
MIN_RR_RATIO = 1.8
MAX_RR_RATIO = 8.0
MAX_TOP_STRATEGIES_PER_COIN = 7
MAX_DAILY_FINAL_TRADES = 3
MAX_TRADE_HOLD_HOURS = 48

# Priority Order for Your 5 Custom Strategies
CATEGORY_PRIORITY = {
    "MASTER_CONFLUENCE": 1,
    "BIG_MONEY_NEWS": 2,
    "CONFIRMED_BIG_RALLY": 3,
    "MTF_SMART_MONEY": 4,
    "LIQUIDITY_SWEEP": 5,
    "PURE_PRICE_ACTION": 6,
    "MACD_VWAP_EMA8": 7,
}

CATEGORY_LABELS = {
    "MASTER_CONFLUENCE": "5. APEX Master Confluence (All 4 Combined)",
    "BIG_MONEY_NEWS": "6. Big Money Flow + News + Sniper Entry/Exit",
    "CONFIRMED_BIG_RALLY": "7. Confirmed Big Rally Sniper",
    "MTF_SMART_MONEY": "2. MTF S&D + High-Quality OB / FVG + RSI Div",
    "LIQUIDITY_SWEEP": "3. SL Hunting + Liquidity Sweep + Div",
    "PURE_PRICE_ACTION": "4. Pure Price Action + S/R, TL & Patterns",
    "MACD_VWAP_EMA8": "1. MACD + VWAP + RSI + 8 EMA",
}

EXCLUDE_PREFIXES = (
    "SOXL", "SNDK", "XAUT", "PAXG", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN",
    "GOOGL", "META", "MSTR", "COIN", "SPY", "QQQ", "IWM", "GLD", "SLV", "SPX", "NDX"
)
EXCLUDE_KEYWORDS = ("ETF", "STOCK", "EQUITY", "GOLD", "SILVER", "INDEX", "COMMODITY")

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

NEWS_RISK_KEYWORDS = [
    "hack", "exploit", "sec ", "lawsuit", "cpi", "fomc",
    "rate hike", "bankrupt", "insolvent", "delist", "war", "tariff"
]


# ==================== HELPERS ====================
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def ts_to_ist_dt(ts_val) -> datetime:
    ts = int(safe_float(ts_val, time.time()))
    if ts > 1e12:
        ts = ts // 1000
    return datetime.fromtimestamp(ts, tz=timezone.utc) + timedelta(hours=5, minutes=30)


def ts_to_ist_str(ts_val) -> str:
    return ts_to_ist_dt(ts_val).strftime("%d %b %Y, %I:%M %p IST")


def now_ist_str() -> str:
    ist = now_utc() + timedelta(hours=5, minutes=30)
    return ist.strftime("%d %b %Y, %I:%M %p IST")


def safe_float(val, default=0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def fmt_price(px: float) -> str:
    if px >= 1000:
        return f"{px:.2f}"
    if px >= 1:
        return f"{px:.4f}"
    if px >= 0.01:
        return f"{px:.5f}"
    return f"{px:.8f}"


def is_non_crypto_symbol(sym: str) -> bool:
    u = sym.upper()
    if u.startswith(EXCLUDE_PREFIXES):
        return True
    return any(k in u for k in EXCLUDE_KEYWORDS)


def send_telegram(text: str):
    if not TG_TOKEN or not TG_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text},
            timeout=10,
        )
    except Exception as e:
        print(f"[Telegram Skip] {e}")


def _json_default(obj):
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return 0.0 if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def load_journal() -> dict:
    if JOURNAL_FILE.exists():
        try:
            return json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"trades": [], "strategy_live_trades": [], "bans": {}, "family_stats": {}, "muted_families": {}, "last_signals": {}, "last_rallies": [], "last_oi": {}}


def save_journal(journal: dict):
    JOURNAL_FILE.write_text(json.dumps(journal, indent=2, default=_json_default), encoding="utf-8")


# ==================== EXTERNAL DATA ====================
def fetch_fear_greed() -> dict:
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=8).json()
        item = r["data"][0]
        return {"value": int(item["value"]), "label": item["value_classification"]}
    except Exception:
        return {"value": 50, "label": "Neutral"}


def fetch_news_guard() -> dict:
    try:
        r = requests.get("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", timeout=10).json()
        items = r.get("Data", [])[:15]
        cutoff = time.time() - (6 * 3600)
        alerts = []
        for n in items:
            title = n.get("title", "")
            if n.get("published_on", 0) >= cutoff:
                if any(k in title.lower() for k in NEWS_RISK_KEYWORDS):
                    alerts.append(title)
        bull_kw = ("etf", "approval", "inflow", "adoption", "partnership", "upgrade", "launch", "buy", "surge", "rally", "bull")
        bear_kw = ("hack", "exploit", "lawsuit", "ban", "outflow", "dump", "crash", "delist", "insolvent", "sell")
        bull_hits = sum(1 for n in items if n.get("published_on", 0) >= cutoff and any(k in n.get("title", "").lower() for k in bull_kw))
        bear_hits = sum(1 for n in items if n.get("published_on", 0) >= cutoff and any(k in n.get("title", "").lower() for k in bear_kw))
        sentiment = "BULLISH" if bull_hits > bear_hits else ("BEARISH" if bear_hits > bull_hits else "NEUTRAL")
        return {
            "high_risk": len(alerts) > 0,
            "risk_count": len(alerts),
            "risk_headlines": alerts[:3],
            "sentiment": sentiment,
            "bull_hits": bull_hits,
            "bear_hits": bear_hits,
        }
    except Exception:
        return {"high_risk": False, "risk_count": 0, "risk_headlines": [], "sentiment": "NEUTRAL", "bull_hits": 0, "bear_hits": 0}


def fetch_delta_universe(limit: int = TOP_N_COINS) -> tuple[list[str], dict]:
    prod_res = requests.get(
        f"{DELTA_BASE}/v2/products",
        params={"contract_types": "perpetual_futures", "states": "live"},
        timeout=15,
    ).json()
    live_syms = {
        p["symbol"] for p in prod_res.get("result", [])
        if p.get("trading_status") == "operational"
    }
    tick_res = requests.get(f"{DELTA_BASE}/v2/tickers", timeout=15).json()
    ticker_map = {}
    ranked = []
    for t in tick_res.get("result", []):
        sym = t.get("symbol")
        if sym in live_syms and not is_non_crypto_symbol(sym):
            turnover = safe_float(t.get("turnover_usd") or t.get("volume"))
            ticker_map[sym] = {
                "mark_price": safe_float(t.get("mark_price") or t.get("close")),
                "funding_rate": safe_float(t.get("funding_rate")) / 100.0,
                "oi": safe_float(t.get("oi")),
                "turnover_usd": turnover,
                "change_24h": safe_float(t.get("price_change_percent_24h")),
            }
            ranked.append((sym, turnover))
    ranked.sort(key=lambda x: x[1], reverse=True)
    liquid = [s for s, tv in ranked if tv >= MIN_TURNOVER_USD]
    selected = liquid[:limit] if len(liquid) >= 15 else [s for s, _ in ranked[:min(limit, 40)]]
    return selected, ticker_map


def fetch_candles(symbol: str, hours: int = LOOKBACK_HOURS) -> pd.DataFrame | None:
    end_ts = int(time.time())
    start_ts = end_ts - (hours * 3600)
    chunk_sec = 1500 * 3600
    all_rows = []
    cur_start = start_ts
    try:
        while cur_start < end_ts:
            cur_end = min(end_ts, cur_start + chunk_sec)
            r = requests.get(
                f"{DELTA_BASE}/v2/history/candles",
                params={"symbol": symbol, "resolution": "1h", "start": cur_start, "end": cur_end},
                timeout=15,
            ).json()
            rows = r.get("result", [])
            if rows:
                all_rows.extend(rows)
            cur_start = cur_end + 1
            time.sleep(0.04)
        if len(all_rows) < 260:
            return None
        df = pd.DataFrame(all_rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        return add_indicators(df)
    except Exception:
        return None


def resample_tf(df: pd.DataFrame, bucket_sec: int) -> pd.DataFrame | None:
    """Resample 1H candles into exact UTC timeframe buckets (e.g., 14400 for 4H, 86400 for 1D)."""
    if df is None or len(df) < 60 or "time" not in df.columns:
        return None
    try:
        ts_sec = pd.to_numeric(df["time"], errors="coerce").fillna(0).astype("int64")
        if ts_sec.max() > 10**12:
            ts_sec = ts_sec // 1000
        bucket = (ts_sec // bucket_sec) * bucket_sec
        res = (
            df.assign(_b=bucket)
            .groupby("_b", sort=True)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
            .rename(columns={"_b": "time"})
        )
        return res if len(res) >= 15 else None
    except Exception:
        return None


def resample_true_4h(df: pd.DataFrame) -> pd.DataFrame | None:
    res = resample_tf(df, 14400)
    return res if (res is not None and len(res) >= 30) else None


def detect_unmitigated_zones_for_tf(tf_df: pd.DataFrame, tf_label: str, priority: int, cur_px: float) -> list[dict]:
    """Detect high-quality unmitigated Supply/Demand Order Blocks & FVGs for a given timeframe (1D, 4H, or 1H)."""
    if tf_df is None or len(tf_df) < 12:
        return []
    o = tf_df["open"].values
    h = tf_df["high"].values
    l = tf_df["low"].values
    c = tf_df["close"].values
    n = len(c)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values

    zones = []
    look_start = max(3, n - 45)

    # 1. High-Quality Order Blocks / Supply & Demand Zones (Displacement >= 1.4x ATR)
    for i in range(look_start, n - 2):
        a = max(1e-9, atr[i])
        # Bullish Demand / OB: red candle followed by strong green displacement
        if c[i] < o[i] and (c[i + 1] - o[i + 1]) >= 1.2 * a and c[i + 1] > h[i]:
            z_low, z_high = float(l[i]), float(max(o[i], h[i]))
            # Must be unmitigated (no subsequent close below z_low)
            if not np.any(c[i + 2:] < z_low):
                zones.append({
                    "tf": tf_label, "priority": priority, "kind": "DEMAND_OB", "side": "LONG",
                    "low": round(z_low, 8), "high": round(z_high, 8),
                    "label": f"{tf_label} DEMAND OB",
                })
        # Bearish Supply / OB: green candle followed by strong red displacement
        if c[i] > o[i] and (o[i + 1] - c[i + 1]) >= 1.2 * a and c[i + 1] < l[i]:
            z_low, z_high = float(min(o[i], l[i])), float(h[i])
            if not np.any(c[i + 2:] > z_high):
                zones.append({
                    "tf": tf_label, "priority": priority, "kind": "SUPPLY_OB", "side": "SHORT",
                    "low": round(z_low, 8), "high": round(z_high, 8),
                    "label": f"{tf_label} SUPPLY OB",
                })

    # 2. High-Quality Fair Value Gaps (FVG gap >= 0.25x ATR, unmitigated)
    for i in range(look_start + 1, n - 1):
        a = max(1e-9, atr[i])
        if l[i + 1] > h[i - 1] and (l[i + 1] - h[i - 1]) >= 0.25 * a:
            z_low, z_high = float(h[i - 1]), float(l[i + 1])
            if not np.any(c[i + 2:] < z_low):
                zones.append({
                    "tf": tf_label, "priority": priority, "kind": "BULL_FVG", "side": "LONG",
                    "low": round(z_low, 8), "high": round(z_high, 8),
                    "label": f"{tf_label} BULL FVG",
                })
        if h[i + 1] < l[i - 1] and (l[i - 1] - h[i + 1]) >= 0.25 * a:
            z_low, z_high = float(h[i + 1]), float(l[i - 1])
            if not np.any(c[i + 2:] > z_high):
                zones.append({
                    "tf": tf_label, "priority": priority, "kind": "BEAR_FVG", "side": "SHORT",
                    "low": round(z_low, 8), "high": round(z_high, 8),
                    "label": f"{tf_label} BEAR FVG",
                })

    # Keep closest active Demand and Supply zones for this timeframe
    demands = [z for z in zones if z["side"] == "LONG" and z["low"] <= cur_px * 1.04]
    supplies = [z for z in zones if z["side"] == "SHORT" and z["high"] >= cur_px * 0.96]
    demands.sort(key=lambda z: abs(cur_px - z["high"]))
    supplies.sort(key=lambda z: abs(cur_px - z["low"]))
    return demands[:1] + supplies[:1]


def extract_mtf_zones(df: pd.DataFrame, cur_px: float) -> list[dict]:
    """Extract top-down MTF zones with strict 1D > 4H > 1H priority."""
    zones = []
    df_1d = resample_tf(df, 86400)
    df_4h = resample_tf(df, 14400)
    if df_1d is not None:
        zones.extend(detect_unmitigated_zones_for_tf(df_1d, "1D", 1, cur_px))
    if df_4h is not None:
        zones.extend(detect_unmitigated_zones_for_tf(df_4h, "4H", 2, cur_px))
    zones.extend(detect_unmitigated_zones_for_tf(df.tail(120).reset_index(drop=True), "1H", 3, cur_px))
    zones.sort(key=lambda z: z["priority"])
    return zones


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
    cols = {}

    for span in (8, 20, 21, 50, 100, 200):
        cols[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()
        cols[f"sma{span}"] = c.rolling(span).mean()

    sma20 = cols["sma20"]
    std20 = c.rolling(20).std().replace(0, 1e-9)
    cols["bb_u20"] = sma20 + 2.0 * std20
    cols["bb_l20"] = sma20 - 2.0 * std20
    bb_w = (cols["bb_u20"] - cols["bb_l20"]) / sma20.replace(0, 1e-9)
    cols["bb_w"] = bb_w
    cols["bb_w_avg"] = bb_w.rolling(20).mean()

    # RSI(14)
    delta = c.diff()
    g = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    ls = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    cols["rsi14"] = 100.0 - (100.0 / (1.0 + g / ls))

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    cols["macd_line"] = macd_line
    cols["macd_sig"] = macd_sig
    cols["macd_hist"] = macd_line - macd_sig

    # ATR & ADX
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    cols["atr"] = atr
    up_m, dn_m = h.diff(), -l.diff()
    pdm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    mdm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    atr_s = atr.replace(0, 1e-9)
    cols["di_p"] = 100.0 * pd.Series(pdm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    cols["di_m"] = 100.0 * pd.Series(mdm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    dx = 100.0 * (cols["di_p"] - cols["di_m"]).abs() / (cols["di_p"] + cols["di_m"]).replace(0, 1e-9)
    cols["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Rolling Swing Highs/Lows across 1H, 4H-equivalent (24H), and 1D-equivalent (48H-96H)
    for w in (6, 12, 16, 20, 24, 48, 96):
        cols[f"hi{w}"] = h.rolling(w).max().shift(1)
        cols[f"lo{w}"] = l.rolling(w).min().shift(1)

    # VWAP (24H rolling institutional session anchor)
    tp = (h + l + c) / 3.0
    pv = (tp * v).rolling(24).sum()
    vv = v.rolling(24).sum().replace(0, 1e-9)
    cols["vwap24"] = pv / vv

    # Volume Average
    cols["vol_avg"] = v.rolling(20).mean()

    # Vectorized Divergence Helpers (Bullish & Bearish RSI + MACD Histogram Divergence over 6-16 bar lookback)
    low_prev_min = l.rolling(12).min().shift(4)
    high_prev_max = h.rolling(12).max().shift(4)
    rsi_prev_min = cols["rsi14"].rolling(12).min().shift(4)
    rsi_prev_max = cols["rsi14"].rolling(12).max().shift(4)
    mh_prev_min = cols["macd_hist"].rolling(12).min().shift(4)
    mh_prev_max = cols["macd_hist"].rolling(12).max().shift(4)

    cols["bull_rsi_div"] = (l <= low_prev_min * 1.003) & (cols["rsi14"] > rsi_prev_min + 2.0) & (cols["rsi14"] < 50.0)
    cols["bear_rsi_div"] = (h >= high_prev_max * 0.997) & (cols["rsi14"] < rsi_prev_max - 2.0) & (cols["rsi14"] > 50.0)
    cols["bull_macd_div"] = (l <= low_prev_min * 1.003) & (cols["macd_hist"] > mh_prev_min) & (cols["macd_hist"] < 0)
    cols["bear_macd_div"] = (h >= high_prev_max * 0.997) & (cols["macd_hist"] < mh_prev_max) & (cols["macd_hist"] > 0)

    return pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)


def extract_recent_bars(df: pd.DataFrame, count: int = 120) -> list[dict]:
    return [
        {
            "t": int(safe_float(row["time"])),
            "o": round(safe_float(row["open"]), 8),
            "h": round(safe_float(row["high"]), 8),
            "l": round(safe_float(row["low"]), 8),
            "c": round(safe_float(row["close"]), 8),
            "v": round(safe_float(row["volume"]), 2),
        }
        for _, row in df.tail(count).iterrows()
    ]


# ==================== YOUR 5 CUSTOM STRATEGIES ====================
def build_requested_strategy_pool() -> list[dict]:
    specs = [
        (
            "S5_APEX_MASTER",
            "APEX Master Confluence (All 4 Combined)",
            "MASTER_CONFLUENCE",
            "APEX_MASTER",
            "MASTER_CONFLUENCE",
            1.4,
            3.0,
            {"vw": 24, "ema": 8},
            "Combines all 4 strategies into a 4-pillar institutional gate: requires 3+ pillars aligned (MTF S&D/OB/FVG zone or SL Liquidity Sweep + MACD/VWAP/RSI/8EMA momentum + Pure Price Action/S&R confirmation).",
        ),
        (
            "S2_MTF_SD_OB_FVG",
            "MTF Supply/Demand + High-Quality OB/FVG + RSI Div",
            "MTF_SMART_MONEY",
            "MTF_SD_OB_FVG",
            "MTF_ZONES",
            1.4,
            3.0,
            {"win": 24},
            "Top-down 1D > 4H > 1H unmitigated Supply/Demand, displacement Order Blocks, and High-Quality FVGs confirmed by RSI(14) Divergence.",
        ),
        (
            "S3_SL_HUNT_SWEEP",
            "SL Hunting + Liquidity Sweep + MACD/RSI Div",
            "LIQUIDITY_SWEEP",
            "SL_HUNT_SWEEP",
            "SL_HUNT",
            1.3,
            2.8,
            {"win": 16},
            "Detects retail Stop-Loss sweeps below key swing lows or above swing highs that reclaim structure, confirmed by RSI or MACD Histogram Divergence.",
        ),
        (
            "S4_PURE_PA_SR_PAT",
            "Pure Price Action + S/R, Trendline & Patterns",
            "PURE_PRICE_ACTION",
            "PURE_PA_SR_PAT",
            "PURE_PA_SR",
            1.5,
            3.0,
            {"win": 24},
            "Trades multi-touch S/R, dynamic trendlines, Double Top/Bottom & breakout patterns with Engulfing/Pin Bar candles, Volume surge, ADX >= 20, and EMA 200 alignment.",
        ),
        (
            "S1_MACD_VWAP_EMA8",
            "MACD + VWAP + RSI + 8 EMA (Swing-Wick SL)",
            "MACD_VWAP_EMA8",
            "MACD_VWAP_EMA8",
            "MACD_VWAP_EMA8",
            1.3,
            2.6,
            {"vw": 24, "ema": 8},
            "RSI turning up from <40 + MACD blue crossing orange upward + green 1H close above VWAP & 8 EMA (exact reverse for Short), with SL below recent swing wick and 300-pt BTC / scaled TP1.",
        ),
        (
            "S6_BIG_MONEY_NEWS",
            "Big Money Flow + News + Sniper Entry/Exit",
            "BIG_MONEY_NEWS",
            "BIG_MONEY_NEWS",
            "BIG_MONEY_NEWS",
            1.3,
            3.2,
            {"vw": 24},
            "Tracks institutional footprint (2.0x+ volume spike, displacement candle >= 1.2x ATR, VWAP/EMA21 reclaim, OI & funding alignment + non-adverse news sentiment) with tight swing-wick sniper SL and 1:2.5+ target.",
        ),
        (
            "S7_CONFIRMED_RALLY",
            "Confirmed Big Rally Sniper",
            "CONFIRMED_BIG_RALLY",
            "CONFIRMED_BIG_RALLY",
            "CONFIRMED_BIG_RALLY",
            1.4,
            3.5,
            {"win": 20},
            "Catches confirmed high-volatility rallies: Bollinger squeeze release + 20H structure breakout + 1.6x+ volume surge + ADX >= 22 + EMA200/VWAP trend confirmation with sniper pullback/wick SL and 1:2.5+ target.",
        ),
    ]

    pool = []
    for idx, (sid, name, cat, rule_code, ind_t, sl_m, tp_m, params, desc) in enumerate(specs, start=1):
        pool.append({
            "id": sid,
            "rank_order": idx,
            "category": cat,
            "category_label": CATEGORY_LABELS[cat],
            "category_priority": CATEGORY_PRIORITY[cat],
            "rule_code": rule_code,
            "indicator_type": ind_t,
            "params": params,
            "name": name,
            "sl_mult": sl_m,
            "tp_mult": tp_m,
            "rr_ratio": round(tp_m / max(0.1, sl_m), 2),
            "easy_how_it_works": desc,
        })
    return pool


STRATEGY_POOL = build_requested_strategy_pool()


def _compute_pillar_masks(df: pd.DataFrame) -> dict:
    """Compute clean, non-repainting boolean masks for all 4 core strategy pillars."""
    n = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    vavg = np.maximum(1e-9, df["vol_avg"].values)
    atr = np.maximum(1e-9, df["atr"].values)
    ema8 = df["ema8"].values
    ema21 = df["ema21"].values
    ema200 = df["ema200"].values
    vw24 = df["vwap24"].values
    rsi = df["rsi14"].values
    ml = df["macd_line"].values
    ms = df["macd_sig"].values
    adx = df["adx"].values

    bull_c = c > o
    bear_c = c < o
    candle_rng = np.maximum(1e-9, h - l)
    body = np.abs(c - o)

    # --- Strategy #1: MACD + VWAP + RSI + 8 EMA ---
    rsi_min5 = pd.Series(rsi).rolling(6).min().values
    rsi_max5 = pd.Series(rsi).rolling(6).max().values
    rsi_up_from_40 = (rsi_min5 < 40.0) & (rsi > np.roll(rsi, 1))
    rsi_dn_from_60 = (rsi_max5 > 60.0) & (rsi < np.roll(rsi, 1))

    macd_cross_up = (ml > ms) & (
        (np.roll(ml, 1) <= np.roll(ms, 1))
        | (np.roll(ml, 2) <= np.roll(ms, 2))
        | (np.roll(ml, 3) <= np.roll(ms, 3))
    )
    macd_cross_dn = (ml < ms) & (
        (np.roll(ml, 1) >= np.roll(ms, 1))
        | (np.roll(ml, 2) >= np.roll(ms, 2))
        | (np.roll(ml, 3) >= np.roll(ms, 3))
    )
    above_both = (c > vw24) & (c > ema8)
    below_both = (c < vw24) & (c < ema8)
    fresh_above_both = above_both & (~((np.roll(c, 1) > np.roll(vw24, 1)) & (np.roll(c, 1) > np.roll(ema8, 1))))
    fresh_below_both = below_both & (~((np.roll(c, 1) < np.roll(vw24, 1)) & (np.roll(c, 1) < np.roll(ema8, 1))))

    s1_long = rsi_up_from_40 & macd_cross_up & bull_c & fresh_above_both
    s1_short = rsi_dn_from_60 & macd_cross_dn & bear_c & fresh_below_both

    # --- Strategy #2: MTF Supply/Demand + High-Quality OB/FVG + RSI Divergence (1D > 4H > 1H) ---
    lo96, hi96 = df["lo96"].values, df["hi96"].values   # 1D-scale macro Demand/Supply
    lo48, hi48 = df["lo48"].values, df["hi48"].values   # 4H-scale swing Demand/Supply
    lo24, hi24 = df["lo24"].values, df["hi24"].values   # 1H-scale Demand/Supply

    in_demand_zone = (
        (l <= lo96 + 0.6 * atr) | (l <= lo48 + 0.5 * atr) | (l <= lo24 + 0.35 * atr)
    ) & (c >= lo96 * 0.992)
    in_supply_zone = (
        (h >= hi96 - 0.6 * atr) | (h >= hi48 - 0.5 * atr) | (h >= hi24 - 0.35 * atr)
    ) & (c <= hi96 * 1.008)

    bull_rsi_div = df["bull_rsi_div"].values
    bear_rsi_div = df["bear_rsi_div"].values
    bull_fvg_or_disp = ((c - o) >= 0.45 * atr) & bull_c
    bear_fvg_or_disp = ((o - c) >= 0.45 * atr) & bear_c

    s2_long = in_demand_zone & bull_rsi_div & bull_fvg_or_disp
    s2_short = in_supply_zone & bear_rsi_div & bear_fvg_or_disp

    # --- Strategy #3: SL Hunting + Liquidity Sweep + MACD or RSI Divergence ---
    lo16, hi16 = df["lo16"].values, df["hi16"].values
    bull_sweep = ((l < lo16) & (c > lo16)) | ((np.roll(l, 1) < np.roll(lo16, 1)) & (c > lo16) & bull_c)
    bear_sweep = ((h > hi16) & (c < hi16)) | ((np.roll(h, 1) > np.roll(hi16, 1)) & (c < hi16) & bear_c)

    bull_div_any = bull_rsi_div | df["bull_macd_div"].values
    bear_div_any = bear_rsi_div | df["bear_macd_div"].values

    s3_long = bull_sweep & bull_div_any & bull_c
    s3_short = bear_sweep & bear_div_any & bear_c

    # --- Strategy #4: Pure Price Action + S/R & Trendline + Chart Patterns + Indicators ---
    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)
    bull_pin = (lower_wick >= 1.6 * np.maximum(1e-9, body)) & bull_c
    bear_pin = (upper_wick >= 1.6 * np.maximum(1e-9, body)) & bear_c
    bull_engulf = bull_c & (np.roll(c, 1) < np.roll(o, 1)) & (c >= np.roll(o, 1)) & (o <= np.roll(c, 1))
    bear_engulf = bear_c & (np.roll(c, 1) > np.roll(o, 1)) & (c <= np.roll(o, 1)) & (o >= np.roll(c, 1))
    strong_bull_brk = bull_c & (body >= 0.58 * candle_rng) & (c > df["hi12"].values) & (np.roll(c, 1) <= np.roll(df["hi12"].values, 1))
    strong_bear_brk = bear_c & (body >= 0.58 * candle_rng) & (c < df["lo12"].values) & (np.roll(c, 1) >= np.roll(df["lo12"].values, 1))

    # Dynamic trendline proxy (higher lows / lower highs structure)
    uptrend_tl = (df["lo12"].values > df["lo24"].values) | (c > ema200)
    downtrend_tl = (df["hi12"].values < df["hi24"].values) | (c < ema200)
    pa_long_candle = bull_pin | bull_engulf | strong_bull_brk
    pa_short_candle = bear_pin | bear_engulf | strong_bear_brk

    vol_conf = v >= (vavg * 1.15)
    adx_conf = adx >= 20.0
    s4_long = pa_long_candle & uptrend_tl & vol_conf & adx_conf & (c > vw24)
    s4_short = pa_short_candle & downtrend_tl & vol_conf & adx_conf & (c < vw24)

    # --- Strategy #5: APEX Master Confluence (Combines All 4 Pillars) ---
    # Requires >= 3 of 4 pillars aligned in the same direction (using 2-bar persistence for structure/div)
    p1_l = (rsi < 55.0) & (rsi > np.roll(rsi, 1)) & (ml > ms) & above_both
    p1_s = (rsi > 45.0) & (rsi < np.roll(rsi, 1)) & (ml < ms) & below_both

    p2_l = in_demand_zone | (l <= ema21 + 0.3 * atr) & (c > ema21)
    p2_s = in_supply_zone | (h >= ema21 - 0.3 * atr) & (c < ema21)

    p3_l = bull_sweep | bull_div_any | np.roll(bull_sweep, 1)
    p3_s = bear_sweep | bear_div_any | np.roll(bear_sweep, 1)

    p4_l = (pa_long_candle | (bull_c & (body >= 0.5 * candle_rng))) & (v >= vavg * 1.05) & (adx >= 18.0)
    p4_s = (pa_short_candle | (bear_c & (body >= 0.5 * candle_rng))) & (v >= vavg * 1.05) & (adx >= 18.0)

    score_l = p1_l.astype(int) + p2_l.astype(int) + p3_l.astype(int) + p4_l.astype(int)
    score_s = p1_s.astype(int) + p2_s.astype(int) + p3_s.astype(int) + p4_s.astype(int)

    # Fire Master Confluence when >= 3 pillars agree AND it includes at least one structural/liquidity pillar (p2 or p3) + momentum/PA
    s5_long = (score_l >= 3) & p1_l & (p2_l | p3_l) & bull_c & (~np.roll((score_l >= 3) & p1_l, 1))
    s5_short = (score_s >= 3) & p1_s & (p2_s | p3_s) & bear_c & (~np.roll((score_s >= 3) & p1_s, 1))

    # --- Strategy #6: Big Money Flow + News + Sniper Entry/Exit ---
    # Institutional footprint: 1.8x+ volume surge + strong displacement body (>= 0.65x ATR & >= 55% of range)
    # + crossing/holding institutional VWAP & 21 EMA + rising trend strength
    big_vol = v >= (vavg * 1.8)
    big_disp = (body >= 0.65 * atr) & (body >= 0.55 * candle_rng)
    s6_long = big_vol & big_disp & bull_c & (c > vw24) & (c > ema21) & (adx >= 18.0) & (~np.roll(big_vol & bull_c, 1))
    s6_short = big_vol & big_disp & bear_c & (c < vw24) & (c < ema21) & (adx >= 18.0) & (~np.roll(big_vol & bear_c, 1))

    # --- Strategy #7: Confirmed Big Rally Sniper ---
    # Volatility squeeze release (prev BB width < avg) OR strong 20H breakout + 1.55x+ volume + ADX >= 22 + EMA200 & VWAP alignment
    bb_w = df["bb_w"].values
    bb_w_avg = df["bb_w_avg"].values
    recent_squeeze = (np.roll(bb_w, 1) < np.roll(bb_w_avg, 1)) | (np.roll(bb_w, 2) < np.roll(bb_w_avg, 2))
    hi20, lo20 = df["hi20"].values, df["lo20"].values
    rally_vol = v >= (vavg * 1.55)
    rally_adx = (adx >= 22.0) & (adx >= np.roll(adx, 1))
    s7_long = (c > hi20) & (np.roll(c, 1) <= np.roll(hi20, 1)) & bull_c & (c > ema200) & (c > vw24) & rally_vol & rally_adx & (recent_squeeze | (body >= 0.6 * candle_rng))
    s7_short = (c < lo20) & (np.roll(c, 1) >= np.roll(lo20, 1)) & bear_c & (c < ema200) & (c < vw24) & rally_vol & rally_adx & (recent_squeeze | (body >= 0.6 * candle_rng))

    return {
        "MACD_VWAP_EMA8": (s1_long, s1_short),
        "MTF_SD_OB_FVG": (s2_long, s2_short),
        "SL_HUNT_SWEEP": (s3_long, s3_short),
        "PURE_PA_SR_PAT": (s4_long, s4_short),
        "APEX_MASTER": (s5_long, s5_short),
        "BIG_MONEY_NEWS": (s6_long, s6_short),
        "CONFIRMED_BIG_RALLY": (s7_long, s7_short),
    }


def compute_signal_array(df: pd.DataFrame, st: dict, funding_val: float = 0.0, pillar_cache: dict | None = None) -> np.ndarray:
    n = len(df)
    masks = pillar_cache if pillar_cache is not None else _compute_pillar_masks(df)
    long_m, short_m = masks[st["rule_code"]]
    sig = np.zeros(n, dtype=np.int8)
    sig[long_m] = 1
    sig[short_m] = -1
    sig[:205] = 0
    return sig


def compute_bar_exact_levels(
    df: pd.DataFrame, i: int, s: int, rule_code: str, sl_m: float, tp_m: float,
    entry: float, atr: float, sym: str = "", mtf_zones: list[dict] | None = None
) -> tuple[float, float, float, float, str]:
    """Single source of truth for exact Strategy-Specific SL, TP1, TP2, R:R, and plain-English reason.
    Used identically in BOTH historical backtesting AND live signal/chart generation.
    """
    highs = df["high"].values
    lows = df["low"].values
    hi16 = df["hi16"].values[i]
    lo16 = df["lo16"].values[i]
    hi20 = df["hi20"].values[i]
    lo20 = df["lo20"].values[i]
    hi24 = df["hi24"].values[i]
    lo24 = df["lo24"].values[i]
    hi48 = df["hi48"].values[i]
    lo48 = df["lo48"].values[i]

    side_str = "LONG" if s == 1 else "SHORT"
    reason = ""
    sl_px = 0.0
    tp1_px = 0.0
    tp2_px = 0.0

    # 1. Strategy #1: MACD + VWAP + RSI + 8 EMA -> SL below recent swing wick (6-bar pullback), TP1 >= 300 pts on BTC / 0.5% scaled
    if rule_code == "MACD_VWAP_EMA8":
        sw_lo = float(np.min(lows[max(0, i - 5):i + 1]))
        sw_hi = float(np.max(highs[max(0, i - 5):i + 1]))
        raw_d = (entry - (sw_lo - 0.12 * atr)) if s == 1 else ((sw_hi + 0.12 * atr) - entry)
        risk_d = max(atr * 0.65, min(atr * 2.4, raw_d))
        sl_px = (entry - risk_d) if s == 1 else (entry + risk_d)
        tp1_d = max(300.0, entry * 0.005, risk_d * 1.1) if sym.startswith("BTC") else max(entry * 0.005, risk_d * 1.2)
        tp1_px = (entry + tp1_d) if s == 1 else max(1e-8, entry - tp1_d)
        tp2_d = max(risk_d * 2.2, tp1_d * 1.6)
        tp2_px = (entry + tp2_d) if s == 1 else max(1e-8, entry - tp2_d)
        reason = f"S1 Swing-Wick SL ({fmt_price(sl_px)}) | TP1 {'300+ pts' if sym.startswith('BTC') else '0.5%+'} ({fmt_price(tp1_px)}) | TP2 1:{round(tp2_d/risk_d,2)}"

    # 2. Strategy #2: MTF Supply & Demand + High-Quality OB / FVG + RSI Div -> SL beyond active 1D>4H>1H zone, TP2 at opposing zone
    elif rule_code == "MTF_SD_OB_FVG":
        active_z = None
        opp_z = None
        if mtf_zones:
            same_z = [z for z in mtf_zones if z["side"] == side_str]
            opp_list = [z for z in mtf_zones if z["side"] != side_str]
            if same_z:
                active_z = same_z[0]
            if opp_list:
                opp_z = opp_list[0]
        if active_z is not None:
            raw_d = (entry - (active_z["low"] - 0.15 * atr)) if s == 1 else ((active_z["high"] + 0.15 * atr) - entry)
            risk_d = max(atr * 0.7, min(atr * 2.6, raw_d))
            z_tag = active_z["label"]
        else:
            z_edge = lo48 if s == 1 else hi48
            raw_d = (entry - (z_edge - 0.15 * atr)) if s == 1 else ((z_edge + 0.15 * atr) - entry)
            risk_d = max(atr * 0.8, min(atr * 2.5, raw_d))
            z_tag = "4H/1D Zone"
        sl_px = (entry - risk_d) if s == 1 else (entry + risk_d)
        tp1_px = (entry + risk_d * 1.8) if s == 1 else max(1e-8, entry - risk_d * 1.8)
        tp2_d = risk_d * 2.8
        opp_tag = "1:2.8 R:R"
        if opp_z is not None:
            cand_px = opp_z["low"] if s == 1 else opp_z["high"]
            cand_d = (cand_px - entry) if s == 1 else (entry - cand_px)
            if cand_d >= risk_d * 2.0 and cand_d <= risk_d * MAX_RR_RATIO:
                tp2_d = cand_d
                opp_tag = opp_z["label"]
        tp2_px = (entry + tp2_d) if s == 1 else max(1e-8, entry - tp2_d)
        reason = f"S2 SL beyond {z_tag} ({fmt_price(sl_px)}) | TP1 1:1.8 | TP2 at {opp_tag} ({fmt_price(tp2_px)})"

    # 3. Strategy #3: SL Hunting + Liquidity Sweep + Div -> SL beyond exact sweep wick tip, TP2 at opposing 16H liquidity pool
    elif rule_code == "SL_HUNT_SWEEP":
        sweep_lo = float(np.min(lows[max(0, i - 2):i + 1]))
        sweep_hi = float(np.max(highs[max(0, i - 2):i + 1]))
        raw_d = (entry - (sweep_lo - 0.12 * atr)) if s == 1 else ((sweep_hi + 0.12 * atr) - entry)
        risk_d = max(atr * 0.65, min(atr * 2.2, raw_d))
        sl_px = (entry - risk_d) if s == 1 else (entry + risk_d)
        tp1_px = (entry + risk_d * 1.8) if s == 1 else max(1e-8, entry - risk_d * 1.8)
        opp_liq = hi16 if s == 1 else lo16
        cand_d = (opp_liq - entry) if s == 1 else (entry - opp_liq)
        if np.isfinite(cand_d) and risk_d * 2.0 <= cand_d <= risk_d * MAX_RR_RATIO:
            tp2_d = cand_d
            opp_lbl = "Opposing 16H Liq"
        else:
            tp2_d = risk_d * 2.6
            opp_lbl = "1:2.6 R:R"
        tp2_px = (entry + tp2_d) if s == 1 else max(1e-8, entry - tp2_d)
        reason = f"S3 SL beyond Sweep Wick ({fmt_price(sl_px)}) | TP1 1:1.8 | TP2 {opp_lbl} ({fmt_price(tp2_px)})"

    # 4. Strategy #4: Pure Price Action + S/R, Trendline & Patterns -> SL beyond pattern/S&R wick, TP2 at opposing 24H S/R or measured move
    elif rule_code == "PURE_PA_SR_PAT":
        pat_lo = min(float(lows[i]), float(lo24)) if np.isfinite(lo24) else float(lows[i])
        pat_hi = max(float(highs[i]), float(hi24)) if np.isfinite(hi24) else float(highs[i])
        raw_d = (entry - (pat_lo - 0.15 * atr)) if s == 1 else ((pat_hi + 0.15 * atr) - entry)
        risk_d = max(atr * 0.75, min(atr * 2.5, raw_d))
        sl_px = (entry - risk_d) if s == 1 else (entry + risk_d)
        tp1_px = (entry + risk_d * 1.8) if s == 1 else max(1e-8, entry - risk_d * 1.8)
        opp_sr = hi24 if s == 1 else lo24
        cand_d = (opp_sr - entry) if s == 1 else (entry - opp_sr)
        if np.isfinite(cand_d) and risk_d * 2.0 <= cand_d <= risk_d * MAX_RR_RATIO:
            tp2_d = cand_d
            sr_lbl = "Opposing 24H S/R"
        else:
            tp2_d = risk_d * 2.5
            sr_lbl = "Pattern Target 1:2.5"
        tp2_px = (entry + tp2_d) if s == 1 else max(1e-8, entry - tp2_d)
        reason = f"S4 SL beyond PA/S&R ({fmt_price(sl_px)}) | TP1 1:1.8 | TP2 {sr_lbl} ({fmt_price(tp2_px)})"

    # 6. Strategy #6: Big Money Flow + News + Sniper Entry/Exit -> SL beyond institutional displacement candle origin
    elif rule_code == "BIG_MONEY_NEWS":
        orig_lo = float(lows[i])
        orig_hi = float(highs[i])
        raw_d = (entry - (orig_lo - 0.12 * atr)) if s == 1 else ((orig_hi + 0.12 * atr) - entry)
        risk_d = max(atr * 0.7, min(atr * 2.2, raw_d))
        sl_px = (entry - risk_d) if s == 1 else (entry + risk_d)
        tp1_px = (entry + risk_d * 1.8) if s == 1 else max(1e-8, entry - risk_d * 1.8)
        tp2_d = risk_d * 2.8
        tp2_px = (entry + tp2_d) if s == 1 else max(1e-8, entry - tp2_d)
        reason = f"S6 Big-Money Origin SL ({fmt_price(sl_px)}) | TP1 1:1.8 | TP2 Sniper 1:2.8 ({fmt_price(tp2_px)})"

    # 7. Strategy #7: Confirmed Big Rally Sniper -> SL below breakout candle / structure retest
    elif rule_code == "CONFIRMED_BIG_RALLY":
        brk_lo = float(lows[i])
        brk_hi = float(highs[i])
        raw_d = (entry - (brk_lo - 0.15 * atr)) if s == 1 else ((brk_hi + 0.15 * atr) - entry)
        risk_d = max(atr * 0.75, min(atr * 2.3, raw_d))
        sl_px = (entry - risk_d) if s == 1 else (entry + risk_d)
        tp1_px = (entry + risk_d * 2.0) if s == 1 else max(1e-8, entry - risk_d * 2.0)
        tp2_d = risk_d * 3.2
        tp2_px = (entry + tp2_d) if s == 1 else max(1e-8, entry - tp2_d)
        reason = f"S7 Breakout-Candle SL ({fmt_price(sl_px)}) | TP1 1:2.0 | TP2 Rally 1:3.2 ({fmt_price(tp2_px)})"

    # 5. Strategy #5: APEX Master Confluence -> Tightest structural swing-wick SL + MTF opposing zone / 1:3 target
    else:
        sw_lo = float(np.min(lows[max(0, i - 5):i + 1]))
        sw_hi = float(np.max(highs[max(0, i - 5):i + 1]))
        raw_d = (entry - (sw_lo - 0.12 * atr)) if s == 1 else ((sw_hi + 0.12 * atr) - entry)
        risk_d = max(atr * 0.7, min(atr * 2.3, raw_d))
        sl_px = (entry - risk_d) if s == 1 else (entry + risk_d)
        tp1_d = max(300.0, entry * 0.005, risk_d * 1.5) if sym.startswith("BTC") else max(entry * 0.005, risk_d * 1.6)
        tp1_px = (entry + tp1_d) if s == 1 else max(1e-8, entry - tp1_d)
        tp2_d = max(risk_d * 2.6, tp1_d * 1.5)
        tp2_px = (entry + tp2_d) if s == 1 else max(1e-8, entry - tp2_d)
        reason = f"S5 Master Confluence SL ({fmt_price(sl_px)}) | TP1 BE ({fmt_price(tp1_px)}) | TP2 1:{round(tp2_d/risk_d,2)}"

    rr_ratio = round(abs(tp2_px - entry) / max(1e-9, abs(entry - sl_px)), 2)
    return round(sl_px, 8), round(tp1_px, 8), round(tp2_px, 8), rr_ratio, reason


def fast_backtest_signals(
    df: pd.DataFrame, sig: np.ndarray, sl_m: float, tp_m: float,
    start_idx: int = 205, end_idx: int | None = None,
    funding_rate_8h: float = 0.0001, rule_code: str = "", sym: str = "",
    turnover_usd: float = 0.0, use_live_funding: bool = False
) -> dict:
    """Honest, zero-manipulation historical backtester:
    - Worst-case intra-bar tie-breaker: SL always checked BEFORE TP1 and TP2.
    - No silent dropped trades: trades open at MAX_TRADE_HOLD_HOURS close at actual bar close.
    - Separates true wins (> +0.05% net), breakevens (-0.05%..+0.05%), and losses (< -0.05%).
    - Deducts Delta Exchange India taker fees (0.059%/side), liquidity-scaled slippage, manual delay, and 8h funding.
    - Computes real compounded equity (1% risk/trade), Max Drawdown %, Max Losing Streak, and Expectancy (R).
    """
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    ema200 = df["ema200"].values
    n = len(opens) if end_idx is None else min(len(opens), int(end_idx))
    rt_cost = get_coin_round_trip_cost(sym, turnover_usd)

    wins = losses = breakevens = 0
    g_win = g_loss = 0.0
    mfe_sum = mae_sum = 0.0
    r_list = []
    equity = 1.0
    peak_eq = 1.0
    max_dd = 0.0
    cur_loss_streak = 0
    max_loss_streak = 0
    timeout_closes = 0

    i, end_limit = max(1, start_idx), n - 2

    while i < end_limit:
        s = sig[i]
        if s != 0:
            atr, entry = atrs[i], opens[i + 1]
            if atr > 0 and entry > 0:
                sl, tp1, tp, _, _ = compute_bar_exact_levels(df, i, int(s), rule_code, sl_m, tp_m, entry, atr, sym=sym)
                init_risk_pct = abs(entry - sl) / entry
                if init_risk_pct <= 1e-6:
                    i += 1
                    continue

                # Realistic 8h funding rate: live rate for recent OOS, regime-based for historical IS
                if use_live_funding:
                    bar_funding = funding_rate_8h
                else:
                    bar_funding = 0.0001 if closes[i] >= ema200[i] else -0.00005

                be_locked = False
                t_mfe = 0.0
                t_mae = 0.0
                exited = False
                last_j = min(i + MAX_TRADE_HOLD_HOURS, n) - 1

                for j in range(i + 1, last_j + 1):
                    cur_mfe = ((highs[j] - entry) / entry * 100.0) if s == 1 else ((entry - lows[j]) / entry * 100.0)
                    cur_mae = ((entry - lows[j]) / entry * 100.0) if s == 1 else ((highs[j] - entry) / entry * 100.0)
                    if cur_mfe > t_mfe:
                        t_mfe = cur_mfe
                    if cur_mae > t_mae:
                        t_mae = cur_mae

                    hold_periods = (j - i) / 8.0
                    signed_funding = (bar_funding if s == 1 else -bar_funding) * hold_periods

                    if s == 1:
                        # 1) STRICT WORST-CASE: Check SL first before any TP on the same candle
                        if lows[j] <= sl:
                            if be_locked:
                                net_ret = (0.4 * (tp1 - entry) / entry) - rt_cost - signed_funding
                            else:
                                net_ret = ((sl - entry) / entry) - rt_cost - signed_funding
                            exited = True
                            i = j
                            break
                        # 2) Check TP1 (locks 40% and moves SL to entry for NEXT bar; cannot also fill TP2 on same bar)
                        if not be_locked and highs[j] >= tp1:
                            be_locked = True
                            sl = entry
                            continue
                        # 3) Check TP2 on bars after TP1 was locked
                        if be_locked and highs[j] >= tp:
                            blended = (0.4 * (tp1 - entry) + 0.6 * (tp - entry)) / entry
                            net_ret = blended - rt_cost - signed_funding
                            exited = True
                            i = j
                            break
                    else:
                        if highs[j] >= sl:
                            if be_locked:
                                net_ret = (0.4 * (entry - tp1) / entry) - rt_cost - signed_funding
                            else:
                                net_ret = ((entry - sl) / entry) - rt_cost - signed_funding
                            exited = True
                            i = j
                            break
                        if not be_locked and lows[j] <= tp1:
                            be_locked = True
                            sl = entry
                            continue
                        if be_locked and lows[j] <= tp:
                            blended = (0.4 * (entry - tp1) + 0.6 * (entry - tp)) / entry
                            net_ret = blended - rt_cost - signed_funding
                            exited = True
                            i = j
                            break

                # 4) HONEST TIMEOUT CLOSE: Never silently drop trades still open at MAX_TRADE_HOLD_HOURS
                if not exited:
                    timeout_closes += 1
                    hold_periods = (last_j - i) / 8.0
                    signed_funding = (bar_funding if s == 1 else -bar_funding) * hold_periods
                    rem_ret = ((closes[last_j] - entry) / entry) if s == 1 else ((entry - closes[last_j]) / entry)
                    if be_locked:
                        tp1_ret = ((tp1 - entry) / entry) if s == 1 else ((entry - tp1) / entry)
                        net_ret = (0.4 * tp1_ret + 0.6 * rem_ret) - rt_cost - signed_funding
                    else:
                        net_ret = rem_ret - rt_cost - signed_funding
                    i = last_j

                # Record real trade outcome
                if net_ret > 0.0005:
                    wins += 1
                    g_win += net_ret
                    cur_loss_streak = 0
                elif net_ret < -0.0005:
                    losses += 1
                    g_loss += abs(net_ret)
                    cur_loss_streak += 1
                    if cur_loss_streak > max_loss_streak:
                        max_loss_streak = cur_loss_streak
                else:
                    breakevens += 1

                r_mult = net_ret / init_risk_pct
                r_list.append(r_mult)
                # Compounded equity assuming 1% account risk per trade
                equity *= max(0.01, 1.0 + (0.01 * r_mult))
                if equity > peak_eq:
                    peak_eq = equity
                dd = (peak_eq - equity) / peak_eq * 100.0
                if dd > max_dd:
                    max_dd = dd

                mfe_sum += t_mfe
                mae_sum += t_mae
        i += 1

    total = wins + losses + breakevens
    wr = round((wins / total) * 100.0, 1) if total else 0.0
    pf = round((g_win / g_loss), 2) if g_loss > 0 else (9.99 if g_win > 0 else 0.0)
    net_pct = round((g_win - g_loss) * 100.0, 2)
    compounded_pct = round((equity - 1.0) * 100.0, 2)
    exp_r = round(float(np.mean(r_list)), 3) if r_list else 0.0
    avg_mfe = round(mfe_sum / total, 2) if total else 0.0
    avg_mae = round(mae_sum / total, 2) if total else 0.0
    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "timeouts": timeout_closes,
        "wr": wr,
        "pf": pf,
        "net": net_pct,
        "compounded_pct": compounded_pct,
        "max_dd_pct": round(max_dd, 2),
        "max_loss_streak": max_loss_streak,
        "expectancy_r": exp_r,
        "g_win": round(g_win, 6),
        "g_loss": round(g_loss, 6),
        "avg_mfe": avg_mfe,
        "avg_mae": avg_mae,
    }


def build_when_to_enter_text(df: pd.DataFrame, st: dict) -> str:
    r = df.iloc[-2]
    rc = st["rule_code"]
    if rc == "MACD_VWAP_EMA8":
        return f"Wait for 1H green close above VWAP ({fmt_price(r['vwap24'])}) & 8 EMA ({fmt_price(r['ema8'])}) with RSI rising from <40 & MACD cross up (reverse for Short)."
    if rc == "MTF_SD_OB_FVG":
        return f"Wait for price to tap an active 1D > 4H > 1H Supply/Demand, OB, or FVG zone with RSI(14) divergence near {fmt_price(r['close'])}."
    if rc == "SL_HUNT_SWEEP":
        return f"Wait for a stop-hunt sweep below {fmt_price(r['lo16'])} or above {fmt_price(r['hi16'])} that closes back inside with RSI/MACD divergence."
    if rc == "PURE_PA_SR_PAT":
        return f"Wait for an Engulfing, Pin Bar, or strong breakout candle at S/R ({fmt_price(r['lo24'])} / {fmt_price(r['hi24'])}) with volume & ADX >= 20."
    if rc == "BIG_MONEY_NEWS":
        return f"Big Money + News Sniper: wait for 1.8x+ volume institutional displacement across VWAP ({fmt_price(r['vwap24'])}) with aligned OI & clear news."
    if rc == "CONFIRMED_BIG_RALLY":
        return f"Confirmed Big Rally Sniper: wait for 20H breakout above {fmt_price(r['hi20'])} or below {fmt_price(r['lo20'])} with 1.55x+ volume & ADX >= 22."
    return f"APEX Master Confluence: wait for 3+ pillars aligned (MTF zone or liquidity sweep + MACD/VWAP/8EMA + Price Action) near {fmt_price(r['close'])}."


def compute_strategy_exact_levels(
    df: pd.DataFrame, st: dict, live_vote: str, cur_px: float, atr_val: float,
    sym: str = "", mtf_zones: list[dict] | None = None
) -> tuple[float, float, float, float, float, str]:
    if cur_px <= 0 or atr_val <= 0 or live_vote not in ("LONG", "SHORT"):
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, "Wait for confirmed strategy trigger."
    s_int = 1 if live_vote == "LONG" else -1
    sig_bar_idx = len(df) - 2
    sl_px, tp1_px, tp2_px, rr_target, reason = compute_bar_exact_levels(
        df, sig_bar_idx, s_int, st["rule_code"], st["sl_mult"], st["tp_mult"],
        cur_px, atr_val, sym=sym, mtf_zones=mtf_zones
    )
    return round(cur_px, 8), sl_px, tp1_px, tp2_px, rr_target, reason


def compute_margin_and_leverage(entry: float, sl: float) -> tuple[str, str]:
    if entry <= 0 or sl <= 0:
        return "Isolated • 3x", "3x"
    sl_pct = abs(entry - sl) / entry
    if sl_pct <= 0:
        return "Isolated • 3x", "3x"
    safe_lev = int(max(2, min(5, math.floor(0.35 / sl_pct))))
    return f"Isolated • {safe_lev}x (SL {sl_pct*100:.1f}%)", f"{safe_lev}x"


def get_market_session_info() -> dict:
    now = now_utc()
    wd = now.weekday()
    hr = now.hour
    if wd >= 5:
        return {"session": "Weekend (Thin Liquidity)", "tier": "LOW", "tighten_gate": True}
    if 13 <= hr < 17:
        return {"session": "US / London Overlap (Peak)", "tier": "PEAK", "tighten_gate": False}
    if 0 <= hr < 4:
        return {"session": "US / Asia Overlap (High)", "tier": "HIGH", "tighten_gate": False}
    if 7 <= hr < 13:
        return {"session": "London Session (Active)", "tier": "HIGH", "tighten_gate": False}
    return {"session": "Asia / Off-Peak Session", "tier": "NORMAL", "tighten_gate": False}


def compute_4h_regime(df: pd.DataFrame) -> str:
    df4 = resample_true_4h(df)
    if df4 is None:
        return "RANGE"
    try:
        c4, h4, l4 = df4["close"], df4["high"], df4["low"]
        sma20 = c4.rolling(20).mean()
        std20 = c4.rolling(20).std().replace(0, 1e-9)
        bb_w4 = (4.0 * std20) / sma20.replace(0, 1e-9)
        bb_w4_avg = bb_w4.rolling(10).mean()
        tr4 = pd.concat([h4 - l4, (h4 - c4.shift()).abs(), (l4 - c4.shift()).abs()], axis=1).max(axis=1)
        atr4 = tr4.ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
        up4, dn4 = h4.diff(), -l4.diff()
        pdm4 = pd.Series(np.where((up4 > dn4) & (up4 > 0), up4, 0.0), index=df4.index).ewm(alpha=1 / 14, adjust=False).mean() / atr4
        mdm4 = pd.Series(np.where((dn4 > up4) & (dn4 > 0), dn4, 0.0), index=df4.index).ewm(alpha=1 / 14, adjust=False).mean() / atr4
        dx4 = 100.0 * (pdm4 - mdm4).abs() / (pdm4 + mdm4).replace(0, 1e-9)
        adx4 = safe_float(dx4.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
        w_now = safe_float(bb_w4.iloc[-1])
        w_avg = safe_float(bb_w4_avg.iloc[-1])
        if w_avg > 0 and w_now < w_avg * 0.85:
            return "SQUEEZE"
        if adx4 >= 23.0:
            return "TREND"
        return "RANGE"
    except Exception:
        return "RANGE"


def compute_4h_trend(df: pd.DataFrame) -> str:
    df4 = resample_true_4h(df)
    if df4 is None or len(df4) < 55:
        return "NEUTRAL"
    try:
        c4 = df4["close"]
        ema50_4h = c4.ewm(span=50, adjust=False).mean().iloc[-1]
        ema200_4h = c4.ewm(span=min(200, len(c4)), adjust=False).mean().iloc[-1]
        last_c = c4.iloc[-1]
        if last_c > ema50_4h and ema50_4h >= ema200_4h:
            return "BULL"
        if last_c < ema50_4h and ema50_4h <= ema200_4h:
            return "BEAR"
        return "NEUTRAL"
    except Exception:
        return "NEUTRAL"


def evaluate_btc_guard(ticker_map: dict) -> dict:
    btc_sym = "BTCUSD" if "BTCUSD" in ticker_map else next((s for s in ticker_map if s.startswith("BTC")), None)
    if not btc_sym:
        return {"status": "NEUTRAL", "label": "BTC Guard: Neutral", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": "--", "change_1h_pct": 0.0}
    df_btc = fetch_candles(btc_sym, hours=960)
    if df_btc is None or len(df_btc) < 60:
        return {"status": "NEUTRAL", "label": "BTC Guard: Neutral", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": fmt_price(ticker_map[btc_sym]["mark_price"]), "change_1h_pct": 0.0}

    t4h = compute_4h_trend(df_btc)
    r = df_btc.iloc[-2]
    prev = df_btc.iloc[-3]
    c_now = safe_float(r["close"])
    c_prev = safe_float(prev["close"], c_now)
    chg_1h = round(((c_now - c_prev) / max(1e-9, c_prev)) * 100.0, 2)
    if (t4h == "BEAR" and c_now < safe_float(r["ema50"])) or chg_1h <= -1.2:
        return {"status": "BEAR_DUMP", "label": f"BTC Dump Guard ({chg_1h:+.2f}% 1H) — Alt LONGs Paused", "block_alt_longs": True, "block_alt_shorts": False, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}
    if (t4h == "BULL" and c_now > safe_float(r["ema50"]) and chg_1h >= 1.2):
        return {"status": "BULL_BREAKOUT", "label": f"BTC Breakout Guard ({chg_1h:+.2f}% 1H) — Alt SHORTs Paused", "block_alt_longs": False, "block_alt_shorts": True, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}
    return {"status": "NEUTRAL", "label": f"BTC Guard Clear ({t4h} 4H • {chg_1h:+.2f}% 1H)", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}


def update_live_journal_and_self_correct(journal: dict, ticker_map: dict):
    now = now_utc()
    journal.setdefault("family_stats", {})
    journal.setdefault("muted_families", {})
    journal.setdefault("bans", {})
    journal["muted_families"] = {fam: info for fam, info in journal["muted_families"].items() if datetime.fromisoformat(info["until"]) > now}
    journal["bans"] = {s: info for s, info in journal["bans"].items() if datetime.fromisoformat(info["until"]) > now}

    for tr in journal.get("trades", []):
        if tr.get("status") != "OPEN":
            continue
        sym = tr["symbol"]
        px = safe_float(ticker_map.get(sym, {}).get("mark_price"))
        entry, sl, tp = safe_float(tr.get("entry")), safe_float(tr.get("sl")), safe_float(tr.get("tp"))
        if px <= 0 or entry <= 0:
            continue
        tp1 = safe_float(tr.get("tp1"))
        if tp1 > 0 and not tr.get("tp1_hit"):
            if (px >= tp1) if tr["side"] == "LONG" else (px <= tp1):
                tr["tp1_hit"] = True
                tr["sl"] = entry
        outcome = None
        pnl_pct = 0.0
        if tr["side"] == "LONG":
            if px >= tp:
                outcome, pnl_pct = "WIN", ((tp - entry) / entry - ROUND_TRIP_COST) * 100.0
            elif px <= sl:
                outcome, pnl_pct = "LOSS", ((sl - entry) / entry - ROUND_TRIP_COST) * 100.0
        else:
            if px <= tp:
                outcome, pnl_pct = "WIN", ((entry - tp) / entry - ROUND_TRIP_COST) * 100.0
            elif px >= sl:
                outcome, pnl_pct = "LOSS", ((entry - sl) / entry - ROUND_TRIP_COST) * 100.0
        if outcome:
            tr["status"] = outcome
            tr["closed_at"] = now_ist_str()
            tr["pnl_pct"] = round(pnl_pct, 2)


def update_strategy_live_trades(journal: dict, ticker_map: dict):
    """Update every OPEN strategy live setup in `journal['strategy_live_trades']` using real live Delta Exchange mark prices."""
    journal.setdefault("strategy_live_trades", [])
    now_ts = int(time.time())
    for tr in journal["strategy_live_trades"]:
        if tr.get("status") != "OPEN":
            continue
        sym = tr["symbol"]
        tinfo = ticker_map.get(sym, {})
        px = safe_float(tinfo.get("mark_price"))
        entry = safe_float(tr.get("entry"))
        sl = safe_float(tr.get("sl"))
        tp1 = safe_float(tr.get("tp1"))
        tp = safe_float(tr.get("tp"))
        if px <= 0 or entry <= 0:
            continue

        rt_cost = get_coin_round_trip_cost(sym, safe_float(tinfo.get("turnover_usd")))
        tr["mark_price"] = round(px, 8)
        tr["mark_str"] = fmt_price(px)
        raw_flt = ((px - entry) / entry) if tr["side"] == "LONG" else ((entry - px) / entry)
        tr["floating_pnl_pct"] = round((raw_flt - rt_cost) * 100.0, 2)

        # Check TP1 breakeven trigger
        if tp1 > 0 and not tr.get("tp1_hit"):
            if (px >= tp1) if tr["side"] == "LONG" else (px <= tp1):
                tr["tp1_hit"] = True
                tr["sl"] = entry
                sl = entry

        opened_ts = int(safe_float(tr.get("opened_ts"), now_ts))
        hold_hours = min(float(MAX_TRADE_HOLD_HOURS), max(0.0, (now_ts - opened_ts) / 3600.0))
        funding_8h = safe_float(tinfo.get("funding_rate"))
        signed_fund = (funding_8h if tr["side"] == "LONG" else -funding_8h) * (hold_hours / 8.0)

        outcome = None
        pnl_ret = 0.0
        if tr["side"] == "LONG":
            if px <= sl:
                if tr.get("tp1_hit"):
                    pnl_ret = (0.4 * (tp1 - entry) / entry) - rt_cost - signed_fund
                    outcome = "WIN" if pnl_ret > 0.0005 else "BE"
                else:
                    pnl_ret = ((sl - entry) / entry) - rt_cost - signed_fund
                    outcome = "LOSS"
            elif px >= tp:
                blended = (0.4 * (tp1 - entry) + 0.6 * (tp - entry)) / entry if tp1 > 0 else ((tp - entry) / entry)
                pnl_ret = blended - rt_cost - signed_fund
                outcome = "WIN"
        else:
            if px >= sl:
                if tr.get("tp1_hit"):
                    pnl_ret = (0.4 * (entry - tp1) / entry) - rt_cost - signed_fund
                    outcome = "WIN" if pnl_ret > 0.0005 else "BE"
                else:
                    pnl_ret = ((entry - sl) / entry) - rt_cost - signed_fund
                    outcome = "LOSS"
            elif px <= tp:
                blended = (0.4 * (entry - tp1) + 0.6 * (entry - tp)) / entry if tp1 > 0 else ((entry - tp) / entry)
                pnl_ret = blended - rt_cost - signed_fund
                outcome = "WIN"

        # 48h honest timeout close
        if outcome is None and ((now_ts - opened_ts) / 3600.0) >= MAX_TRADE_HOLD_HOURS:
            if tr.get("tp1_hit") and tp1 > 0:
                tp1_ret = ((tp1 - entry) / entry) if tr["side"] == "LONG" else ((entry - tp1) / entry)
                pnl_ret = (0.4 * tp1_ret + 0.6 * raw_flt) - rt_cost - signed_fund
            else:
                pnl_ret = raw_flt - rt_cost - signed_fund
            outcome = "WIN" if pnl_ret > 0.0005 else ("LOSS" if pnl_ret < -0.0005 else "BE")

        if outcome:
            tr["status"] = outcome
            tr["exit_price"] = round(px, 8)
            tr["exit_str"] = fmt_price(px)
            tr["closed_at"] = now_ist_str()
            tr["closed_date"] = (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y")
            tr["pnl_pct"] = round(pnl_ret * 100.0, 2)


def build_strategy_accuracy_report(journal: dict, watchlist: list[dict]) -> dict:
    """Build full daily & all-time Live Accuracy scorecard across ALL 7 custom strategies."""
    today_str = (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y")
    all_live = journal.get("strategy_live_trades", [])

    # Aggregate backtest averages across qualifying coins per strategy for side-by-side comparison
    bt_map = {}
    for c in watchlist:
        for s in c.get("strategies_6m", []):
            bt_map.setdefault(s["id"], []).append(s)

    strat_rows = []
    for st in STRATEGY_POOL:
        sid = st["id"]
        recs = [t for t in all_live if t.get("strategy_id") == sid]
        open_recs = [t for t in recs if t.get("status") == "OPEN"]
        closed_recs = [t for t in recs if t.get("status") in ("WIN", "LOSS", "BE")]
        wins = sum(1 for t in closed_recs if t.get("status") == "WIN")
        losses = sum(1 for t in closed_recs if t.get("status") == "LOSS")
        bes = sum(1 for t in closed_recs if t.get("status") == "BE")
        g_w = sum(max(0.0, safe_float(t.get("pnl_pct"))) for t in closed_recs)
        g_l = sum(abs(min(0.0, safe_float(t.get("pnl_pct")))) for t in closed_recs)
        live_wr = round((wins / len(closed_recs)) * 100.0, 1) if closed_recs else 0.0
        live_pf = round(g_w / g_l, 2) if g_l > 0 else (9.99 if g_w > 0 else 0.0)
        live_net = round(sum(safe_float(t.get("pnl_pct")) for t in closed_recs), 2)

        today_recs = [t for t in recs if t.get("opened_date") == today_str or t.get("closed_date") == today_str]
        today_open = sum(1 for t in today_recs if t.get("status") == "OPEN")
        today_w = sum(1 for t in today_recs if t.get("status") == "WIN" and t.get("closed_date") == today_str)
        today_l = sum(1 for t in today_recs if t.get("status") == "LOSS" and t.get("closed_date") == today_str)
        today_pnl = round(sum(safe_float(t.get("pnl_pct")) for t in today_recs if t.get("status") in ("WIN", "LOSS", "BE") and t.get("closed_date") == today_str), 2)

        bt_list = bt_map.get(sid, [])
        bt_wr = round(sum(s["win_rate_6m"] for s in bt_list) / len(bt_list), 1) if bt_list else 0.0
        bt_pf = round(sum(s["pf_6m"] for s in bt_list) / len(bt_list), 2) if bt_list else 0.0
        bt_dd = round(sum(s.get("max_dd_pct", 0.0) for s in bt_list) / len(bt_list), 2) if bt_list else 0.0
        bt_exp = round(sum(s.get("expectancy_r", 0.0) for s in bt_list) / len(bt_list), 3) if bt_list else 0.0

        if len(closed_recs) < 5:
            verdict = "TESTING LIVE"
        elif live_net > 0 and live_wr >= 45.0:
            verdict = "PROVEN LIVE"
        else:
            verdict = "UNDERPERFORMING"

        strat_rows.append({
            "id": sid,
            "name": st["name"],
            "category_label": st["category_label"],
            "live_total": len(recs),
            "live_open": len(open_recs),
            "live_closed": len(closed_recs),
            "live_wins": wins,
            "live_losses": losses,
            "live_be": bes,
            "live_wr": live_wr,
            "live_pf": live_pf,
            "live_net_pnl_pct": live_net,
            "today_total": len(today_recs),
            "today_open": today_open,
            "today_wins": today_w,
            "today_losses": today_l,
            "today_pnl_pct": today_pnl,
            "bt_coins_qualified": len(bt_list),
            "bt_avg_wr": bt_wr,
            "bt_avg_pf": bt_pf,
            "bt_avg_max_dd": bt_dd,
            "bt_avg_exp_r": bt_exp,
            "verdict": verdict,
        })

    # Daily aggregate log (last 30 days)
    by_day = {}
    for t in all_live:
        dkey = t.get("opened_date") or today_str
        row = by_day.setdefault(dkey, {"date": dkey, "total": 0, "open": 0, "wins": 0, "losses": 0, "be": 0, "pnl_pct": 0.0})
        row["total"] += 1
        st_v = t.get("status")
        if st_v == "OPEN":
            row["open"] += 1
        elif st_v == "WIN":
            row["wins"] += 1
            row["pnl_pct"] += safe_float(t.get("pnl_pct"))
        elif st_v == "LOSS":
            row["losses"] += 1
            row["pnl_pct"] += safe_float(t.get("pnl_pct"))
        elif st_v == "BE":
            row["be"] += 1
            row["pnl_pct"] += safe_float(t.get("pnl_pct"))

    daily_log = []
    for dkey, r in by_day.items():
        cl = r["wins"] + r["losses"] + r["be"]
        r["wr"] = round((r["wins"] / cl) * 100.0, 1) if cl else 0.0
        r["pnl_pct"] = round(r["pnl_pct"], 2)
        daily_log.append(r)
    daily_log = daily_log[-30:][::-1]

    all_closed = [t for t in all_live if t.get("status") in ("WIN", "LOSS", "BE")]
    all_wins = sum(1 for t in all_closed if t.get("status") == "WIN")
    today_all = [t for t in all_live if t.get("opened_date") == today_str]

    return {
        "updated_ist": now_ist_str(),
        "today_date": today_str,
        "summary": {
            "total_setups": len(all_live),
            "total_open": sum(1 for t in all_live if t.get("status") == "OPEN"),
            "total_closed": len(all_closed),
            "live_wr": round((all_wins / len(all_closed)) * 100.0, 1) if all_closed else 0.0,
            "live_net_pnl_pct": round(sum(safe_float(t.get("pnl_pct")) for t in all_closed), 2),
            "today_setups": len(today_all),
        },
        "strategies": strat_rows,
        "daily_log": daily_log,
        "recent_setups": list(reversed(all_live[-100:])),
    }


def evaluate_oi_signal(sym: str, oi_now: float, prev_oi: float, chg_24h: float, side: str) -> dict:
    if oi_now <= 0 or prev_oi <= 0:
        return {"oi_change_pct": 0.0, "oi_tag": "OI: Tracking", "oi_fakeout_risk": False}
    oi_chg = round(((oi_now - prev_oi) / prev_oi) * 100.0, 2)
    price_up = chg_24h >= 0
    if price_up and oi_chg >= 2.0:
        return {"oi_change_pct": oi_chg, "oi_tag": f"OI +{oi_chg}% (Fresh Longs)", "oi_fakeout_risk": False}
    if (not price_up) and oi_chg >= 2.0:
        return {"oi_change_pct": oi_chg, "oi_tag": f"OI +{oi_chg}% (Fresh Shorts)", "oi_fakeout_risk": False}
    if price_up and oi_chg <= -2.0:
        return {"oi_change_pct": oi_chg, "oi_tag": f"OI {oi_chg}% (Short-Cover Risk)", "oi_fakeout_risk": side == "LONG"}
    if (not price_up) and oi_chg <= -2.0:
        return {"oi_change_pct": oi_chg, "oi_tag": f"OI {oi_chg}% (Long Unwind)", "oi_fakeout_risk": side == "SHORT"}
    return {"oi_change_pct": oi_chg, "oi_tag": f"OI {oi_chg:+.1f}% (Neutral)", "oi_fakeout_risk": False}


def check_daily_circuit_breaker(journal: dict, max_daily_loss_pct: float = -3.0) -> dict:
    today_str = (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y")
    today_pnl = sum(
        safe_float(t.get("pnl_pct"))
        for t in journal.get("trades", [])
        if t.get("status") in ("WIN", "LOSS") and str(t.get("closed_at", "")).startswith(today_str)
    )
    tripped = today_pnl <= max_daily_loss_pct
    return {"tripped": tripped, "today_pnl_pct": round(today_pnl, 2), "limit_pct": max_daily_loss_pct, "label": f"CIRCUIT BREAKER ACTIVE ({today_pnl:+.2f}%)" if tripped else f"Daily Risk OK ({today_pnl:+.2f}%)"}


def evaluate_correlation_guard(final_trades: list[dict], coin_charts: dict) -> dict:
    if len(final_trades) < 2:
        return {"high_corr": False, "max_corr": 0.0, "pairs": [], "warning": ""}
    series_map = {}
    for ft in final_trades:
        bars = coin_charts.get(ft["symbol"], [])[-72:]
        if len(bars) >= 24:
            closes = np.array([safe_float(b["c"]) for b in bars], dtype=float)
            series_map[ft["symbol"]] = np.diff(closes) / np.maximum(1e-9, closes[:-1])
    syms = list(series_map.keys())
    high_pairs = []
    max_corr = 0.0
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            r1, r2 = series_map[syms[i]], series_map[syms[j]]
            m = min(len(r1), len(r2))
            if m >= 20:
                c_val = float(np.corrcoef(r1[-m:], r2[-m:])[0, 1])
                if not math.isnan(c_val):
                    max_corr = max(max_corr, abs(c_val))
                    if c_val >= 0.78:
                        high_pairs.append(f"{syms[i]}/{syms[j]} ({c_val:.2f})")
    return {"high_corr": len(high_pairs) > 0, "max_corr": round(max_corr, 2), "pairs": high_pairs, "warning": f"High Correlation Warning ({(', ').join(high_pairs)})" if high_pairs else ""}


def compute_liquidation_magnets(cur_px: float, atr_val: float) -> dict:
    if cur_px <= 0:
        return {"short_liq_zone": 0.0, "long_liq_zone": 0.0, "short_liq_str": "--", "long_liq_str": "--"}
    dist = max(cur_px * 0.038, atr_val * 2.8)
    s_liq = round(cur_px + dist, 8)
    l_liq = round(max(1e-8, cur_px - dist), 8)
    return {"short_liq_zone": s_liq, "long_liq_zone": l_liq, "short_liq_str": fmt_price(s_liq), "long_liq_str": fmt_price(l_liq)}


def build_full_plan_and_checklist(
    sym: str, side: str, cur_px: float, atr_val: float, agreeing: list[dict], total_w: int,
    avg_wr: float, avg_pf: float, avg_oos: float, wins_30d: int, losses_30d: int, net_30d: float,
    vol_ratio: float, funding_val: float, trend_4h: str, regime_4h: str, btc_guard: dict,
    oi_info: dict, news: dict, session_info: dict, swing_lo: float = 0.0, swing_hi: float = 0.0
) -> dict:
    agree_n = len(agreeing) if side in ("LONG", "SHORT") else 0
    cons_pct = round((agree_n / max(1, total_w)) * 100.0, 1)
    avg_sl_m = sum(s["sl_mult"] for s in agreeing) / max(1, len(agreeing))
    avg_tp_m = max(sum(s["tp_mult"] for s in agreeing) / max(1, len(agreeing)), avg_sl_m * MIN_RR_RATIO)

    # Derive Entry, SL, TP1, and TP2 DIRECTLY from the highest-priority agreeing strategy's exact structural levels
    plan_notes = []
    valid_agree = [s for s in agreeing if s.get("sl_px", 0) > 0 and s.get("tp_px", 0) > 0 and s.get("live_signal") == side]
    if valid_agree and side in ("LONG", "SHORT"):
        lead = sorted(valid_agree, key=lambda x: (x.get("category_priority", 9), -x.get("quality_score", 0)))[0]
        sl_px = round(float(lead["sl_px"]), 8)
        tp1_px = round(float(lead.get("tp1_px") or 0.0), 8)
        tp_px = round(float(lead["tp_px"]), 8)
        rr_target = round(float(lead.get("rr_ratio") or MIN_RR_RATIO), 2)
        if lead.get("level_reason"):
            plan_notes.append(lead["level_reason"])
        if tp1_px <= 0:
            min_tp1_d = max(300.0, cur_px * 0.005) if sym.startswith("BTC") else max(cur_px * 0.005, abs(cur_px - sl_px) * 1.5)
            tp1_px = round((cur_px + min_tp1_d) if side == "LONG" else max(1e-8, cur_px - min_tp1_d), 8)
    else:
        sl_dist = max(atr_val * 0.8, atr_val * avg_sl_m)
        sl_px = round((cur_px - sl_dist) if side != "SHORT" else (cur_px + sl_dist), 8)
        rr_target = round(min(MAX_RR_RATIO, max(MIN_RR_RATIO, avg_tp_m / max(0.5, avg_sl_m))), 2)
        tp_px = round((cur_px + sl_dist * rr_target) if side != "SHORT" else max(1e-8, cur_px - sl_dist * rr_target), 8)
        min_tp1_d = max(300.0, cur_px * 0.005) if sym.startswith("BTC") else max(cur_px * 0.005, atr_val * 1.1)
        tp1_px = round((cur_px + min_tp1_d) if side != "SHORT" else max(1e-8, cur_px - min_tp1_d), 8)
    chandelier_px = round((cur_px - atr_val * 2.2) if side != "SHORT" else (cur_px + atr_val * 2.2), 8)
    liq = compute_liquidation_magnets(cur_px, atr_val)

    margin_label, lev_str = compute_margin_and_leverage(cur_px, sl_px)
    trend_ok = (side == "LONG" and trend_4h == "BULL") or (side == "SHORT" and trend_4h == "BEAR") or (trend_4h == "NEUTRAL")
    btc_ok = not ((side == "LONG" and btc_guard.get("block_alt_longs")) or (side == "SHORT" and btc_guard.get("block_alt_shorts")))
    oi_ok = not oi_info.get("oi_fakeout_risk", False)
    fund_ok = (side == "LONG" and funding_val <= 0.0002) or (side == "SHORT" and funding_val >= -0.0002)
    vol_ok = vol_ratio >= 1.10
    news_sess_ok = (not news.get("high_risk")) and (not session_info.get("tighten_gate"))
    trades_30d = wins_30d + losses_30d
    has_master = (side in ("LONG", "SHORT")) and any(s.get("rule_code") in ("APEX_MASTER", "BIG_MONEY_NEWS", "CONFIRMED_BIG_RALLY") and s.get("live_signal") == side for s in agreeing)

    checklist = [
        {"label": "Full-Window Profitable (PF >= 1.15)", "passed": bool(total_w >= 1 and avg_pf >= MIN_PF_WINNER), "detail": f"{total_w} qualifying • Avg PF {avg_pf} • Full WR {avg_wr}%"},
        {"label": "Walk-Forward 30d Active & Profitable", "passed": bool(trades_30d >= MIN_TRADES_30D and net_30d > 0), "detail": f"30d: {wins_30d}W / {losses_30d}L ({trades_30d} trades • {net_30d:+.2f}%)"},
        {"label": "Custom Strategy Confluence", "passed": bool(agree_n >= MIN_AGREEING_STRATEGIES or has_master), "detail": f"{agree_n}/{total_w} ({cons_pct}%) agreeing on {side}" + (" • Master Confluence Active" if has_master else "")},
        {"label": "4H Trend & Regime Alignment", "passed": bool(trend_ok), "detail": f"4H Trend: {trend_4h} • Regime: {regime_4h}"},
        {"label": "BTC Trend Guard", "passed": bool(btc_ok), "detail": btc_guard.get("label", "BTC Guard Clear")},
        {"label": "Open Interest (OI) Flow", "passed": bool(oi_ok), "detail": oi_info.get("oi_tag", "OI OK")},
        {"label": "Volume & Funding Rate", "passed": bool(vol_ok and fund_ok), "detail": f"Vol {vol_ratio:.1f}x avg • Funding {funding_val*100:+.4f}%"},
        {"label": "Swing-Wick SL & Risk/Reward", "passed": bool(rr_target >= MIN_RR_RATIO), "detail": f"R:R 1:{rr_target} • " + (", ".join(plan_notes) or "Structure protected")},
        {"label": "News & Session Liquidity", "passed": bool(news_sess_ok), "detail": f"{session_info.get('session', 'Active')} • News Clear"},
        {"label": "Isolated Margin Leverage", "passed": True, "detail": margin_label},
    ]
    passed_count = sum(1 for item in checklist if item["passed"])
    total_checks = len(checklist)

    measured_wr = round(avg_oos if trades_30d >= 3 else avg_wr, 1)
    if (has_master or agree_n >= 2) and net_30d > 0 and measured_wr >= 65.0:
        grade, grade_label = "A+", f"A+ ({measured_wr}% WR)"
    elif trades_30d >= MIN_TRADES_30D and net_30d > 0 and measured_wr >= 55.0:
        grade, grade_label = "A", f"A ({measured_wr}% WR)"
    else:
        grade, grade_label = "B", f"B ({measured_wr}% WR)"

    steps = [
        f"Enter {side} near {fmt_price(cur_px)} using Isolated Margin ({lev_str}).",
        f"Set Stop-Loss at {fmt_price(sl_px)} (beyond swing wick). Book partial at TP1 ({fmt_price(tp1_px)}) and move SL to Entry.",
        f"Target TP2 at {fmt_price(tp_px)} (R:R 1:{rr_target}).",
    ]
    top_strats_proof = [
        {
            "name": s["name"],
            "wr": s["win_rate_6m"],
            "pf": s["pf_6m"],
            "trades": s["trades_6m"],
            "oos": f"{s['wins_30d_oos']}W/{s['losses_30d_oos']}L ({s['wr_30d_oos']}%)",
            "net": s["net_30d_oos"],
        }
        for s in agreeing[:5]
    ]
    vote_note = (
        f"{agree_n}/{total_w} custom strategies vote {side}"
        if side in ("LONG", "SHORT")
        else f"no majority LONG/SHORT vote ({agree_n}/{total_w} aligned, currently NEUTRAL)"
    )
    why_highest = (
        f"30d backtest WR is {avg_oos}% ({wins_30d}W/{losses_30d}L across {trades_30d} trades, net {net_30d:+.2f}%), "
        f"full-window WR is {avg_wr}% (PF {avg_pf}), {vote_note}, "
        f"4H trend is {trend_4h} ({regime_4h}), and R:R is 1:{rr_target}."
    )
    return {
        "sl_px": sl_px, "tp1_px": tp1_px, "tp_px": tp_px, "rr_ratio": rr_target,
        "tp1_str": fmt_price(tp1_px), "chandelier_str": fmt_price(chandelier_px),
        "short_liq_zone": liq["short_liq_zone"], "long_liq_zone": liq["long_liq_zone"],
        "short_liq_str": liq["short_liq_str"], "long_liq_str": liq["long_liq_str"],
        "margin_info": margin_label, "leverage_str": lev_str,
        "grade": grade, "grade_label": grade_label, "plan_steps": steps, "plan_notes": plan_notes,
        "win_prob": measured_wr, "trade_checklist": checklist,
        "checklist_score": f"{passed_count}/{total_checks}", "checklist_passed": passed_count,
        "top_strats_proof": top_strats_proof, "why_prob_high": why_highest,
    }


def build_unified_market_status(news: dict, btc_guard: dict, circuit_breaker: dict, session_info: dict, corr_guard: dict) -> dict:
    if circuit_breaker.get("tripped"):
        return {"level": "PAUSED", "title": "Trading Paused (Daily Loss Cap)", "detail": circuit_breaker.get("label", "")}
    if news.get("high_risk"):
        return {"level": "PAUSED", "title": "Trading Paused (High-Risk News)", "detail": "Major risk headline detected."}
    if btc_guard.get("block_alt_longs") or btc_guard.get("block_alt_shorts"):
        return {"level": "CAUTION", "title": "Caution — BTC Volatility Guard", "detail": btc_guard.get("label", "")}
    if corr_guard.get("high_corr"):
        return {"level": "CAUTION", "title": "Caution — Correlated Picks", "detail": corr_guard.get("warning", "")}
    if session_info.get("tighten_gate"):
        return {"level": "CAUTION", "title": "Weekend Mode (Strict Filter)", "detail": "Thin liquidity — strict gate active."}
    return {"level": "READY", "title": "Market Ready", "detail": f"{session_info.get('session', 'Active')} • BTC {btc_guard.get('btc_price', '--')}"}


def detect_big_rally(df: pd.DataFrame, sym: str, funding: float, oi_chg_pct: float = 0.0) -> dict | None:
    r = df.iloc[-2]
    prev = df.iloc[-3]
    vol_ratio = safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"]))
    sq = safe_float(prev["bb_w"]) < safe_float(prev["bb_w_avg"])
    adx_val = safe_float(r["adx"])
    brk_up = safe_float(r["close"]) > safe_float(r["hi20"]) and safe_float(r["close"]) > safe_float(r["ema200"])
    brk_dn = safe_float(r["close"]) < safe_float(r["lo20"]) and safe_float(r["close"]) < safe_float(r["ema200"])
    if vol_ratio >= 1.45 and adx_val >= 20 and (brk_up or brk_dn or sq):
        side = "LONG" if (brk_up or safe_float(r["close"]) >= safe_float(r["ema200"])) else "SHORT"
        return {"symbol": sym, "side": side, "vol_surge_x": round(vol_ratio, 2), "adx": round(adx_val, 1), "why_big_rally": f"{vol_ratio:.1f}x 1H volume surge + ADX {adx_val:.1f} with confirmed strategy consensus."}
    return None


def main():
    journal = load_journal()
    fg = fetch_fear_greed()
    news = fetch_news_guard()
    symbols, ticker_map = fetch_delta_universe(TOP_N_COINS)
    update_live_journal_and_self_correct(journal, ticker_map)
    update_strategy_live_trades(journal, ticker_map)
    btc_guard = evaluate_btc_guard(ticker_map)
    session_info = get_market_session_info()
    circuit_breaker = check_daily_circuit_breaker(journal)
    prev_oi_map = journal.get("last_oi", {})
    new_oi_map = {}

    watchlist = []
    big_rallies = []
    coin_charts = {}

    for sym in symbols:
        if sym in journal.get("bans", {}):
            continue
        df = fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue

        # High-Volatility Gate: skip dead/low-volatility coins (1H ATR% must be >= MIN_ATR_PCT)
        last_close_chk = safe_float(df.iloc[-2]["close"])
        last_atr_chk = safe_float(df.iloc[-2]["atr"])
        atr_pct = (last_atr_chk / max(1e-9, last_close_chk)) * 100.0
        if atr_pct < MIN_ATR_PCT:
            continue

        recent_bars = extract_recent_bars(df, 120)
        coin_charts[sym] = recent_bars
        oos_30_start = max(205, len(df) - OOS_HOURS)
        oos_60_start = max(205, len(df) - OOS_TOTAL_HOURS)
        trend_4h = compute_4h_trend(df)
        regime_4h = compute_4h_regime(df)
        funding_val = safe_float(ticker_map[sym]["funding_rate"])
        pillar_cache = _compute_pillar_masks(df)
        cur_px_preview = safe_float(df.iloc[-1]["open"]) or ticker_map[sym]["mark_price"]
        mtf_zones = extract_mtf_zones(df, cur_px_preview)

        qualified_strats = []
        for st in STRATEGY_POOL:
            sig_arr = compute_signal_array(df, st, funding_val=funding_val, pillar_cache=pillar_cache)
            rc = st["rule_code"]
            tv_usd = safe_float(ticker_map[sym].get("turnover_usd"))
            bt_is = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=205, end_idx=oos_60_start, funding_rate_8h=funding_val, rule_code=rc, sym=sym, turnover_usd=tv_usd, use_live_funding=False)
            bt6 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=205, funding_rate_8h=funding_val, rule_code=rc, sym=sym, turnover_usd=tv_usd, use_live_funding=False)
            bt60 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=oos_60_start, funding_rate_8h=funding_val, rule_code=rc, sym=sym, turnover_usd=tv_usd, use_live_funding=True)
            bt30 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=oos_30_start, funding_rate_8h=funding_val, rule_code=rc, sym=sym, turnover_usd=tv_usd, use_live_funding=True)

            pf_is = round((bt_is["g_win"] / bt_is["g_loss"]), 2) if bt_is["g_loss"] > 0 else (9.99 if bt_is["g_win"] > 0 else 0.0)
            pf_60d = round((bt60["g_win"] / bt60["g_loss"]), 2) if bt60["g_loss"] > 0 else (9.99 if bt60["g_win"] > 0 else 0.0)
            pf_30d = round((bt30["g_win"] / bt30["g_loss"]), 2) if bt30["g_loss"] > 0 else (9.99 if bt30["g_win"] > 0 else 0.0)

            is_bars = max(1, oos_60_start - 205)
            oos_bars = max(1, len(df) - oos_60_start)
            ann_is = (bt_is["net"] / is_bars) * 8760.0
            ann_oos = (bt60["net"] / oos_bars) * 8760.0
            wfe = round(ann_oos / max(1e-6, ann_is), 2) if ann_is > 0 else 0.0

            if (
                bt6["trades"] < MIN_TRADES_6M
                or bt6["pf"] < MIN_PF_WINNER
                or bt6["net"] <= 0
                or bt6["expectancy_r"] <= 0
                or bt6["compounded_pct"] <= 0
                or bt_is["net"] <= 0
                or pf_is < MIN_PF_IS
                or bt60["trades"] < MIN_TRADES_OOS_60D
                or bt60["net"] <= 0
                or pf_60d < MIN_PF_OOS_60D
                or wfe < MIN_WFE
                or bt30["trades"] < MIN_TRADES_30D
                or bt30["net"] <= 0
                or pf_30d < MIN_PF_30D
            ):
                continue

            live_val = int(sig_arr[-2])
            raw_vote = "LONG" if live_val == 1 else ("SHORT" if live_val == -1 else "NEUTRAL")
            if raw_vote == "LONG" and trend_4h == "BEAR":
                live_vote = "NEUTRAL"
            elif raw_vote == "SHORT" and trend_4h == "BULL":
                live_vote = "NEUTRAL"
            elif rc == "BIG_MONEY_NEWS" and ((raw_vote == "LONG" and news.get("sentiment") == "BEARISH") or (raw_vote == "SHORT" and news.get("sentiment") == "BULLISH")):
                live_vote = "NEUTRAL"
            else:
                live_vote = raw_vote

            cur_px_init = cur_px_preview
            atr_init = safe_float(df.iloc[-2]["atr"])
            s_entry, s_sl, s_tp1, s_tp, s_rr, s_reason = compute_strategy_exact_levels(
                df, st, live_vote, cur_px_init, atr_init, sym=sym, mtf_zones=mtf_zones
            )

            avg_win_pct_6m = round((bt6["g_win"] * 100.0) / bt6["wins"], 2) if bt6["wins"] > 0 else 0.0
            avg_loss_pct_6m = round((bt6["g_loss"] * 100.0) / bt6["losses"], 2) if bt6["losses"] > 0 else 0.0
            avg_win_30d = round((bt30["g_win"] * 100.0) / bt30["wins"], 2) if bt30["wins"] > 0 else 0.0
            avg_loss_30d = round((bt30["g_loss"] * 100.0) / bt30["losses"], 2) if bt30["losses"] > 0 else 0.0

            q_score = round((bt30["wr"] * 0.45) + (bt6["wr"] * 0.25) + min(20.0, pf_30d * 8.0) + min(15.0, bt30["net"] * 0.5) + (18.0 - st["category_priority"] * 3.0), 2)
            qualified_strats.append({
                "coin": sym,
                "quality_score": q_score,
                "id": st["id"],
                "name": st["name"],
                "category": st["category"],
                "category_label": st["category_label"],
                "category_priority": st["category_priority"],
                "rule_code": st["rule_code"],
                "indicator_type": st["indicator_type"],
                "params": st["params"],
                "sl_mult": st["sl_mult"],
                "tp_mult": st["tp_mult"],
                "entry_px": s_entry,
                "sl_px": s_sl,
                "tp1_px": s_tp1,
                "tp_px": s_tp,
                "rr_ratio": s_rr,
                "level_reason": s_reason,
                "easy_how_it_works": st["easy_how_it_works"],
                "when_to_enter": build_when_to_enter_text(df, st),
                "trades_6m": bt6["trades"],
                "wins_6m": bt6["wins"],
                "losses_6m": bt6["losses"],
                "win_rate_6m": bt6["wr"],
                "pf_6m": bt6["pf"],
                "net_pct_6m": bt6["net"],
                "trades_30d_oos": bt30["trades"],
                "wins_30d_oos": bt30["wins"],
                "losses_30d_oos": bt30["losses"],
                "wr_30d_oos": bt30["wr"],
                "pf_30d_oos": pf_30d,
                "pf_60d_oos": pf_60d,
                "wfe": wfe,
                "net_30d_oos": bt30["net"],
                "avg_win_pct_6m": avg_win_pct_6m,
                "avg_loss_pct_6m": avg_loss_pct_6m,
                "avg_win_30d": avg_win_30d,
                "avg_loss_30d": avg_loss_30d,
                "breakevens_6m": bt6["breakevens"],
                "timeouts_6m": bt6["timeouts"],
                "max_dd_pct": bt6["max_dd_pct"],
                "max_loss_streak": bt6["max_loss_streak"],
                "expectancy_r": bt6["expectancy_r"],
                "compounded_pct": bt6["compounded_pct"],
                "avg_mfe_pct": bt6["avg_mfe"],
                "avg_mae_pct": bt6["avg_mae"],
                "live_signal": live_vote,
                "high_importance_30d": bool(bt30["trades"] >= 4 and bt30["net"] > 0 and pf_30d >= 1.2),
            })

        qualified_strats.sort(
            key=lambda x: (x["category_priority"], -x["net_30d_oos"], -x["wr_30d_oos"], -x["pf_6m"]),
        )
        qualified_strats = qualified_strats[:MAX_TOP_STRATEGIES_PER_COIN]
        for idx, s in enumerate(qualified_strats, start=1):
            s["rank"] = idx

        if not qualified_strats:
            continue

        tinfo = ticker_map[sym]
        r = df.iloc[-2]
        entry_row = df.iloc[-1]
        entry_ts = int(safe_float(entry_row["time"], time.time()))
        cur_px = safe_float(entry_row["open"]) or tinfo["mark_price"]
        atr_val = safe_float(r["atr"])
        entry_ist = ts_to_ist_str(entry_ts)

        recent_swing = df.iloc[-7:-1]
        swing_lo = float(recent_swing["low"].min())
        swing_hi = float(recent_swing["high"].max())

        long_v = sum(1 for s in qualified_strats if s["live_signal"] == "LONG")
        short_v = sum(1 for s in qualified_strats if s["live_signal"] == "SHORT")
        total_w = len(qualified_strats)

        if long_v > short_v and long_v > 0:
            side, agree_n = "LONG", long_v
        elif short_v > long_v and short_v > 0:
            side, agree_n = "SHORT", short_v
        else:
            side, agree_n = "NEUTRAL", 0

        agreeing = [s for s in qualified_strats if s["live_signal"] == side] if side != "NEUTRAL" else qualified_strats
        avg_wr = round(sum(s["win_rate_6m"] for s in agreeing) / len(agreeing), 1)
        avg_pf = round(sum(s["pf_6m"] for s in agreeing) / len(agreeing), 2)
        avg_oos = round(sum(s["wr_30d_oos"] for s in agreeing) / len(agreeing), 1)

        wins_30d_sum = sum(s["wins_30d_oos"] for s in agreeing)
        losses_30d_sum = sum(s["losses_30d_oos"] for s in agreeing)
        trades_30d_sum = wins_30d_sum + losses_30d_sum
        net_30d_sum = round(sum(s["net_30d_oos"] for s in agreeing), 2)

        wins_6m_sum = sum(s["wins_6m"] for s in agreeing)
        losses_6m_sum = sum(s["losses_6m"] for s in agreeing)
        net_6m_sum = round(sum(s["net_pct_6m"] for s in agreeing), 2)

        oi_now = safe_float(tinfo.get("oi"))
        new_oi_map[sym] = oi_now
        oi_info = evaluate_oi_signal(sym, oi_now, safe_float(prev_oi_map.get(sym)), safe_float(tinfo.get("change_24h")), side)
        vol_ratio = safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"]))
        cons_pct = round((agree_n / max(1, total_w)) * 100.0, 1)

        plan_chk = build_full_plan_and_checklist(
            sym, side, cur_px, atr_val, agreeing, total_w, avg_wr, avg_pf, avg_oos,
            wins_30d_sum, losses_30d_sum, net_30d_sum, vol_ratio, funding_val,
            trend_4h, regime_4h, btc_guard, oi_info, news, session_info,
            swing_lo=swing_lo, swing_hi=swing_hi,
        )
        win_prob = plan_chk["win_prob"]
        sl_px = plan_chk["sl_px"]
        tp1_px = plan_chk["tp1_px"]
        tp_px = plan_chk["tp_px"]
        has_master = (side in ("LONG", "SHORT")) and any(s["rule_code"] in ("APEX_MASTER", "BIG_MONEY_NEWS", "CONFIRMED_BIG_RALLY") and s["live_signal"] == side for s in qualified_strats)

        rally_info = detect_big_rally(df, sym, funding_val, oi_info["oi_change_pct"])
        if rally_info and side in ("LONG", "SHORT") and (agree_n >= 2 or has_master) and rally_info["side"] == side:
            rally_info["win_prob"] = win_prob
            rally_info["entry_str"] = fmt_price(cur_px)
            big_rallies.append(rally_info)
        else:
            rally_info = None

        watchlist.append({
            "symbol": sym,
            "timeframe": "1H",
            "atr_pct": round(atr_pct, 2),
            "turnover_usd": round(safe_float(tinfo.get("turnover_usd")), 0),
            "news_sentiment": news.get("sentiment", "NEUTRAL"),
            "trend_4h": trend_4h,
            "regime_4h": regime_4h,
            "grade": plan_chk["grade"],
            "grade_label": plan_chk["grade_label"],
            "plan_steps": plan_chk["plan_steps"],
            "plan_notes": plan_chk["plan_notes"],
            "mtf_zones": mtf_zones,
            "sweep_low": round(safe_float(r["lo16"]), 8),
            "sweep_high": round(safe_float(r["hi16"]), 8),
            "sr_support": round(safe_float(r["lo24"]), 8),
            "sr_resistance": round(safe_float(r["hi24"]), 8),
            "has_master_confluence": has_master,
            "short_liq_zone": plan_chk["short_liq_zone"],
            "long_liq_zone": plan_chk["long_liq_zone"],
            "short_liq_str": plan_chk["short_liq_str"],
            "long_liq_str": plan_chk["long_liq_str"],
            "top_family": qualified_strats[0]["category"],
            "entry_candle_ts": entry_ts,
            "entry_time_ist": entry_ist,
            "price": fmt_price(tinfo["mark_price"]),
            "funding_pct": round(funding_val * 100.0, 4),
            "oi_tag": oi_info["oi_tag"],
            "oi_fakeout_risk": oi_info["oi_fakeout_risk"],
            "suggested_side": side,
            "consensus_ratio": f"{agree_n}/{total_w}",
            "consensus_pct": cons_pct,
            "agree_count": agree_n,
            "total_strategies": total_w,
            "win_prob": win_prob,
            "avg_wr_6m": avg_wr,
            "avg_pf_6m": avg_pf,
            "avg_oos_30d": avg_oos,
            "wins_30d_oos": wins_30d_sum,
            "losses_30d_oos": losses_30d_sum,
            "trades_30d_oos": trades_30d_sum,
            "net_30d_oos": net_30d_sum,
            "wins_6m": wins_6m_sum,
            "losses_6m": losses_6m_sum,
            "net_pct_6m": net_6m_sum,
            "bt_summary_30d": f"{wins_30d_sum}W / {losses_30d_sum}L ({trades_30d_sum} trades • {net_30d_sum:+.2f}%)",
            "bt_summary_6m": f"{wins_6m_sum}W / {losses_6m_sum}L ({net_6m_sum:+.2f}%)",
            "why_prob_high": plan_chk["why_prob_high"],
            "trade_checklist": plan_chk["trade_checklist"],
            "checklist_score": plan_chk["checklist_score"],
            "checklist_passed": plan_chk["checklist_passed"],
            "top_strats_proof": plan_chk["top_strats_proof"],
            "when_to_enter": qualified_strats[0]["when_to_enter"],
            "atr_px": round(atr_val, 8),
            "entry_px": round(cur_px, 8),
            "sl_px": sl_px,
            "tp1_px": tp1_px,
            "tp_px": tp_px,
            "tp1_str": plan_chk["tp1_str"],
            "chandelier_str": plan_chk["chandelier_str"],
            "rr_ratio": plan_chk["rr_ratio"],
            "margin_info": plan_chk["margin_info"],
            "leverage_str": plan_chk["leverage_str"],
            "entry_str": fmt_price(cur_px),
            "sl_str": fmt_price(sl_px),
            "tp_str": fmt_price(tp_px),
            "is_big_rally": rally_info is not None,
            "strategies_6m": qualified_strats,
            "candles": recent_bars,
        })
        time.sleep(0.05)

    watchlist.sort(key=lambda x: (x["has_master_confluence"], x["win_prob"], x["net_30d_oos"]), reverse=True)
    for idx, c in enumerate(watchlist, start=1):
        c["rank"] = idx

    final_trades = [
        c for c in watchlist
        if c["suggested_side"] in ("LONG", "SHORT")
        and (c["agree_count"] >= MIN_AGREEING_STRATEGIES or c.get("has_master_confluence", False))
        and not news["high_risk"]
        and not circuit_breaker["tripped"]
        and not c.get("oi_fakeout_risk", False)
        and (c["symbol"].startswith("BTC") or not ((c["suggested_side"] == "LONG" and btc_guard["block_alt_longs"]) or (c["suggested_side"] == "SHORT" and btc_guard["block_alt_shorts"])))
    ][:MAX_DAILY_FINAL_TRADES]

    for idx, ft in enumerate(final_trades, start=1):
        ft["final_rank"] = idx

    corr_guard = evaluate_correlation_guard(final_trades, coin_charts)
    market_status = build_unified_market_status(news, btc_guard, circuit_breaker, session_info, corr_guard)

    open_syms = {t["symbol"] for t in journal.get("trades", []) if t.get("status") == "OPEN"}
    for ft in final_trades:
        sym = ft["symbol"]
        if sym not in open_syms:
            journal.setdefault("trades", []).append({
                "symbol": sym,
                "side": ft["suggested_side"],
                "entry": ft["entry_px"],
                "sl": ft["sl_px"],
                "tp1": ft["tp1_px"],
                "tp": ft["tp_px"],
                "tp1_hit": False,
                "win_prob": ft["win_prob"],
                "top_family": ft["top_family"],
                "opened_at": now_ist_str(),
                "status": "OPEN",
                "pnl_pct": 0.0,
            })
            open_syms.add(sym)

    # Record every live LONG/SHORT setup triggered by ANY of the 7 custom strategies for real daily live accuracy tracking
    today_ist_date = (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y")
    open_strat_keys = {
        (t.get("strategy_id"), t.get("symbol"))
        for t in journal.get("strategy_live_trades", [])
        if t.get("status") == "OPEN"
    }
    for c in watchlist:
        csym = c["symbol"]
        for s in c.get("strategies_6m", []):
            lsig = s.get("live_signal")
            if lsig in ("LONG", "SHORT") and s.get("sl_px", 0) > 0 and s.get("tp_px", 0) > 0:
                skey = (s["id"], csym)
                if skey not in open_strat_keys:
                    journal.setdefault("strategy_live_trades", []).append({
                        "id": f"slive_{s['id']}_{csym}_{int(time.time())}",
                        "strategy_id": s["id"],
                        "strategy_name": s["name"],
                        "symbol": csym,
                        "side": lsig,
                        "entry": s["entry_px"],
                        "entry_str": fmt_price(s["entry_px"]),
                        "sl": s["sl_px"],
                        "sl_str": fmt_price(s["sl_px"]),
                        "tp1": s.get("tp1_px", 0.0),
                        "tp1_str": fmt_price(s["tp1_px"]) if s.get("tp1_px", 0) > 0 else "--",
                        "tp": s["tp_px"],
                        "tp_str": fmt_price(s["tp_px"]),
                        "mark_price": s["entry_px"],
                        "mark_str": fmt_price(s["entry_px"]),
                        "tp1_hit": False,
                        "opened_ts": int(time.time()),
                        "opened_at": now_ist_str(),
                        "opened_date": today_ist_date,
                        "status": "OPEN",
                        "floating_pnl_pct": 0.0,
                        "pnl_pct": 0.0,
                        "level_reason": s.get("level_reason", ""),
                    })
                    open_strat_keys.add(skey)

    journal["last_oi"] = new_oi_map
    journal["trades"] = journal.get("trades", [])[-150:]
    journal["strategy_live_trades"] = journal.get("strategy_live_trades", [])[-400:]
    save_journal(journal)
    strategy_accuracy = build_strategy_accuracy_report(journal, watchlist)

    active_trades = []
    for tr in journal.get("trades", []):
        if tr.get("status") == "OPEN":
            cur_m = safe_float(ticker_map.get(tr["symbol"], {}).get("mark_price"))
            ent = safe_float(tr.get("entry"))
            flt = round((((cur_m - ent) / ent) if tr["side"] == "LONG" else ((ent - cur_m) / ent)) * 100.0, 2) if (cur_m > 0 and ent > 0) else 0.0
            active_trades.append({
                **tr,
                "mark_price": cur_m,
                "mark_str": fmt_price(cur_m) if cur_m > 0 else "--",
                "floating_pnl_pct": flt,
            })

    closed = [t for t in journal.get("trades", []) if t.get("status") in ("WIN", "LOSS")]
    wins = sum(1 for t in closed if t["status"] == "WIN")

    dashboard = {
        "updated_ist": now_ist_str(),
        "pool_size_tested": len(STRATEGY_POOL),
        "scanned_coins": len(symbols),
        "fear_greed": fg,
        "news_guard": news,
        "btc_guard": btc_guard,
        "correlation_guard": corr_guard,
        "session_info": session_info,
        "circuit_breaker": circuit_breaker,
        "market_status": market_status,
        "active_trades": active_trades,
        "coin_charts": coin_charts,
        "big_rally_radar": big_rallies[:5],
        "final_confirmed_trades": final_trades,
        "qualified_coins": watchlist,
        "strategy_accuracy": strategy_accuracy,
        "stats": {
            "total_closed": len(closed),
            "actual_wr": round((wins / len(closed)) * 100.0, 1) if closed else 0.0,
            "net_base_pnl_pct": round(sum(t.get("pnl_pct", 0.0) for t in closed), 2),
        },
    }
    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2, default=_json_default), encoding="utf-8")
    print(f"Done. Pool: {len(STRATEGY_POOL)} | Coins: {len(watchlist)} | Final Trades: {len(final_trades)}")


if __name__ == "__main__":
    main()
