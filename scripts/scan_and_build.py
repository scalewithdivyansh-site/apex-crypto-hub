import argparse
import json
import math
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ==================== APEX SNIPER v2 — DUAL-SECTION SINGLE-EXIT SMC ENGINE ====================
# Section 1: DAILY SNIPER      (4H/1H Range + S/D -> 15m Sweep/SL Hunt + CHoCH + OB/FVG + Candle -> 1 Perfect Exit)
# Section 2: BIG RALLY SWING   (1D/4H Accumulation + S/D -> 1H Spring/UTAD + CHoCH + OB/FVG + Breakout Retest -> 1 Perfect Exit)

DELTA_BASE = "https://api.india.delta.exchange"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
JOURNAL_FILE = DATA_DIR / "journal.json"
DASHBOARD_FILE = DATA_DIR / "dashboard.json"

MAX_COINS_TO_SCAN = 45               # Top 45 liquid clean crypto perpetuals (fast enough for 15m Actions)
DAILY_15M_HOURS = 288                # 12 days of 15m candles (~1152 bars in 1 request)
SWING_1H_HOURS = 1440                # 60 days of 1H candles (~1440 bars in 1 request)

# Universe Hygiene & Liquidity Gates
MIN_DAILY_TURNOVER_USD = 8_000_000.0
MIN_SWING_TURNOVER_USD = 5_000_000.0
MIN_OI_USD = 1_000_000.0
MAX_SPREAD_PCT = 0.14
MAX_ZERO_VOL_RATIO = 0.10

# Delta Exchange India Fees (0.02% Maker / 0.05% Taker + 18% GST)
TAKER_FEE_PER_SIDE = 0.00059
MAKER_FEE_PER_SIDE = 0.000236

# Risk & Single-Exit Bounds (Strictly 1 Entry -> 1 SL -> 1 Perfect Exit)
DAILY_MIN_SL_PCT = 0.0045            # 0.45% min SL on 15m
DAILY_MAX_SL_PCT = 0.032             # 3.20% max SL on 15m
DAILY_MIN_RR = 2.40                  # High R:R single exit
DAILY_MAX_RR = 5.50

SWING_MIN_SL_PCT = 0.0080            # 0.80% min SL on 1H
SWING_MAX_SL_PCT = 0.055             # 5.50% max SL on 1H
SWING_MIN_RR = 3.50                  # Big Rally single exit
SWING_MAX_RR = 8.50

MAX_DAILY_ACTIVE_CARDS = 4           # Up to 2L / 2S in Daily Sniper
MAX_SWING_ACTIVE_CARDS = 4           # Up to 2L / 2S in Big Rally Swing
MAX_PER_DIR = 2
MAX_HOLD_BARS_15M = 96               # 24 hours max hold for 15m Daily Sniper
MAX_HOLD_BARS_1H = 120               # 5 days max hold for 1H Big Rally Swing

EXCLUDE_PREFIXES = (
    "SOXL", "SNDK", "XAUT", "PAXG", "SLVON", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN",
    "GOOGL", "META", "MSTR", "COIN", "SPY", "QQQ", "IWM", "GLD", "SLV", "SPX",
    "NDX", "USDC", "USDT", "DAI", "TUSD", "USDE", "FDUSD", "FRAX", "EUR", "GBP",
    "JPY", "AUD", "OIL", "WTI", "BRENT", "NATGAS", "XAU", "XAG"
)
EXCLUDE_KEYWORDS = ("ETF", "STOCK", "EQUITY", "GOLD", "SILVER", "INDEX", "COMMODITY")

FAST_MOMENTUM_KEYWORDS = (
    "etf", "approval", "approved", "inflow", "adoption", "partnership", "upgrade",
    "launch", "rate cut", "dovish", "surge", "rally", "breakout", "all-time high",
    "ath", "institutional", "treasury", "bullish", "record inflow", "sec drops"
)
MARKET_BREAK_KEYWORDS = (
    "hack", "hacked", "exploit", "exploited", "lawsuit", "sues", "ban", "banned",
    "outflow", "dump", "crash", "delist", "delisted", "insolvent", "bankrupt",
    "bankruptcy", "rate hike", "hawkish", "war", "tariff", "tariffs", "liquidation",
    "sec charges", "arrest", "fraud", "depeg"
)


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
    return (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %I:%M %p IST")


def today_ist_date_str() -> str:
    return (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y")


def safe_float(val, default=0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def fmt_price(px: float) -> str:
    px = safe_float(px)
    if px <= 0:
        return "--"
    if px >= 1000:
        return f"{px:.2f}"
    if px >= 1:
        return f"{px:.4f}"
    if px >= 0.01:
        return f"{px:.5f}"
    return f"{px:.8f}"


def is_non_crypto_symbol(sym: str) -> bool:
    u = sym.upper()
    if u.endswith("BUSD"):
        return True
    if u.startswith(EXCLUDE_PREFIXES):
        return True
    return any(k in u for k in EXCLUDE_KEYWORDS)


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


def get_session_info() -> dict:
    hr_utc = now_utc().hour
    if 13 <= hr_utc < 21:
        return {"session": "US / NY High Liq", "is_prime": True}
    if 7 <= hr_utc < 13:
        return {"session": "London Session", "is_prime": True}
    return {"session": "Asia Session", "is_prime": False}


def load_journal() -> dict:
    if JOURNAL_FILE.exists():
        try:
            j = json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))
            j.setdefault("sniper_trades", [])
            return j
        except Exception:
            pass
    return {"sniper_trades": []}


def save_journal(journal: dict):
    JOURNAL_FILE.write_text(json.dumps(journal, indent=2, default=_json_default), encoding="utf-8")


# ==================== LIVE NEWS & SENTIMENT ====================
def fetch_fear_greed() -> dict:
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=8).json()
        item = r["data"][0]
        return {"value": int(item["value"]), "label": item["value_classification"]}
    except Exception:
        return {"value": 50, "label": "Neutral"}


def classify_news_headline(title: str) -> tuple[str, str]:
    low = title.lower()
    break_hit = any(k in low for k in MARKET_BREAK_KEYWORDS)
    bull_hit = any(k in low for k in FAST_MOMENTUM_KEYWORDS)
    if break_hit and not bull_hit:
        return "MARKET_BREAK", "Market Break (Bearish Risk)"
    if bull_hit and not break_hit:
        return "FAST_MOMENTUM", "Bullish Momentum"
    if break_hit and bull_hit:
        return "MARKET_BREAK", "Volatility Shock Risk"
    return "NEUTRAL", "Neutral Flow"


def _fetch_rss_fallback_headlines() -> list[dict]:
    feeds = [
        ("CoinTelegraph", "https://cointelegraph.com/rss"),
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ]
    out = []
    for source_name, url in feeds:
        try:
            resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                if not title:
                    continue
                code, label = classify_news_headline(title)
                out.append({
                    "title": title, "source": source_name, "url": link,
                    "age": "Recent", "impact_code": code, "impact_label": label
                })
            if out:
                break
        except Exception:
            continue
    return out


def fetch_live_news_filter() -> dict:
    headlines = []
    fast_cnt = break_cnt = neutral_cnt = 0
    now_ts = int(time.time())
    cutoff = now_ts - (12 * 3600)
    try:
        r = requests.get("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", timeout=8).json()
        for n in r.get("Data", [])[:12]:
            pub = int(safe_float(n.get("published_on"), now_ts))
            title = str(n.get("title", "")).strip()
            if not title:
                continue
            code, label = classify_news_headline(title)
            if pub >= cutoff:
                if code == "FAST_MOMENTUM":
                    fast_cnt += 1
                elif code == "MARKET_BREAK":
                    break_cnt += 1
                else:
                    neutral_cnt += 1
            mins_ago = max(1, int((now_ts - pub) / 60))
            age_str = f"{mins_ago}m ago" if mins_ago < 60 else f"{mins_ago // 60}h ago"
            headlines.append({
                "title": title,
                "source": (n.get("source_info") or {}).get("name") or n.get("source") or "Crypto News",
                "url": n.get("url") or "",
                "age": age_str,
                "impact_code": code,
                "impact_label": label,
            })
    except Exception:
        pass

    if not headlines:
        for h in _fetch_rss_fallback_headlines():
            if h["impact_code"] == "FAST_MOMENTUM":
                fast_cnt += 1
            elif h["impact_code"] == "MARKET_BREAK":
                break_cnt += 1
            else:
                neutral_cnt += 1
            headlines.append(h)

    if break_cnt >= 3 or (break_cnt >= 2 and break_cnt > fast_cnt):
        regime, label = "MARKET_BREAK", "MARKET BREAK: High Volatility Risk"
    elif fast_cnt >= 3 or (fast_cnt >= 2 and fast_cnt > break_cnt):
        regime, label = "FAST_MOMENTUM", "FAST MOMENTUM: Bullish Catalyst"
    else:
        regime, label = "NEUTRAL", "NEUTRAL: Clean SMC Structure"

    return {
        "regime": regime,
        "regime_label": label,
        "fast_momentum_count": fast_cnt,
        "market_break_count": break_cnt,
        "headlines": headlines[:8],
    }


# ==================== DELTA EXCHANGE DATA ====================
def fetch_delta_universe(limit: int = MAX_COINS_TO_SCAN) -> tuple[list[str], dict]:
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
            mark = safe_float(t.get("mark_price") or t.get("close"))
            turnover = safe_float(t.get("turnover_usd") or t.get("volume"))
            oi_usd = safe_float(t.get("oi_value_usd"))
            if oi_usd <= 0:
                oi_usd = safe_float(t.get("oi")) * mark if mark > 0 else 0.0
            quotes = t.get("quotes") or {}
            bid = safe_float(quotes.get("best_bid"))
            ask = safe_float(quotes.get("best_ask"))
            spread_pct = ((ask - bid) / mark * 100.0) if (bid > 0 and ask > bid and mark > 0) else 0.05
            ticker_map[sym] = {
                "mark_price": mark,
                "funding_rate": safe_float(t.get("funding_rate")) / 100.0,
                "oi_usd": round(oi_usd, 0),
                "spread_pct": round(spread_pct, 4),
                "turnover_usd": turnover,
                "change_24h": safe_float(t.get("price_change_percent_24h")),
            }
            ranked.append((sym, turnover))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in ranked[:limit]], ticker_map


def fetch_candles(symbol: str, resolution: str, hours: int, min_bars: int = 120) -> pd.DataFrame | None:
    end_ts = int(time.time())
    start_ts = end_ts - (hours * 3600)
    try:
        r = requests.get(
            f"{DELTA_BASE}/v2/history/candles",
            params={"symbol": symbol, "resolution": resolution, "start": start_ts, "end": end_ts},
            timeout=15,
        ).json()
        rows = r.get("result", [])
        if len(rows) < min_bars:
            return None
        df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        tail = df.tail(48)
        if float((tail["volume"] <= 0).mean()) > MAX_ZERO_VOL_RATIO or float((tail["high"] <= tail["low"]).mean()) > MAX_ZERO_VOL_RATIO:
            return None
        return add_core_metrics(df)
    except Exception:
        return None


def resample_tf(df: pd.DataFrame, bucket_sec: int) -> pd.DataFrame | None:
    if df is None or len(df) < 20 or "time" not in df.columns:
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
        return add_core_metrics(res) if len(res) >= 12 else None
    except Exception:
        return None


def add_core_metrics(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=min(200, len(df)), adjust=False).mean()
    vol_avg = v.rolling(20).mean().bfill().replace(0, 1e-9)

    delta = c.diff()
    g14 = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l14 = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    rsi14 = 100.0 - (100.0 / (1.0 + g14 / l14))

    return pd.concat([df, pd.DataFrame({
        "atr": atr, "ema20": ema20, "ema50": ema50, "ema200": ema200,
        "vol_avg": vol_avg, "rsi14": rsi14
    }, index=df.index)], axis=1)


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


# ==================== SMC & PRICE-ACTION DETECTORS (ALL 10 CONCEPTS) ====================
def find_swing_pivots(highs: np.ndarray, lows: np.ndarray, left: int = 3, right: int = 2) -> tuple[list[int], list[int]]:
    n = len(highs)
    sw_h, sw_l = [], []
    for k in range(left, n - right):
        if highs[k] >= np.max(highs[k - left:k + right + 1]):
            sw_h.append(k)
        if lows[k] <= np.min(lows[k - left:k + right + 1]):
            sw_l.append(k)
    return sw_h, sw_l


def detect_htf_sd_zones(htf_df: pd.DataFrame | None, tf_label: str, cur_px: float, max_end_ts: int | None = None) -> list[dict]:
    """Detects unmitigated Higher-Timeframe Supply & Demand zones."""
    if htf_df is None or len(htf_df) < 12:
        return []
    sub = htf_df if max_end_ts is None else htf_df[htf_df["time"] <= max_end_ts]
    if len(sub) < 10:
        return []

    o, h, l, c, atr = sub["open"].values, sub["high"].values, sub["low"].values, sub["close"].values, sub["atr"].values
    n = len(c)
    zones = []
    start_k = max(2, n - 55)
    for i in range(start_k, n - 2):
        a = max(1e-9, atr[i])
        if c[i] <= o[i] + 0.25 * a and (c[i + 1] - o[i + 1]) >= 1.10 * a and c[i + 1] > h[i]:
            z_lo, z_hi = float(l[i]), float(max(o[i], c[i], h[i] - 0.15 * (h[i] - l[i])))
            if not np.any(c[i + 2:] < z_lo):
                zones.append({
                    "tf": tf_label, "side": "LONG", "kind": "DEMAND",
                    "low": round(z_lo, 8), "high": round(z_hi, 8), "label": f"{tf_label} DEMAND"
                })
        if c[i] >= o[i] - 0.25 * a and (o[i + 1] - c[i + 1]) >= 1.10 * a and c[i + 1] < l[i]:
            z_lo, z_hi = float(min(o[i], c[i], l[i] + 0.15 * (h[i] - l[i]))), float(h[i])
            if not np.any(c[i + 2:] > z_hi):
                zones.append({
                    "tf": tf_label, "side": "SHORT", "kind": "SUPPLY",
                    "low": round(z_lo, 8), "high": round(z_hi, 8), "label": f"{tf_label} SUPPLY"
                })

    demands = [z for z in zones if z["side"] == "LONG" and z["low"] <= cur_px * 1.05]
    supplies = [z for z in zones if z["side"] == "SHORT" and z["high"] >= cur_px * 0.95]
    demands.sort(key=lambda z: abs(cur_px - z["high"]))
    supplies.sort(key=lambda z: abs(cur_px - z["low"]))
    return demands[:2] + supplies[:2]


def detect_range_box(df: pd.DataFrame, end_idx: int, lookback: int = 48) -> dict:
    """Detects active consolidation Range High, Range Low, Mid (EQ), and Equal High/Low pools."""
    start = max(0, end_idx - lookback)
    box_end = max(start + 12, end_idx - 5)
    h = df["high"].values[start:box_end]
    l = df["low"].values[start:box_end]
    atr_med = float(np.median(df["atr"].values[start:box_end]))

    r_hi = float(np.max(h))
    r_lo = float(np.min(l))
    r_mid = 0.5 * (r_hi + r_lo)
    r_height = max(1e-9, r_hi - r_lo)
    r_pct = (r_height / max(1e-9, r_mid)) * 100.0

    tol = max(r_mid * 0.002, 0.35 * atr_med)
    eq_highs = int(np.sum(h >= (r_hi - tol)))
    eq_lows = int(np.sum(l <= (r_lo + tol)))
    is_tight = (r_height / max(1e-9, atr_med)) <= 12.0

    return {
        "high": round(r_hi, 8), "low": round(r_lo, 8), "mid": round(r_mid, 8),
        "height": round(r_height, 8), "range_pct": round(r_pct, 2),
        "eq_highs": eq_highs, "eq_lows": eq_lows, "is_tight": bool(is_tight),
        "start_ts": int(safe_float(df["time"].values[start])),
        "end_ts": int(safe_float(df["time"].values[end_idx])),
    }


def detect_trendline_liquidity(df: pd.DataFrame, end_idx: int, lookback: int = 64) -> dict:
    """Fits retail Rising & Falling Liquidity Trendlines from confirmed swing pivots."""
    start = max(0, end_idx - lookback)
    sub_h = df["high"].values[start:end_idx + 1]
    sub_l = df["low"].values[start:end_idx + 1]
    sub_t = df["time"].values[start:end_idx + 1]
    n = len(sub_h)
    sw_h, sw_l = find_swing_pivots(sub_h, sub_l, left=3, right=2)
    out = {"rising": None, "falling": None}

    if len(sw_l) >= 2:
        for idx_b in range(len(sw_l) - 1, 0, -1):
            b = sw_l[idx_b]
            if b > n - 3:
                continue
            for idx_a in range(idx_b - 1, -1, -1):
                a = sw_l[idx_a]
                if (b - a) < 5:
                    continue
                if sub_l[b] > sub_l[a]:
                    slope = (sub_l[b] - sub_l[a]) / float(b - a)
                    proj_now = sub_l[a] + slope * (n - 1 - a)
                    if proj_now > 0:
                        out["rising"] = {
                            "t1": int(safe_float(sub_t[a])), "p1": round(float(sub_l[a]), 8),
                            "t2": int(safe_float(sub_t[n - 1])), "p2": round(float(proj_now), 8),
                            "proj_now": float(proj_now),
                        }
                        break
            if out["rising"]:
                break

    if len(sw_h) >= 2:
        for idx_b in range(len(sw_h) - 1, 0, -1):
            b = sw_h[idx_b]
            if b > n - 3:
                continue
            for idx_a in range(idx_b - 1, -1, -1):
                a = sw_h[idx_a]
                if (b - a) < 5:
                    continue
                if sub_h[b] < sub_h[a]:
                    slope = (sub_h[b] - sub_h[a]) / float(b - a)
                    proj_now = sub_h[a] + slope * (n - 1 - a)
                    if proj_now > 0:
                        out["falling"] = {
                            "t1": int(safe_float(sub_t[a])), "p1": round(float(sub_h[a]), 8),
                            "t2": int(safe_float(sub_t[n - 1])), "p2": round(float(proj_now), 8),
                            "proj_now": float(proj_now),
                        }
                        break
            if out["falling"]:
                break

    return out


def detect_candlestick_pattern(df: pd.DataFrame, i: int, side: str) -> tuple[bool, str]:
    o, h, l, c = float(df["open"].values[i]), float(df["high"].values[i]), float(df["low"].values[i]), float(df["close"].values[i])
    po, pc = float(df["open"].values[i - 1]), float(df["close"].values[i - 1])
    rng = max(1e-9, h - l)
    body = abs(c - o)
    lo_wick = min(o, c) - l
    up_wick = h - max(o, c)

    if side == "LONG":
        if c > o and pc < po and c >= po and o <= pc and body >= 0.45 * rng:
            return True, "Bullish Engulfing"
        if lo_wick >= 1.5 * max(1e-9, body) and (c - l) >= 0.60 * rng and c >= o:
            return True, "Hammer / Pin Bar"
        if c > o and body >= 0.56 * rng and up_wick <= 0.25 * rng:
            return True, "Bullish Displacement Close"
    else:
        if c < o and pc > po and c <= po and o >= pc and body >= 0.45 * rng:
            return True, "Bearish Engulfing"
        if up_wick >= 1.5 * max(1e-9, body) and (h - c) >= 0.60 * rng and c <= o:
            return True, "Shooting Star / Pin Bar"
        if c < o and body >= 0.56 * rng and lo_wick <= 0.25 * rng:
            return True, "Bearish Displacement Close"
    return False, "No Rejection Pattern"


# ==================== CORE SNIPER STATE-MACHINE ANALYZER ====================
def analyze_smc_sniper_at_bar(
    df: pd.DataFrame,
    i: int,
    htf_zones: list[dict],
    mode: str,
    sym: str,
) -> dict | None:
    if i < 70 or i >= len(df):
        return None

    is_daily = (mode == "DAILY")
    min_sl = DAILY_MIN_SL_PCT if is_daily else SWING_MIN_SL_PCT
    max_sl = DAILY_MAX_SL_PCT if is_daily else SWING_MAX_SL_PCT
    min_rr = DAILY_MIN_RR if is_daily else SWING_MIN_RR
    max_rr = DAILY_MAX_RR if is_daily else SWING_MAX_RR
    range_lb = 48 if is_daily else 64

    o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    v, vavg = df["volume"].values, df["vol_avg"].values
    atr = np.maximum(1e-9, df["atr"].values)
    t_arr = df["time"].values

    cur_px = float(c[i])
    cur_atr = float(atr[i])
    rng_box = detect_range_box(df, i, lookback=range_lb)
    tlines = detect_trendline_liquidity(df, i, lookback=range_lb)

    if abs(c[i] - o[i]) > 2.2 * cur_atr:
        return None

    def _compute_perfect_single_exit(side: str, entry_px: float, sl_px: float, setup_kind: str) -> tuple[float, float, str]:
        risk_d = abs(entry_px - sl_px)
        sl_pct = risk_d / max(1e-9, entry_px)
        if sl_pct < min_sl or sl_pct > max_sl:
            return 0.0, 0.0, "SL outside safe bounds"

        s = 1 if side == "LONG" else -1
        ext_look = 96 if is_daily else 168
        ext_hi = float(np.max(h[max(0, i - ext_look):i + 1]))
        ext_lo = float(np.min(l[max(0, i - ext_look):i + 1]))

        candidates = []
        if side == "LONG":
            if rng_box["high"] > entry_px + risk_d * min_rr:
                candidates.append((rng_box["high"] * 0.9985, "Opposing Range High (BSL)"))
            if ext_hi > entry_px + risk_d * min_rr:
                candidates.append((ext_hi * 0.998, "External BSL Swing High"))
            meas_tp = rng_box["high"] + rng_box["height"] * (0.65 if setup_kind == "BREAKOUT_RETEST" else (0.25 if is_daily else 0.75))
            if meas_tp > entry_px + risk_d * min_rr:
                candidates.append((meas_tp, "Measured Range Expansion Target"))
            opp_walls = [z["low"] for z in htf_zones if z["side"] == "SHORT" and z["low"] > entry_px]
            nearest_wall = min(opp_walls) * 0.997 if opp_walls else None
        else:
            if rng_box["low"] < entry_px - risk_d * min_rr:
                candidates.append((rng_box["low"] * 1.0015, "Opposing Range Low (SSL)"))
            if ext_lo < entry_px - risk_d * min_rr:
                candidates.append((ext_lo * 1.002, "External SSL Swing Low"))
            meas_tp = rng_box["low"] - rng_box["height"] * (0.65 if setup_kind == "BREAKOUT_RETEST" else (0.25 if is_daily else 0.75))
            if meas_tp > 0 and meas_tp < entry_px - risk_d * min_rr:
                candidates.append((meas_tp, "Measured Range Expansion Target"))
            opp_walls = [z["high"] for z in htf_zones if z["side"] == "LONG" and z["high"] < entry_px]
            nearest_wall = max(opp_walls) * 1.003 if opp_walls else None

        ideal_rr = 3.2 if is_daily else 5.2
        valid_cands = []
        for cand_px, cand_lbl in candidates:
            if cand_px <= 0:
                continue
            if nearest_wall is not None:
                if side == "LONG" and cand_px > nearest_wall:
                    cand_px, cand_lbl = nearest_wall, "HTF Supply Wall (Front-Run)"
                elif side == "SHORT" and cand_px < nearest_wall:
                    cand_px, cand_lbl = nearest_wall, "HTF Demand Wall (Front-Run)"
            cand_rr = abs(cand_px - entry_px) / max(1e-9, risk_d)
            if min_rr <= cand_rr <= max_rr:
                valid_cands.append((abs(cand_rr - ideal_rr), cand_px, cand_rr, cand_lbl))

        if valid_cands:
            valid_cands.sort(key=lambda x: x[0])
            _, chosen_tp, rr_val, chosen_lbl = valid_cands[0]
        else:
            fallback_tp = entry_px + (risk_d * ideal_rr * s)
            chosen_lbl = ""
            if nearest_wall is not None:
                wall_rr = abs(nearest_wall - entry_px) / max(1e-9, risk_d)
                if wall_rr < min_rr:
                    return 0.0, 0.0, f"Opposing HTF wall too close ({wall_rr:.1f}R)"
                if (side == "LONG" and fallback_tp > nearest_wall) or (side == "SHORT" and fallback_tp < nearest_wall):
                    fallback_tp = nearest_wall
                    chosen_lbl = "HTF Opposing Zone Front-Run"
            if fallback_tp <= 0:
                return 0.0, 0.0, "Non-positive target"
            chosen_tp = fallback_tp
            rr_val = abs(chosen_tp - entry_px) / max(1e-9, risk_d)
            if not chosen_lbl:
                chosen_lbl = f"Structural {rr_val:.1f}R Liquidity Draw"

        if chosen_tp <= 0 or rr_val < min_rr:
            return 0.0, 0.0, "Insufficient R:R"
        return round(chosen_tp, 8), round(rr_val, 2), chosen_lbl

    # ==================== PATH 1: SWEEP / SL HUNT -> CHoCH -> OB/FVG -> CANDLESTICK ====================
    for side in ("LONG", "SHORT"):
        s = 1 if side == "LONG" else -1
        sweep_idx = -1
        sweep_extreme = 0.0
        sweep_sources = []

        tl_ref = tlines["rising"]["proj_now"] if (side == "LONG" and tlines["rising"]) else (
            tlines["falling"]["proj_now"] if (side == "SHORT" and tlines["falling"]) else 0.0
        )
        sd_matches = [z for z in htf_zones if z["side"] == side]

        look_sw_start = max(10, i - 12)
        for k in range(i, look_sw_start - 1, -1):
            local_lo16 = float(np.min(l[max(0, k - 16):k]))
            local_hi16 = float(np.max(h[max(0, k - 16):k]))
            srcs = []
            if side == "LONG":
                swept_range = l[k] < rng_box["low"] and c[k] > rng_box["low"] - 0.15 * atr[k]
                swept_swing = l[k] < local_lo16 and c[k] > local_lo16
                swept_tl = tl_ref > 0 and l[k] < tl_ref and c[k] > tl_ref * 0.998
                in_htf_sd = any(l[k] <= z["high"] * 1.005 and c[k] >= z["low"] * 0.995 for z in sd_matches)
                if swept_range:
                    srcs.append("Range Low Spring")
                if swept_swing:
                    srcs.append("SSL Liquidity Sweep")
                if swept_tl:
                    srcs.append("Trendline SL Hunt")
                if in_htf_sd:
                    srcs.append("HTF Demand Zone")
                if (swept_range or swept_swing or swept_tl) and c[k] >= l[k] + 0.35 * max(1e-9, h[k] - l[k]):
                    sweep_idx = k
                    sweep_extreme = float(l[k])
                    sweep_sources = srcs
                    break
            else:
                swept_range = h[k] > rng_box["high"] and c[k] < rng_box["high"] + 0.15 * atr[k]
                swept_swing = h[k] > local_hi16 and c[k] < local_hi16
                swept_tl = tl_ref > 0 and h[k] > tl_ref and c[k] < tl_ref * 1.002
                in_htf_sd = any(h[k] >= z["low"] * 0.995 and c[k] <= z["high"] * 1.005 for z in sd_matches)
                if swept_range:
                    srcs.append("Range High UTAD")
                if swept_swing:
                    srcs.append("BSL Liquidity Sweep")
                if swept_tl:
                    srcs.append("Trendline SL Hunt")
                if in_htf_sd:
                    srcs.append("HTF Supply Zone")
                if (swept_range or swept_swing or swept_tl) and c[k] <= h[k] - 0.35 * max(1e-9, h[k] - l[k]):
                    sweep_idx = k
                    sweep_extreme = float(h[k])
                    sweep_sources = srcs
                    break

        if sweep_idx == -1:
            continue

        if side == "LONG" and np.any(c[sweep_idx + 1:i + 1] < sweep_extreme):
            continue
        if side == "SHORT" and np.any(c[sweep_idx + 1:i + 1] > sweep_extreme):
            continue

        choch_level = float(np.max(h[max(0, sweep_idx - 5):sweep_idx + 1])) if side == "LONG" else float(np.min(l[max(0, sweep_idx - 5):sweep_idx + 1]))
        choch_idx = -1
        for k in range(sweep_idx + 1, i + 1):
            if side == "LONG" and c[k] > choch_level and c[k] > o[k]:
                choch_idx = k
                break
            if side == "SHORT" and c[k] < choch_level and c[k] < o[k]:
                choch_idx = k
                break

        if choch_idx == -1:
            if (i - sweep_idx) <= 2 and len(sweep_sources) >= 2:
                sl_est = (sweep_extreme - 0.15 * cur_atr) if side == "LONG" else (sweep_extreme + 0.15 * cur_atr)
                tp_est, rr_est, tp_lbl = _compute_perfect_single_exit(side, cur_px, sl_est, "SWEEP_CHOCH")
                if tp_est > 0:
                    return {
                        "mode": mode, "stage": "SWEEPING", "setup_type": "SWEEP_CHOCH_OB_FVG",
                        "side": side, "entry_px": round(choch_level, 8), "sl_px": round(sl_est, 8),
                        "tp_px": tp_est, "rr_ratio": rr_est, "tp_reason": tp_lbl,
                        "sweep_px": round(sweep_extreme, 8), "choch_px": round(choch_level, 8),
                        "choch_ts": int(safe_float(t_arr[sweep_idx])),
                        "ob_low": round(sweep_extreme, 8), "ob_high": round(float(h[sweep_idx]), 8),
                        "fvg_low": 0.0, "fvg_high": 0.0,
                        "candle_pattern": "Watching for CHoCH Body Close",
                        "concepts_hit": sweep_sources + ["Range Map"],
                        "range_box": rng_box, "trendlines": tlines, "htf_zones": htf_zones,
                        "trigger_ts": int(safe_float(t_arr[i])),
                    }
            continue

        # OB & FVG Extraction from CHoCH leg
        ob_lo = float(l[sweep_idx])
        ob_hi = float(max(o[sweep_idx], c[sweep_idx]))
        for k in range(choch_idx - 1, sweep_idx - 1, -1):
            if side == "LONG" and c[k] < o[k]:
                ob_lo, ob_hi = float(l[k]), float(o[k])
                break
            if side == "SHORT" and c[k] > o[k]:
                ob_lo, ob_hi = float(o[k]), float(h[k])
                break

        fvg_lo, fvg_hi = 0.0, 0.0
        for k in range(max(2, sweep_idx), min(choch_idx + 1, i)):
            if side == "LONG" and l[k + 1] > h[k - 1] and (l[k + 1] - h[k - 1]) >= 0.15 * atr[k]:
                fvg_lo, fvg_hi = float(h[k - 1]), float(l[k + 1])
                break
            if side == "SHORT" and h[k + 1] < l[k - 1] and (l[k - 1] - h[k + 1]) >= 0.15 * atr[k]:
                fvg_lo, fvg_hi = float(h[k + 1]), float(l[k - 1])
                break

        if fvg_lo > 0 and fvg_hi > fvg_lo:
            sniper_zone_mid = 0.5 * (fvg_lo + fvg_hi)
            zone_lo, zone_hi = min(ob_lo, fvg_lo), max(ob_hi, fvg_hi)
        else:
            sniper_zone_mid = ob_hi if side == "LONG" else ob_lo
            zone_lo, zone_hi = ob_lo, ob_hi

        sl_px = (sweep_extreme - 0.16 * cur_atr) if side == "LONG" else (sweep_extreme + 0.16 * cur_atr)
        if (side == "LONG" and sniper_zone_mid <= sl_px * 1.003) or (side == "SHORT" and sniper_zone_mid >= sl_px * 0.997):
            sniper_zone_mid = 0.5 * (cur_px + sl_px)

        pat_ok, pat_name = detect_candlestick_pattern(df, i, side)
        tapped_zone = (
            (l[i] <= zone_hi * 1.004 and c[i] >= zone_lo * 0.996)
            if side == "LONG"
            else (h[i] >= zone_lo * 0.996 and c[i] <= zone_hi * 1.004)
        )

        risk_from_zone = abs(sniper_zone_mid - sl_px)
        if ((cur_px - sniper_zone_mid) * s) > (1.5 * risk_from_zone):
            continue

        concepts = list(sweep_sources) + ["Range Map", "CHoCH Body Close", "Order Block (OB)"]
        if fvg_lo > 0:
            concepts.append("Fair Value Gap (FVG)")

        if tapped_zone and pat_ok and i >= choch_idx:
            passive_off = min(cur_px * 0.0012, max(cur_px * 0.0004, 0.06 * cur_atr))
            entry_px = round((cur_px - passive_off) if side == "LONG" else (cur_px + passive_off), 8)
            tp_px, rr_val, tp_lbl = _compute_perfect_single_exit(side, entry_px, sl_px, "SWEEP_CHOCH")
            if tp_px <= 0:
                continue
            concepts.append(f"Candle: {pat_name}")
            return {
                "mode": mode, "stage": "TRIGGERED", "setup_type": "SWEEP_CHOCH_OB_FVG",
                "side": side, "entry_px": entry_px, "sl_px": round(sl_px, 8),
                "tp_px": tp_px, "rr_ratio": rr_val, "tp_reason": tp_lbl,
                "sweep_px": round(sweep_extreme, 8), "choch_px": round(choch_level, 8),
                "choch_ts": int(safe_float(t_arr[choch_idx])),
                "ob_low": round(ob_lo, 8), "ob_high": round(ob_hi, 8),
                "fvg_low": round(fvg_lo, 8), "fvg_high": round(fvg_hi, 8),
                "candle_pattern": pat_name, "concepts_hit": concepts,
                "range_box": rng_box, "trendlines": tlines, "htf_zones": htf_zones,
                "trigger_ts": int(safe_float(t_arr[i])),
            }
        elif (i - choch_idx) <= 4:
            entry_px = round(sniper_zone_mid, 8)
            if (side == "LONG" and cur_px > entry_px) or (side == "SHORT" and cur_px < entry_px):
                tp_px, rr_val, tp_lbl = _compute_perfect_single_exit(side, entry_px, sl_px, "SWEEP_CHOCH")
                if tp_px > 0:
                    return {
                        "mode": mode, "stage": "ARMED", "setup_type": "SWEEP_CHOCH_OB_FVG",
                        "side": side, "entry_px": entry_px, "sl_px": round(sl_px, 8),
                        "tp_px": tp_px, "rr_ratio": rr_val, "tp_reason": tp_lbl,
                        "sweep_px": round(sweep_extreme, 8), "choch_px": round(choch_level, 8),
                        "choch_ts": int(safe_float(t_arr[choch_idx])),
                        "ob_low": round(ob_lo, 8), "ob_high": round(ob_hi, 8),
                        "fvg_low": round(fvg_lo, 8), "fvg_high": round(fvg_hi, 8),
                        "candle_pattern": "Limit Armed on OB/FVG", "concepts_hit": concepts,
                        "range_box": rng_box, "trendlines": tlines, "htf_zones": htf_zones,
                        "trigger_ts": int(safe_float(t_arr[i])),
                    }

    # ==================== PATH 2: TIGHT RANGE BREAKOUT -> BREAKER RETEST ====================
    if rng_box["is_tight"]:
        for side in ("LONG", "SHORT"):
            brk_idx = -1
            for k in range(max(5, i - 5), i):
                if side == "LONG" and c[k] > rng_box["high"] and c[k - 1] <= rng_box["high"] and v[k] >= vavg[k] * 1.35:
                    brk_idx = k
                    break
                if side == "SHORT" and c[k] < rng_box["low"] and c[k - 1] >= rng_box["low"] and v[k] >= vavg[k] * 1.35:
                    brk_idx = k
                    break
            if brk_idx == -1:
                continue

            brk_lvl = rng_box["high"] if side == "LONG" else rng_box["low"]
            retested = (l[i] <= brk_lvl * 1.004 and c[i] > brk_lvl) if side == "LONG" else (h[i] >= brk_lvl * 0.996 and c[i] < brk_lvl)
            pat_ok, pat_name = detect_candlestick_pattern(df, i, side)
            if retested and pat_ok:
                sl_px = (min(float(l[i]), float(l[brk_idx])) - 0.20 * cur_atr) if side == "LONG" else (max(float(h[i]), float(h[brk_idx])) + 0.20 * cur_atr)
                passive_off = min(cur_px * 0.0012, max(cur_px * 0.0004, 0.06 * cur_atr))
                entry_px = round((cur_px - passive_off) if side == "LONG" else (cur_px + passive_off), 8)
                tp_px, rr_val, tp_lbl = _compute_perfect_single_exit(side, entry_px, sl_px, "BREAKOUT_RETEST")
                if tp_px > 0:
                    return {
                        "mode": mode, "stage": "TRIGGERED", "setup_type": "RANGE_BREAKOUT_RETEST",
                        "side": side, "entry_px": entry_px, "sl_px": round(sl_px, 8),
                        "tp_px": tp_px, "rr_ratio": rr_val, "tp_reason": tp_lbl,
                        "sweep_px": round(brk_lvl, 8), "choch_px": round(brk_lvl, 8),
                        "choch_ts": int(safe_float(t_arr[brk_idx])),
                        "ob_low": round(brk_lvl * 0.998, 8), "ob_high": round(brk_lvl * 1.002, 8),
                        "fvg_low": 0.0, "fvg_high": 0.0,
                        "candle_pattern": pat_name,
                        "concepts_hit": ["Tight Range", "Volume Breakout", "Breaker Retest", f"Candle: {pat_name}"],
                        "range_box": rng_box, "trendlines": tlines, "htf_zones": htf_zones,
                        "trigger_ts": int(safe_float(t_arr[i])),
                    }

    return None


# ==================== SINGLE-EXIT BAR-BY-BAR BACKTESTER ====================
def backtest_sniper_on_df(df: pd.DataFrame, htf_df: pd.DataFrame | None, mode: str, sym: str, turnover_usd: float) -> dict:
    n = len(df)
    if n < 120:
        return {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0, "exp_r": 0.0, "avg_win_spot": 0.0}

    highs, lows, closes, times = df["high"].values, df["low"].values, df["close"].values, df["time"].values
    max_hold = MAX_HOLD_BARS_15M if mode == "DAILY" else MAX_HOLD_BARS_1H
    htf_label = "4H" if mode == "DAILY" else "1D"

    slip = 0.00025 if turnover_usd >= 30_000_000 else 0.00050
    cost_win = MAKER_FEE_PER_SIDE + MAKER_FEE_PER_SIDE + 0.0001
    cost_loss = MAKER_FEE_PER_SIDE + TAKER_FEE_PER_SIDE + slip

    wins = losses = 0
    gross_win = gross_loss = net_sum = r_sum = win_spot_sum = 0.0

    i = 75
    end_idx = n - 4
    while i < end_idx:
        htf_zones = detect_htf_sd_zones(htf_df, htf_label, float(closes[i]), max_end_ts=int(times[i]))
        setup = analyze_smc_sniper_at_bar(df, i, htf_zones, mode, sym)
        if not setup or setup["stage"] not in ("TRIGGERED", "ARMED"):
            i += 1
            continue

        side, entry, sl, tp = setup["side"], setup["entry_px"], setup["sl_px"], setup["tp_px"]
        risk_pct = abs(entry - sl) / max(1e-9, entry)
        s = 1 if side == "LONG" else -1

        fill_bar = -1
        wait_bars = 3 if setup["stage"] == "TRIGGERED" else 6
        for k in range(i + 1, min(i + 1 + wait_bars, n - 1)):
            if side == "LONG":
                if lows[k] <= entry and lows[k] > sl:
                    fill_bar = k
                    break
                if highs[k] >= tp or lows[k] <= sl:
                    break
            else:
                if highs[k] >= entry and highs[k] < sl:
                    fill_bar = k
                    break
                if lows[k] <= tp or highs[k] >= sl:
                    break

        if fill_bar == -1:
            i += 2
            continue

        exit_bar = min(fill_bar + max_hold, n - 2)
        outcome_ret = None
        for k in range(fill_bar + 1, exit_bar + 1):
            if side == "LONG":
                if lows[k] <= sl:
                    outcome_ret = ((sl - entry) / entry) - cost_loss
                    exit_bar = k
                    break
                if highs[k] >= tp:
                    outcome_ret = ((tp - entry) / entry) - cost_win
                    exit_bar = k
                    break
            else:
                if highs[k] >= sl:
                    outcome_ret = ((entry - sl) / entry) - cost_loss
                    exit_bar = k
                    break
                if lows[k] <= tp:
                    outcome_ret = ((entry - tp) / entry) - cost_win
                    exit_bar = k
                    break

        if outcome_ret is None:
            raw_r = ((closes[exit_bar] - entry) / entry) * s
            outcome_ret = raw_r - cost_loss

        pnl_pct = outcome_ret * 100.0
        net_sum += pnl_pct
        r_sum += outcome_ret / max(1e-6, risk_pct)
        if pnl_pct > 0.0:
            wins += 1
            gross_win += pnl_pct
            win_spot_sum += pnl_pct
        else:
            losses += 1
            gross_loss += abs(pnl_pct)

        i = exit_bar + 1

    total = wins + losses
    wr = round((wins / total) * 100.0, 1) if total else 0.0
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (3.5 if gross_win > 0 else 0.0)
    exp_r = round(r_sum / total, 2) if total else 0.0
    avg_win_spot = round(win_spot_sum / wins, 2) if wins else 0.0
    return {
        "trades": total, "wins": wins, "losses": losses,
        "win_rate": wr, "pf": pf, "net_pct": round(net_sum, 2),
        "exp_r": exp_r, "avg_win_spot": avg_win_spot,
    }


def evaluate_btc_and_squeeze_guards(ticker_map: dict, df_btc_1h: pd.DataFrame | None, fg: dict, news: dict) -> tuple[dict, dict]:
    if df_btc_1h is None or len(df_btc_1h) < 30:
        btc_g = {"status": "NEUTRAL", "label": "BTC Guard: Clear", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": "--", "change_1h_pct": 0.0, "trend_4h": "NEUTRAL"}
    else:
        r, prev = df_btc_1h.iloc[-2], df_btc_1h.iloc[-3]
        c_now = safe_float(r["close"])
        c_prev = safe_float(prev["close"], c_now)
        c_3h = safe_float(df_btc_1h.iloc[-5]["close"], c_now)
        chg_1h = round(((c_now - c_prev) / max(1e-9, c_prev)) * 100.0, 2)
        chg_3h = round(((c_now - c_3h) / max(1e-9, c_3h)) * 100.0, 2)
        df4 = resample_tf(df_btc_1h, 14400)
        t4h = "NEUTRAL"
        if df4 is not None and len(df4) >= 25:
            if df4["close"].iloc[-2] > df4["ema20"].iloc[-2] > df4["ema50"].iloc[-2]:
                t4h = "BULL"
            elif df4["close"].iloc[-2] < df4["ema20"].iloc[-2] < df4["ema50"].iloc[-2]:
                t4h = "BEAR"
        if chg_1h <= -1.2 or chg_3h <= -2.4:
            btc_g = {"status": "BEAR_DUMP", "label": f"BTC Dump ({chg_1h:+.2f}% 1H) | Alt LONGs Paused", "block_alt_longs": True, "block_alt_shorts": False, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}
        elif chg_1h >= 1.2 or chg_3h >= 2.4:
            btc_g = {"status": "BULL_PUMP", "label": f"BTC Pump ({chg_1h:+.2f}% 1H) | Alt SHORTs Paused", "block_alt_longs": False, "block_alt_shorts": True, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}
        else:
            btc_g = {"status": "NEUTRAL", "label": f"BTC Clear ({t4h} 4H | {chg_1h:+.2f}% 1H)", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}

    fg_val = int(safe_float(fg.get("value"), 50))
    nreg = news.get("regime", "NEUTRAL")
    sq_g = {"block_shorts": False, "block_longs": False, "label": "Squeeze Guard: Clear"}
    if fg_val <= 15 and (nreg == "FAST_MOMENTUM" or btc_g["change_1h_pct"] > -0.60):
        sq_g = {"block_shorts": True, "block_longs": False, "label": f"Short-Squeeze Guard (F&G {fg_val} + {nreg}): Alt SHORTs Paused"}
    elif fg_val >= 85 and (nreg == "MARKET_BREAK" or btc_g["change_1h_pct"] < 0.60):
        sq_g = {"block_shorts": False, "block_longs": True, "label": f"Euphoria Guard (F&G {fg_val} + {nreg}): Alt LONGs Paused"}
    return btc_g, sq_g


def enrich_card(setup: dict, sym: str, tinfo: dict, bt: dict, btc_g: dict, sq_g: dict, session_info: dict) -> dict:
    side, entry, sl, tp, rr = setup["side"], setup["entry_px"], setup["sl_px"], setup["tp_px"], setup["rr_ratio"]
    sl_pct = abs(entry - sl) / max(1e-9, entry)
    tp_pct = abs(tp - entry) / max(1e-9, entry)

    lev = 3 if sl_pct <= 0.055 else 2
    pos_usd = 10.0 * lev
    fee_usd = pos_usd * (MAKER_FEE_PER_SIDE + MAKER_FEE_PER_SIDE)
    est_profit_10 = max(0.0, (pos_usd * tp_pct) - fee_usd)
    est_roe_pct = (est_profit_10 / 10.0) * 100.0

    is_btc = sym.startswith("BTC")
    btc_ok = is_btc or not ((side == "LONG" and btc_g["block_alt_longs"]) or (side == "SHORT" and btc_g["block_alt_shorts"]))
    sq_ok = is_btc or not ((side == "SHORT" and sq_g["block_shorts"]) or (side == "LONG" and sq_g["block_longs"]))
    bt_ok = (bt["trades"] < 2) or (bt["pf"] >= 1.15)
    liq_min = MIN_DAILY_TURNOVER_USD if setup["mode"] == "DAILY" else MIN_SWING_TURNOVER_USD
    liq_ok = tinfo["turnover_usd"] >= liq_min and tinfo["oi_usd"] >= MIN_OI_USD and tinfo["spread_pct"] <= MAX_SPREAD_PCT

    checks = [
        {"label": "Liquidity & Spread", "passed": liq_ok, "detail": f"Vol ${tinfo['turnover_usd']/1e6:.1f}M | OI ${tinfo['oi_usd']/1e6:.1f}M | Spread {tinfo['spread_pct']:.3f}%"},
        {"label": "SMC Sequence", "passed": setup["stage"] in ("TRIGGERED", "ARMED"), "detail": " -> ".join(setup["concepts_hit"])},
        {"label": "1 Perfect Exit (DOL)", "passed": rr >= (DAILY_MIN_RR if setup["mode"] == "DAILY" else SWING_MIN_RR), "detail": f"{setup['tp_reason']} (1:{rr} R:R | +{tp_pct*100:.1f}% Spot)"},
        {"label": "Tight Sweep SL", "passed": True, "detail": f"SL {fmt_price(sl)} ({sl_pct*100:.2f}% beyond sweep wick)"},
        {"label": "BTC & Squeeze Guards", "passed": (btc_ok and sq_ok), "detail": "Guards clear" if (btc_ok and sq_ok) else f"{btc_g['label']} / {sq_g['label']}"},
        {"label": "Backtest Expectancy", "passed": bt_ok, "detail": f"{bt['wins']}W/{bt['losses']}L | WR {bt['win_rate']}% | PF {bt['pf']} | Exp {bt['exp_r']:+.2f}R"},
    ]
    score = sum(1 for ch in checks if ch["passed"])
    qualified = bool(setup["stage"] in ("TRIGGERED", "ARMED") and liq_ok and btc_ok and sq_ok and bt_ok)

    tf_label = "15m" if setup["mode"] == "DAILY" else "1H"
    plan_steps = [
        f"Place Post-Only Maker Limit {side} at {fmt_price(entry)} ({lev}x Isolated).",
        f"Set hard Stop-Loss at {fmt_price(sl)} ({sl_pct*100:.2f}% risk beyond sweep wick).",
        f"Set 1 Single Perfect Exit at {fmt_price(tp)} ({setup['tp_reason']}, +{tp_pct*100:.1f}% spot = +{est_roe_pct:.0f}% ROE at {lev}x). Optional: shift SL to entry halfway to TP.",
    ]

    return {
        "id": f"{setup['mode']}_{sym}_{setup['trigger_ts']}",
        "symbol": sym, "mode": setup["mode"], "tf": tf_label,
        "stage": setup["stage"], "setup_type": setup["setup_type"], "side": side,
        "qualified": qualified, "score": score, "score_str": f"{score}/6",
        "price": fmt_price(tinfo["mark_price"]),
        "entry_px": entry, "sl_px": sl, "tp_px": tp,
        "entry_str": fmt_price(entry), "sl_str": fmt_price(sl), "tp_str": fmt_price(tp),
        "sl_pct": round(sl_pct * 100.0, 2), "tp_pct": round(tp_pct * 100.0, 2),
        "rr_ratio": rr, "tp_reason": setup["tp_reason"],
        "leverage": lev, "leverage_str": f"{lev}x",
        "est_profit_on_10": round(est_profit_10, 2), "est_roe_pct": round(est_roe_pct, 1),
        "sweep_px": setup["sweep_px"], "choch_px": setup["choch_px"], "choch_ts": setup["choch_ts"],
        "ob_low": setup["ob_low"], "ob_high": setup["ob_high"],
        "fvg_low": setup["fvg_low"], "fvg_high": setup["fvg_high"],
        "candle_pattern": setup["candle_pattern"], "concepts_hit": setup["concepts_hit"],
        "range_box": setup["range_box"], "trendlines": setup["trendlines"], "htf_zones": setup["htf_zones"],
        "checklist": checks, "plan_steps": plan_steps, "bt": bt,
        "turnover_usd": tinfo["turnover_usd"], "oi_usd": tinfo["oi_usd"],
        "spread_pct": tinfo["spread_pct"], "funding_pct": round(tinfo["funding_rate"] * 100.0, 4),
        "trigger_ts": setup["trigger_ts"], "trigger_time_ist": ts_to_ist_str(setup["trigger_ts"]),
        "why_sniper": (
            f"{setup['stage']} {side} ({tf_label}): {' -> '.join(setup['concepts_hit'])}. "
            f"1 Perfect Exit at {fmt_price(tp)} ({setup['tp_reason']}, 1:{rr} R:R, +{tp_pct*100:.1f}% spot / +{est_roe_pct:.0f}% ROE at {lev}x)."
        ),
    }


def update_backend_journal(journal: dict, ticker_map: dict, new_cards: list[dict]):
    trades = journal.setdefault("sniper_trades", [])
    now_ts = int(time.time())
    for tr in trades:
        if tr.get("status") != "OPEN":
            continue
        tinfo = ticker_map.get(tr["symbol"], {})
        px = safe_float(tinfo.get("mark_price"))
        entry, sl, tp = safe_float(tr["entry_px"]), safe_float(tr["sl_px"]), safe_float(tr["tp_px"])
        if px <= 0 or entry <= 0:
            continue
        s = 1 if tr["side"] == "LONG" else -1
        raw_ret = ((px - entry) / entry) * s
        tr["floating_pnl_pct"] = round((raw_ret - 0.00083) * 100.0, 2)

        hit_tp = (px >= tp) if s == 1 else (px <= tp)
        hit_sl = (px <= sl) if s == 1 else (px >= sl)
        max_h = 24.0 if tr.get("mode") == "DAILY" else 120.0
        age_h = (now_ts - int(safe_float(tr.get("opened_ts"), now_ts))) / 3600.0

        if hit_tp:
            tr["status"] = "WIN"
            tr["pnl_pct"] = round((((tp - entry) / entry) * s - 0.00057) * 100.0, 2)
            tr["closed_at"] = now_ist_str()
        elif hit_sl:
            tr["status"] = "LOSS"
            tr["pnl_pct"] = round((((sl - entry) / entry) * s - 0.00120) * 100.0, 2)
            tr["closed_at"] = now_ist_str()
        elif age_h >= max_h:
            tr["status"] = "WIN" if raw_ret > 0.001 else "LOSS"
            tr["pnl_pct"] = round((raw_ret - 0.00110) * 100.0, 2)
            tr["closed_at"] = now_ist_str()

    open_tr = [t for t in trades if t.get("status") == "OPEN"]
    open_keys = {(t["symbol"], t["mode"]) for t in open_tr}
    for card in new_cards:
        if len(open_tr) >= 4:
            break
        if not card["qualified"] or card["stage"] != "TRIGGERED":
            continue
        key = (card["symbol"], card["mode"])
        if key in open_keys:
            continue
        rec = {
            "id": card["id"], "symbol": card["symbol"], "mode": card["mode"], "tf": card["tf"],
            "side": card["side"], "entry_px": card["entry_px"], "sl_px": card["sl_px"], "tp_px": card["tp_px"],
            "rr_ratio": card["rr_ratio"], "tp_reason": card["tp_reason"],
            "opened_ts": now_ts, "opened_at": now_ist_str(), "opened_date": today_ist_date_str(),
            "status": "OPEN", "floating_pnl_pct": 0.0, "pnl_pct": 0.0
        }
        trades.append(rec)
        open_tr.append(rec)
        open_keys.add(key)


def run_cli_backtest(top_n: int = 20):
    print(f"Running Dual-Section Single-Exit SMC Backtest across top {top_n} liquid crypto pairs...")
    symbols, ticker_map = fetch_delta_universe(top_n)
    agg = {
        "DAILY": {"trades": 0, "wins": 0, "losses": 0, "net": 0.0, "r_sum": 0.0, "w_spot": 0.0},
        "SWING": {"trades": 0, "wins": 0, "losses": 0, "net": 0.0, "r_sum": 0.0, "w_spot": 0.0},
    }
    scanned = 0
    for sym in symbols:
        tinfo = ticker_map[sym]
        if tinfo["turnover_usd"] < MIN_SWING_TURNOVER_USD:
            continue
        df15 = fetch_candles(sym, "15m", DAILY_15M_HOURS, min_bars=180)
        df1h = fetch_candles(sym, "1h", SWING_1H_HOURS, min_bars=240)
        if df15 is None or df1h is None:
            continue
        scanned += 1
        df4h = resample_tf(df1h, 14400)
        df1d = resample_tf(df1h, 86400)

        res_d = backtest_sniper_on_df(df15, df4h, "DAILY", sym, tinfo["turnover_usd"])
        res_s = backtest_sniper_on_df(df1h, df1d, "SWING", sym, tinfo["turnover_usd"])
        for key, res in (("DAILY", res_d), ("SWING", res_s)):
            a = agg[key]
            a["trades"] += res["trades"]
            a["wins"] += res["wins"]
            a["losses"] += res["losses"]
            a["net"] += res["net_pct"]
            a["r_sum"] += res["exp_r"] * res["trades"]
            a["w_spot"] += res["avg_win_spot"] * res["wins"]
        time.sleep(0.04)

    print(f"\nAPEX SNIPER v2 Backtest ({scanned} liquid pairs | 1 Entry -> 1 SL -> 1 Perfect Exit):")
    print(f"{'Section':28s} | {'Trades':6s} | {'W / L':9s} | {'WinRate':7s} | {'Exp(R)':7s} | {'AvgWin(3x)':10s} | {'NetSpot%':8s}")
    print("-" * 94)
    for key, label in (("DAILY", "Section 1: Daily Sniper 15m"), ("SWING", "Section 2: Big Rally 1H")):
        a = agg[key]
        wr = (a["wins"] / a["trades"] * 100.0) if a["trades"] else 0.0
        exp_r = (a["r_sum"] / a["trades"]) if a["trades"] else 0.0
        avg_w_3x = ((a["w_spot"] / a["wins"]) * 3.0) if a["wins"] else 0.0
        print(f"{label:28s} | {a['trades']:6d} | {a['wins']:3d} / {a['losses']:3d} | {wr:6.1f}% | {exp_r:+6.2f}R | +{avg_w_3x:7.1f}%  | {a['net']:+7.2f}%")


def main():
    parser = argparse.ArgumentParser(description="APEX SNIPER v2 — Dual-Section Single-Exit SMC Engine")
    parser.add_argument("--backtest", action="store_true", help="Run 15m Daily & 1H Big Rally backtest report")
    parser.add_argument("--top", type=int, default=20, help="Number of coins to backtest")
    args = parser.parse_args()

    if args.backtest:
        run_cli_backtest(args.top)
        return

    journal = load_journal()
    fg = fetch_fear_greed()
    news = fetch_live_news_filter()
    session_info = get_session_info()
    symbols, ticker_map = fetch_delta_universe(MAX_COINS_TO_SCAN)

    df_btc_1h = fetch_candles("BTCUSD", "1h", SWING_1H_HOURS, min_bars=120) if "BTCUSD" in ticker_map else None
    btc_guard, squeeze_guard = evaluate_btc_and_squeeze_guards(ticker_map, df_btc_1h, fg, news)

    daily_cards, swing_cards, radar_watch, all_coins_summary = [], [], [], []
    coin_charts_15m, coin_charts_1h = {}, {}

    bt_summary = {
        "DAILY": {"trades": 0, "wins": 0, "losses": 0, "net_pct": 0.0, "r_sum": 0.0},
        "SWING": {"trades": 0, "wins": 0, "losses": 0, "net_pct": 0.0, "r_sum": 0.0},
    }

    for sym in symbols:
        tinfo = ticker_map[sym]
        df1h = df_btc_1h.copy() if (sym == "BTCUSD" and df_btc_1h is not None) else fetch_candles(sym, "1h", SWING_1H_HOURS, min_bars=180)
        df15 = fetch_candles(sym, "15m", DAILY_15M_HOURS, min_bars=150)
        if df1h is None or df15 is None:
            continue

        df4h = resample_tf(df1h, 14400)
        df1d = resample_tf(df1h, 86400)

        coin_charts_15m[sym] = extract_recent_bars(df15, 110)
        coin_charts_1h[sym] = extract_recent_bars(df1h, 110)

        i15, i1h = len(df15) - 2, len(df1h) - 2
        cur_px = safe_float(df15["close"].iloc[i15]) or tinfo["mark_price"]

        htf_daily_zones = detect_htf_sd_zones(df4h, "4H", cur_px) + detect_htf_sd_zones(df1h.tail(160), "1H", cur_px)
        htf_swing_zones = detect_htf_sd_zones(df1d, "1D", cur_px) + detect_htf_sd_zones(df4h, "4H", cur_px)

        setup_d = analyze_smc_sniper_at_bar(df15, i15, htf_daily_zones, "DAILY", sym)
        setup_s = analyze_smc_sniper_at_bar(df1h, i1h, htf_swing_zones, "SWING", sym)

        run_bt = (setup_d is not None) or (setup_s is not None) or (len(all_coins_summary) < 12)
        bt_d = backtest_sniper_on_df(df15, df4h, "DAILY", sym, tinfo["turnover_usd"]) if run_bt else {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0, "exp_r": 0.0, "avg_win_spot": 0.0}
        bt_s = backtest_sniper_on_df(df1h, df1d, "SWING", sym, tinfo["turnover_usd"]) if run_bt else {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0, "exp_r": 0.0, "avg_win_spot": 0.0}

        for k_mode, bt_obj in (("DAILY", bt_d), ("SWING", bt_s)):
            b = bt_summary[k_mode]
            b["trades"] += bt_obj["trades"]
            b["wins"] += bt_obj["wins"]
            b["losses"] += bt_obj["losses"]
            b["net_pct"] += bt_obj["net_pct"]
            b["r_sum"] += bt_obj["exp_r"] * bt_obj["trades"]

        card_d = enrich_card(setup_d, sym, tinfo, bt_d, btc_guard, squeeze_guard, session_info) if setup_d else None
        card_s = enrich_card(setup_s, sym, tinfo, bt_s, btc_guard, squeeze_guard, session_info) if setup_s else None

        if card_d:
            if card_d["stage"] in ("TRIGGERED", "ARMED"):
                daily_cards.append(card_d)
            else:
                radar_watch.append(card_d)
        if card_s:
            if card_s["stage"] in ("TRIGGERED", "ARMED"):
                swing_cards.append(card_s)
            else:
                radar_watch.append(card_s)

        rng_1h = detect_range_box(df1h, i1h, lookback=64)
        tl_1h = detect_trendline_liquidity(df1h, i1h, lookback=64)
        best_card = card_d or card_s
        all_coins_summary.append({
            "symbol": sym, "price": fmt_price(tinfo["mark_price"]),
            "turnover_usd": tinfo["turnover_usd"], "oi_usd": tinfo["oi_usd"],
            "stage": best_card["stage"] if best_card else "WAIT",
            "mode": best_card["mode"] if best_card else "DAILY",
            "side": best_card["side"] if best_card else "NEUTRAL",
            "rr_ratio": best_card["rr_ratio"] if best_card else 0.0,
            "est_roe_pct": best_card["est_roe_pct"] if best_card else 0.0,
            "summary": best_card["why_sniper"] if best_card else f"1H Range {fmt_price(rng_1h['low'])} - {fmt_price(rng_1h['high'])} ({rng_1h['range_pct']}%). Watching for Sweep + CHoCH.",
            "active_card": best_card, "range_box": rng_1h, "trendlines": tl_1h, "htf_zones": htf_swing_zones,
        })
        time.sleep(0.03)

    def _cap_section(cards: list[dict], max_total: int) -> list[dict]:
        cards.sort(key=lambda x: (x["qualified"], x["stage"] == "TRIGGERED", x["score"], x["rr_ratio"], x["turnover_usd"]), reverse=True)
        out = []
        lc = sc = 0
        for c in cards:
            if len(out) >= max_total:
                break
            if c["side"] == "LONG" and lc < MAX_PER_DIR:
                out.append(c)
                lc += 1
            elif c["side"] == "SHORT" and sc < MAX_PER_DIR:
                out.append(c)
                sc += 1
        return out

    final_daily = _cap_section(daily_cards, MAX_DAILY_ACTIVE_CARDS)
    final_swing = _cap_section(swing_cards, MAX_SWING_ACTIVE_CARDS)
    radar_watch.sort(key=lambda x: (x["score"], x["rr_ratio"], x["turnover_usd"]), reverse=True)
    radar_watch = radar_watch[:8]

    all_coins_summary.sort(key=lambda x: (x["stage"] == "TRIGGERED", x["stage"] == "ARMED", x["stage"] == "SWEEPING", x["turnover_usd"]), reverse=True)

    update_backend_journal(journal, ticker_map, final_daily + final_swing)
    save_journal(journal)

    bt_stats = {}
    for k_mode, b in bt_summary.items():
        wr = round((b["wins"] / b["trades"]) * 100.0, 1) if b["trades"] else 0.0
        exp_r = round(b["r_sum"] / b["trades"], 2) if b["trades"] else 0.0
        bt_stats[k_mode] = {
            "trades": b["trades"], "wins": b["wins"], "losses": b["losses"],
            "win_rate": wr, "exp_r": exp_r, "net_pct": round(b["net_pct"], 2)
        }

    any_warn = btc_guard["block_alt_longs"] or btc_guard["block_alt_shorts"] or squeeze_guard["block_shorts"] or squeeze_guard["block_longs"]
    market_status = {
        "level": "PAUSED" if news["regime"] == "MARKET_BREAK" else ("CAUTION" if any_warn else "READY"),
        "title": squeeze_guard["label"] if (squeeze_guard["block_shorts"] or squeeze_guard["block_longs"]) else news["regime_label"],
        "detail": f"{btc_guard['label']} | {session_info['session']} | F&G: {fg['value']} ({fg['label']})",
    }

    dashboard = {
        "engine": "APEX SNIPER v2",
        "updated_ist": now_ist_str(),
        "scanned_coins": len(all_coins_summary),
        "fear_greed": fg, "news_guard": news, "btc_guard": btc_guard,
        "squeeze_guard": squeeze_guard, "session_info": session_info, "market_status": market_status,
        "daily_sniper": final_daily, "big_rally_swing": final_swing,
        "radar_watching": radar_watch, "all_coins": all_coins_summary,
        "coin_charts_15m": coin_charts_15m, "coin_charts_1h": coin_charts_1h,
        "backtest_summary": bt_stats,
        "journal_trades": list(reversed(journal.get("sniper_trades", [])[-60:])),
    }

    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2, default=_json_default), encoding="utf-8")
    print(
        f"Done [APEX SNIPER v2]. Scanned: {len(all_coins_summary)} clean crypto pairs | "
        f"Daily Sniper (15m): {len(final_daily)} | Big Rally Swing (1H): {len(final_swing)} | Watching Sweeps: {len(radar_watch)}"
    )


if __name__ == "__main__":
    main()
