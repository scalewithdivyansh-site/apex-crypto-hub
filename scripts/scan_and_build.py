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

# ==================== SETTINGS (ANTI-CHASE PULLBACK & SWEEP ENGINE) ====================
DELTA_BASE = "https://api.india.delta.exchange"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
JOURNAL_FILE = DATA_DIR / "journal.json"
DASHBOARD_FILE = DATA_DIR / "dashboard.json"

MAX_COINS_TO_SCAN = 80
LOOKBACK_HOURS = 720                 # 30 days of 1H candles (1 single Delta API call)
MIN_CANDLES_REQUIRED = 120
MIN_TOP_SIGNAL_TURNOVER_USD = 5_000_000.0
MIN_TOP_SIGNAL_ATR_PCT = 0.55        # Filter out flat/dead coins
MAX_TOP_SIGNAL_ATR_PCT = 4.50        # Filter out untradeable vertical spikes
MAX_ZERO_VOL_RATIO = 0.12            # Drop dead charts with >12% zero-volume bars

# Delta Exchange India fees (including 18% GST)
TAKER_FEE_PER_SIDE = 0.00059         # 0.05% + 18% GST
MAKER_FEE_PER_SIDE = 0.000236        # 0.02% + 18% GST
BASE_SLIPPAGE = 0.00035              # 3.5 bps realistic slippage on market/stop exits

# Anti-chase & Risk Geometry
MAX_DIST_EMA21_ATR = 1.35            # Never enter if price is >1.35 ATR past EMA21
MAX_DIST_VWAP_ATR = 1.60             # Never enter if price is >1.60 ATR past 24H VWAP
MAX_3H_MOVE_ATR = 2.00               # Never chase after a 2+ ATR 3-hour move
MAX_SIGNAL_BODY_ATR = 1.60           # Reject exhaustion spike candles

MIN_SL_PCT = 0.0045                  # 0.45% minimum SL (avoid wick noise)
MAX_SL_PCT_SCALP = 0.030             # 3.0% hard max SL for scalps
MAX_SL_PCT_SWING = 0.045             # 4.5% hard max SL for swings

MAX_LONGS_PER_SCAN = 2               # Correlated directional cap
MAX_SHORTS_PER_SCAN = 2
MAX_DAILY_FINAL_TRADES = 4
MAX_OPEN_JOURNAL_TRADES = 4
MAX_TRADE_HOLD_HOURS = 36
AUTO_REPLACE_WINDOW_DAYS = 30
AUTO_REPLACE_MIN_TRADES = 20

# Exclude tokenized stocks, ETFs, commodities, FX, and stablecoins
EXCLUDE_PREFIXES = (
    "SOXL", "SNDK", "XAUT", "PAXG", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN",
    "GOOGL", "META", "MSTR", "COIN", "SPY", "QQQ", "IWM", "GLD", "SLV", "SPX",
    "NDX", "USDC", "USDT", "DAI", "TUSD", "USDE", "FDUSD", "FRAX", "EUR", "GBP",
    "JPY", "AUD", "OIL", "WTI", "BRENT", "NATGAS", "XAU", "XAG"
)
EXCLUDE_KEYWORDS = ("ETF", "STOCK", "EQUITY", "GOLD", "SILVER", "INDEX", "COMMODITY")

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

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
    # Delta Exchange India lists tokenized equities/ETFs ending in BUSD (e.g. ORCLBUSD, TQQQBUSD)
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


def get_round_trip_cost(sym: str, turnover_usd: float = 0.0, maker_entry: bool = True) -> float:
    u = sym.upper()
    if u.startswith(("BTC", "ETH", "SOL")) or turnover_usd >= 50_000_000.0:
        slip = 0.00025
    elif turnover_usd >= 10_000_000.0:
        slip = 0.00045
    else:
        slip = 0.00075
    entry_fee = MAKER_FEE_PER_SIDE if maker_entry else TAKER_FEE_PER_SIDE
    exit_fee = TAKER_FEE_PER_SIDE
    return entry_fee + exit_fee + slip


def get_session_info() -> dict:
    hr_utc = now_utc().hour
    if 13 <= hr_utc < 21:
        return {"session": "US / NY High Liq", "tighten_gate": False}
    if 7 <= hr_utc < 13:
        return {"session": "London Session", "tighten_gate": False}
    return {"session": "Asia / Low Liq", "tighten_gate": True}


def load_journal() -> dict:
    if JOURNAL_FILE.exists():
        try:
            j = json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))
            j.setdefault("trades", [])
            j.setdefault("strategy_live_trades", [])
            j.setdefault("active_strategy_ids", [])
            j.setdefault("retired_strategies", [])
            j.setdefault("last_oi", {})
            return j
        except Exception:
            pass
    return {
        "trades": [],
        "strategy_live_trades": [],
        "active_strategy_ids": [],
        "retired_strategies": [],
        "last_oi": {},
    }


def save_journal(journal: dict):
    JOURNAL_FILE.write_text(json.dumps(journal, indent=2, default=_json_default), encoding="utf-8")


# ==================== LIVE NEWS IMPACT ENGINE (WITH RSS FALLBACK) ====================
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
        return "MARKET_BREAK", "Market Break (Bearish / Volatility Risk)"
    if bull_hit and not break_hit:
        return "FAST_MOMENTUM", "Fast Momentum (Bullish Catalyst)"
    if break_hit and bull_hit:
        return "MARKET_BREAK", "High Volatility Shock Risk"
    return "NEUTRAL", "Neutral Market Flow"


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
                    "title": title,
                    "source": source_name,
                    "url": link,
                    "age": "Recent",
                    "impact_code": code,
                    "impact_label": label,
                    "recent": True,
                })
            if out:
                break
        except Exception:
            continue
    return out


def fetch_live_news_filter() -> dict:
    headlines = []
    fast_cnt = 0
    break_cnt = 0
    neutral_cnt = 0
    now_ts = int(time.time())
    cutoff = now_ts - (12 * 3600)

    try:
        r = requests.get("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", timeout=8).json()
        items = r.get("Data", [])[:15]
        for n in items:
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
        rss_items = _fetch_rss_fallback_headlines()
        for h in rss_items:
            if h["impact_code"] == "FAST_MOMENTUM":
                fast_cnt += 1
            elif h["impact_code"] == "MARKET_BREAK":
                break_cnt += 1
            else:
                neutral_cnt += 1
            headlines.append({k: v for k, v in h.items() if k != "recent"})

    if break_cnt >= 3 or (break_cnt >= 2 and break_cnt > fast_cnt):
        regime = "MARKET_BREAK"
        regime_label = "MARKET BREAK: High Volatility / Crash Risk"
        sentiment = "BEARISH"
    elif fast_cnt >= 3 or (fast_cnt >= 2 and fast_cnt > break_cnt):
        regime = "FAST_MOMENTUM"
        regime_label = "FAST MOMENTUM: Bullish News Tailwind"
        sentiment = "BULLISH"
    else:
        regime = "NEUTRAL"
        regime_label = "NEUTRAL: Clean Technical Conditions"
        sentiment = "NEUTRAL"

    return {
        "high_risk": regime == "MARKET_BREAK",
        "regime": regime,
        "regime_label": regime_label,
        "sentiment": sentiment,
        "fast_momentum_count": fast_cnt,
        "market_break_count": break_cnt,
        "neutral_count": neutral_cnt,
        "headlines": headlines[:10],
    }


# ==================== DELTA EXCHANGE LIVE DATA ====================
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
    return [s for s, _ in ranked[:limit]], ticker_map


def fetch_candles(symbol: str, hours: int = LOOKBACK_HOURS) -> pd.DataFrame | None:
    end_ts = int(time.time())
    start_ts = end_ts - (hours * 3600)
    try:
        r = requests.get(
            f"{DELTA_BASE}/v2/history/candles",
            params={"symbol": symbol, "resolution": "1h", "start": start_ts, "end": end_ts},
            timeout=14,
        ).json()
        rows = r.get("result", [])
        if len(rows) < MIN_CANDLES_REQUIRED:
            return None
        df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        # Reject dead or illiquid charts with too many zero-volume / flat bars
        tail48 = df.tail(48)
        zero_vol_ratio = float((tail48["volume"] <= 0).mean())
        flat_bar_ratio = float((tail48["high"] <= tail48["low"]).mean())
        if zero_vol_ratio > MAX_ZERO_VOL_RATIO or flat_bar_ratio > MAX_ZERO_VOL_RATIO:
            return None

        return add_indicators(df)
    except Exception:
        return None


def resample_tf(df: pd.DataFrame, bucket_sec: int) -> pd.DataFrame | None:
    if df is None or len(df) < 24 or "time" not in df.columns:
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
        return res if len(res) >= 8 else None
    except Exception:
        return None


def compute_4h_trend_series(df: pd.DataFrame) -> np.ndarray:
    """Compute leak-free 4H trend regime aligned to every 1H bar using only closed 4H candles."""
    n = len(df)
    trends = np.full(n, "NEUTRAL", dtype=object)
    df4 = resample_tf(df, 14400)
    if df4 is None or len(df4) < 25:
        return trends

    c4 = df4["close"]
    ema20_4h = c4.ewm(span=20, adjust=False).mean().values
    ema50_4h = c4.ewm(span=min(50, len(c4)), adjust=False).mean().values
    c4_vals = c4.values
    t4_vals = df4["time"].values

    t1 = pd.to_numeric(df["time"], errors="coerce").fillna(0).astype("int64").values
    if t1.max() > 10**12:
        t1 = t1 // 1000

    # Shift by 1 closed 4H bar (bar completes at t4 + 14400) to avoid lookahead bias
    t4_close = t4_vals + 14400
    idxs = np.searchsorted(t4_close, t1, side="right") - 1
    for i in range(n):
        j = int(idxs[i])
        if j >= 20:
            if c4_vals[j] > ema20_4h[j] and ema20_4h[j] > ema50_4h[j]:
                trends[i] = "BULL"
            elif c4_vals[j] < ema20_4h[j] and ema20_4h[j] < ema50_4h[j]:
                trends[i] = "BEAR"
    return trends


def evaluate_btc_guard(ticker_map: dict, df_btc: pd.DataFrame | None = None) -> dict:
    btc_sym = "BTCUSD" if "BTCUSD" in ticker_map else next((s for s in ticker_map if s.startswith("BTC")), None)
    if not btc_sym:
        return {
            "status": "NEUTRAL", "label": "BTC Guard: Neutral",
            "block_alt_longs": False, "block_alt_shorts": False,
            "btc_price": "--", "change_1h_pct": 0.0, "trend_4h": "NEUTRAL"
        }
    if df_btc is None:
        df_btc = fetch_candles(btc_sym, hours=LOOKBACK_HOURS)
    if df_btc is None or len(df_btc) < 40:
        return {
            "status": "NEUTRAL", "label": "BTC Guard: Neutral",
            "block_alt_longs": False, "block_alt_shorts": False,
            "btc_price": fmt_price(ticker_map[btc_sym]["mark_price"]), "change_1h_pct": 0.0, "trend_4h": "NEUTRAL"
        }

    t4h = str(df_btc["trend_4h"].iloc[-2]) if "trend_4h" in df_btc.columns else "NEUTRAL"
    r = df_btc.iloc[-2]
    prev = df_btc.iloc[-3]
    c_now = safe_float(r["close"])
    c_prev = safe_float(prev["close"], c_now)
    chg_1h = round(((c_now - c_prev) / max(1e-9, c_prev)) * 100.0, 2)
    chg_3h = round(((c_now - safe_float(df_btc.iloc[-5]["close"], c_now)) / max(1e-9, safe_float(df_btc.iloc[-5]["close"], c_now))) * 100.0, 2)

    if (t4h == "BEAR" and c_now < safe_float(r["ema50"])) or chg_1h <= -1.1 or chg_3h <= -2.2:
        return {
            "status": "BEAR_DUMP",
            "label": f"BTC Bear Guard ({chg_1h:+.2f}% 1H / {chg_3h:+.2f}% 3H) | Alt LONGs Paused",
            "block_alt_longs": True, "block_alt_shorts": False,
            "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h
        }
    if (t4h == "BULL" and c_now > safe_float(r["ema50"])) and (chg_1h >= 1.1 or chg_3h >= 2.2):
        return {
            "status": "BULL_BREAKOUT",
            "label": f"BTC Bull Guard ({chg_1h:+.2f}% 1H / {chg_3h:+.2f}% 3H) | Alt SHORTs Paused",
            "block_alt_longs": False, "block_alt_shorts": True,
            "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h
        }
    return {
        "status": "NEUTRAL",
        "label": f"BTC Clear ({t4h} 4H | {chg_1h:+.2f}% 1H)",
        "block_alt_longs": False, "block_alt_shorts": False,
        "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h
    }


def detect_unmitigated_zones_for_tf(tf_df: pd.DataFrame, tf_label: str, priority: int, cur_px: float) -> list[dict]:
    if tf_df is None or len(tf_df) < 8:
        return []
    o, h, l, c = tf_df["open"].values, tf_df["high"].values, tf_df["low"].values, tf_df["close"].values
    n = len(c)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values

    zones = []
    look_start = max(2, n - 45)
    for i in range(look_start, n - 2):
        a = max(1e-9, atr[i])
        if c[i] < o[i] and (c[i + 1] - o[i + 1]) >= 1.15 * a and c[i + 1] > h[i]:
            z_low, z_high = float(l[i]), float(max(o[i], h[i]))
            if not np.any(c[i + 2:] < z_low):
                zones.append({"tf": tf_label, "priority": priority, "kind": "DEMAND_OB", "side": "LONG", "low": round(z_low, 8), "high": round(z_high, 8), "label": f"{tf_label} DEMAND OB"})
        if c[i] > o[i] and (o[i + 1] - c[i + 1]) >= 1.15 * a and c[i + 1] < l[i]:
            z_low, z_high = float(min(o[i], l[i])), float(h[i])
            if not np.any(c[i + 2:] > z_high):
                zones.append({"tf": tf_label, "priority": priority, "kind": "SUPPLY_OB", "side": "SHORT", "low": round(z_low, 8), "high": round(z_high, 8), "label": f"{tf_label} SUPPLY OB"})

    for i in range(look_start + 1, n - 1):
        a = max(1e-9, atr[i])
        if l[i + 1] > h[i - 1] and (l[i + 1] - h[i - 1]) >= 0.25 * a:
            z_low, z_high = float(h[i - 1]), float(l[i + 1])
            if not np.any(c[i + 2:] < z_low):
                zones.append({"tf": tf_label, "priority": priority, "kind": "BULL_FVG", "side": "LONG", "low": round(z_low, 8), "high": round(z_high, 8), "label": f"{tf_label} BULL FVG"})
        if h[i + 1] < l[i - 1] and (l[i - 1] - h[i + 1]) >= 0.25 * a:
            z_low, z_high = float(h[i + 1]), float(l[i - 1])
            if not np.any(c[i + 2:] > z_high):
                zones.append({"tf": tf_label, "priority": priority, "kind": "BEAR_FVG", "side": "SHORT", "low": round(z_low, 8), "high": round(z_high, 8), "label": f"{tf_label} BEAR FVG"})

    demands = [z for z in zones if z["side"] == "LONG" and z["low"] <= cur_px * 1.04]
    supplies = [z for z in zones if z["side"] == "SHORT" and z["high"] >= cur_px * 0.96]
    demands.sort(key=lambda z: abs(cur_px - z["high"]))
    supplies.sort(key=lambda z: abs(cur_px - z["low"]))
    return demands[:1] + supplies[:1]


def extract_mtf_zones(df: pd.DataFrame, cur_px: float) -> list[dict]:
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

    for span in (8, 9, 13, 20, 21, 50, 100, 200):
        cols[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()
        cols[f"sma{span}"] = c.rolling(span).mean()

    sma20 = cols["sma20"]
    std20 = c.rolling(20).std().replace(0, 1e-9)
    cols["bb_u20"] = sma20 + 2.0 * std20
    cols["bb_l20"] = sma20 - 2.0 * std20
    bb_w = (cols["bb_u20"] - cols["bb_l20"]) / sma20.replace(0, 1e-9)
    cols["bb_w"] = bb_w
    cols["bb_w_avg"] = bb_w.rolling(24).mean()

    delta = c.diff()
    g14 = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l14 = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    cols["rsi14"] = 100.0 - (100.0 / (1.0 + g14 / l14))

    g7 = delta.clip(lower=0).ewm(alpha=1 / 7, adjust=False).mean()
    l7 = (-delta.clip(upper=0)).ewm(alpha=1 / 7, adjust=False).mean().replace(0, 1e-9)
    cols["rsi7"] = 100.0 - (100.0 / (1.0 + g7 / l7))

    rsi_min14 = cols["rsi14"].rolling(14).min()
    rsi_max14 = cols["rsi14"].rolling(14).max()
    cols["stoch_rsi"] = ((cols["rsi14"] - rsi_min14) / (rsi_max14 - rsi_min14).replace(0, 1e-9)) * 100.0

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    cols["macd_line"] = macd_line
    cols["macd_sig"] = macd_sig
    cols["macd_hist"] = macd_line - macd_sig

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

    for w in (6, 12, 16, 20, 24, 48, 96):
        cols[f"hi{w}"] = h.rolling(w).max().shift(1)
        cols[f"lo{w}"] = l.rolling(w).min().shift(1)

    tp = (h + l + c) / 3.0
    pv = (tp * v).rolling(24).sum()
    vv = v.rolling(24).sum().replace(0, 1e-9)
    cols["vwap24"] = pv / vv
    cols["vol_avg"] = v.rolling(20).mean()

    low_prev_min = l.rolling(12).min().shift(4)
    high_prev_max = h.rolling(12).max().shift(4)
    rsi_prev_min = cols["rsi14"].rolling(12).min().shift(4)
    rsi_prev_max = cols["rsi14"].rolling(12).max().shift(4)
    mh_prev_min = cols["macd_hist"].rolling(12).min().shift(4)
    mh_prev_max = cols["macd_hist"].rolling(12).max().shift(4)

    cols["bull_rsi_div"] = (l <= low_prev_min * 1.004) & (cols["rsi14"] > rsi_prev_min + 2.0) & (cols["rsi14"] < 50.0)
    cols["bear_rsi_div"] = (h >= high_prev_max * 0.996) & (cols["rsi14"] < rsi_prev_max - 2.0) & (cols["rsi14"] > 50.0)
    cols["bull_macd_div"] = (l <= low_prev_min * 1.004) & (cols["macd_hist"] > mh_prev_min) & (cols["macd_hist"] < 0)
    cols["bear_macd_div"] = (h >= high_prev_max * 0.996) & (cols["macd_hist"] < mh_prev_max) & (cols["macd_hist"] > 0)

    out = pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)
    out["trend_4h"] = compute_4h_trend_series(out)
    return out


def extract_recent_bars(df: pd.DataFrame, count: int = 100) -> list[dict]:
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


# ==================== ORTHOGONAL ANTI-CHASE STRATEGY CATALOG ====================
# 7 Active Orthogonal Strategies (5 Swing + 2 Scalp) + 2 Standby Replacement Strategies
ALL_STRATEGY_SPECS = [
    ("S1_TREND_PULLBACK", "4H Trend + EMA21/VWAP Pullback Sniper", "SWING", 1, "TREND_PULLBACK", "MASTER_CONFLUENCE", 1.0, 2.2,
     "Enters early on dips back into the 9-21 EMA / VWAP value zone inside a confirmed 4H trend, rejecting chased breakouts."),
    ("S2_LIQ_SWEEP_RECLAIM", "Liquidity Sweep + Reclaim + Div", "SWING", 2, "LIQ_SWEEP_RECLAIM", "SL_HUNT", 1.0, 2.2,
     "Catches stop-hunt sweeps beyond 16H swing highs/lows that snap back inside structure with wick rejection and RSI/MACD divergence."),
    ("S3_MTF_OB_FVG_RETEST", "MTF Supply/Demand + OB/FVG Retest", "SWING", 3, "MTF_OB_FVG_RETEST", "MTF_ZONES", 1.0, 2.3,
     "Enters when price retests an unmitigated 1D/4H/1H Order Block or Fair Value Gap and prints a clean reversal candle."),
    ("S4_MACD_VWAP_PULLBACK", "MACD + VWAP + RSI + 8/200 EMA Pullback", "SWING", 4, "MACD_VWAP_PULLBACK", "MACD_VWAP_EMA8", 1.0, 2.2,
     "Aligned with EMA 200, RSI turning from pullback territory, MACD cross, and close reclaiming VWAP & 8 EMA without overextension."),
    ("S5_SQUEEZE_EARLY_BREAK", "Low-Vol Squeeze Early Ignition", "SWING", 5, "SQUEEZE_EARLY_BREAK", "CONFIRMED_BIG_RALLY", 1.0, 2.4,
     "Enters strictly on the first tight candle leaving a Bollinger volatility squeeze (capped at <=1.35 ATR body) aligned with 4H trend."),
    ("S6_SCALP_EMA9_VWAP", "Scalp: 9/21 EMA + VWAP Rejection", "SCALP", 6, "SCALP_EMA9_VWAP", "SCALP_EMA9_VWAP", 1.0, 2.0,
     "Fast high-probability pullback scalp inside 4H trend when price taps 9 EMA / VWAP and rejects with tight swing-wick SL."),
    ("S7_SCALP_BB_RSI7_SNAP", "Scalp: BB Extreme + RSI(7) Snap-Back", "SCALP", 7, "SCALP_BB_RSI7_SNAP", "SCALP_BB_RSI7", 1.0, 1.9,
     "Mean-reversion scalp after an exhausted wick outside the 2-sigma Bollinger Band snaps back inside with extreme RSI(7)."),

    # Standby Strategies (auto-rotated only after 30 real calendar days + 20 closed live trades in net loss)
    ("R1_STRUCTURE_RETEST", "Standby: Broken S/R Retest Sniper", "SWING", 8, "STRUCTURE_RETEST", "PURE_PA_SR", 1.0, 2.2,
     "Waits for a 12H breakout to pull back and successfully retest the broken level before entering."),
    ("R2_STOCH_PULLBACK_SCALP", "Standby Scalp: Stoch RSI Trend Pullback", "SCALP", 9, "STOCH_PULLBACK_SCALP", "SCALP_BB_RSI7", 1.0, 2.0,
     "Trend-aligned scalp entering when Stoch RSI resets below 25 / above 75 and turns back with EMA21 support."),
]

STRATEGY_CATALOG = {
    sid: {
        "id": sid,
        "name": name,
        "style": style,
        "priority": pri,
        "rule_code": rc,
        "indicator_type": ind_t,
        "tp1_rr": 1.15 if style == "SCALP" else 1.25,
        "tp2_rr": max(2.1, tp_m) if style == "SCALP" else max(2.4, tp_m),
        "rr_ratio": round(tp_m, 2),
        "easy_how_it_works": desc,
    }
    for (sid, name, style, pri, rc, ind_t, _sl_m, tp_m, desc) in ALL_STRATEGY_SPECS
}

DEFAULT_ACTIVE_IDS = [s[0] for s in ALL_STRATEGY_SPECS[:7]]
STANDBY_IDS = [s[0] for s in ALL_STRATEGY_SPECS[7:]]


def get_active_strategy_pool(journal: dict) -> list[dict]:
    active_ids = journal.get("active_strategy_ids") or list(DEFAULT_ACTIVE_IDS)
    active_ids = [sid for sid in active_ids if sid in STRATEGY_CATALOG]
    if len(active_ids) < 5:
        active_ids = list(DEFAULT_ACTIVE_IDS)
    journal["active_strategy_ids"] = active_ids
    return [STRATEGY_CATALOG[sid] for sid in active_ids]


# ==================== ANTI-CHASE EXTENSION CHECK ====================
def check_extension_at(df: pd.DataFrame, i: int, side: str) -> tuple[bool, float, str]:
    """Returns (is_overextended, dist_ema21_atr, reason)."""
    c = float(df["close"].values[i])
    o = float(df["open"].values[i])
    c3 = float(df["close"].values[max(0, i - 3)])
    ema21 = float(df["ema21"].values[i])
    vwap = float(df["vwap24"].values[i])
    atr = max(1e-9, float(df["atr"].values[i]))

    if side == "LONG":
        dist_ema = (c - ema21) / atr
        dist_vwap = (c - vwap) / atr
        move_3h = (c - c3) / atr
    else:
        dist_ema = (ema21 - c) / atr
        dist_vwap = (vwap - c) / atr
        move_3h = (c3 - c) / atr

    body_atr = abs(c - o) / atr

    if dist_ema > MAX_DIST_EMA21_ATR:
        return True, round(dist_ema, 2), f"Chased: {dist_ema:.2f} ATR past EMA21"
    if dist_vwap > MAX_DIST_VWAP_ATR:
        return True, round(dist_ema, 2), f"Chased: {dist_vwap:.2f} ATR past VWAP"
    if move_3h > MAX_3H_MOVE_ATR:
        return True, round(dist_ema, 2), f"Chased: already moved {move_3h:.2f} ATR in 3H"
    if body_atr > MAX_SIGNAL_BODY_ATR:
        return True, round(dist_ema, 2), f"Exhaustion bar ({body_atr:.2f} ATR body)"
    return False, round(dist_ema, 2), f"Clean pullback ({dist_ema:+.2f} ATR from EMA21)"


# ==================== SIGNAL ENGINE (WORKS AT ANY BAR INDEX FOR BACKTESTING & LIVE) ====================
def evaluate_signals_at_bar(
    df: pd.DataFrame, i: int, mtf_zones: list[dict] | None = None, news_regime: str = "NEUTRAL"
) -> dict[str, str]:
    if i < 55 or i >= len(df):
        return {}

    p = i - 1
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    vavg = np.maximum(1e-9, df["vol_avg"].values)
    atr = np.maximum(1e-9, df["atr"].values)
    ema8 = df["ema8"].values
    ema9 = df["ema9"].values
    ema21 = df["ema21"].values
    ema50 = df["ema50"].values
    ema200 = df["ema200"].values
    vw24 = df["vwap24"].values
    rsi14 = df["rsi14"].values
    rsi7 = df["rsi7"].values
    srsi = df["stoch_rsi"].values
    ml = df["macd_line"].values
    ms = df["macd_sig"].values
    adx = df["adx"].values
    bb_u = df["bb_u20"].values
    bb_l = df["bb_l20"].values
    bb_w = df["bb_w"].values
    bb_wa = df["bb_w_avg"].values
    t4h = str(df["trend_4h"].values[i])

    bull_c = c[i] > o[i]
    bear_c = c[i] < o[i]
    rng = max(1e-9, h[i] - l[i])
    body = abs(c[i] - o[i])
    lower_wick = min(o[i], c[i]) - l[i]
    upper_wick = h[i] - max(o[i], c[i])
    body_atr = body / atr[i]

    def _gate(raw_side: str, allow_reversion: bool = False) -> str:
        if raw_side not in ("LONG", "SHORT"):
            return "NEUTRAL"
        if news_regime == "MARKET_BREAK" and raw_side == "LONG":
            return "NEUTRAL"
        if allow_reversion:
            # For sweep/BB snap-back, only reject huge exhaustion candles
            if body_atr > 1.75:
                return "NEUTRAL"
            return raw_side
        overext, _, _ = check_extension_at(df, i, raw_side)
        return "NEUTRAL" if overext else raw_side

    # 1. S1: 4H Trend + EMA21/VWAP Pullback Sniper
    val_hi = max(ema21[i], vw24[i])
    val_lo = min(ema21[i], vw24[i])
    s1_l = (
        t4h == "BULL"
        and adx[i] >= 18.0
        and c[i] > ema200[i]
        and c[i] > ema50[i]
        and (l[i] <= val_hi * 1.003 or l[p] <= max(ema21[p], vw24[p]) * 1.003)
        and bull_c
        and c[i] > ema8[i]
        and rsi14[i] > rsi14[p]
        and 36.0 <= rsi14[i] <= 60.0
        and body >= 0.25 * atr[i]
    )
    s1_s = (
        t4h == "BEAR"
        and adx[i] >= 18.0
        and c[i] < ema200[i]
        and c[i] < ema50[i]
        and (h[i] >= val_lo * 0.997 or h[p] >= min(ema21[p], vw24[p]) * 0.997)
        and bear_c
        and c[i] < ema8[i]
        and rsi14[i] < rsi14[p]
        and 40.0 <= rsi14[i] <= 64.0
        and body >= 0.25 * atr[i]
    )
    sig_s1 = _gate("LONG" if s1_l else ("SHORT" if s1_s else "NEUTRAL"))

    # 2. S2: Liquidity Sweep + Structure Reclaim + Divergence
    lo16, hi16 = df["lo16"].values[i], df["hi16"].values[i]
    bull_sw = ((l[i] < lo16) and (c[i] > lo16)) or ((l[p] < df["lo16"].values[p]) and (c[i] > lo16) and bull_c)
    bear_sw = ((h[i] > hi16) and (c[i] < hi16)) or ((h[p] > df["hi16"].values[p]) and (c[i] < hi16) and bear_c)
    b_div = bool(df["bull_rsi_div"].values[i]) or bool(df["bull_macd_div"].values[i])
    s_div = bool(df["bear_rsi_div"].values[i]) or bool(df["bear_macd_div"].values[i])
    s2_l = (
        bull_sw
        and bull_c
        and (b_div or (rsi14[i] < 44.0 and rsi14[i] > rsi14[p]))
        and (lower_wick >= 0.6 * max(1e-9, body) or body >= 0.45 * rng)
        and v[i] >= vavg[i] * 1.05
        and t4h != "BEAR"
    )
    s2_s = (
        bear_sw
        and bear_c
        and (s_div or (rsi14[i] > 56.0 and rsi14[i] < rsi14[p]))
        and (upper_wick >= 0.6 * max(1e-9, body) or body >= 0.45 * rng)
        and v[i] >= vavg[i] * 1.05
        and t4h != "BULL"
    )
    sig_s2 = _gate("LONG" if s2_l else ("SHORT" if s2_s else "NEUTRAL"), allow_reversion=True)

    # 3. S3: MTF Unmitigated OB/FVG Retest (or deep 48H/96H demand/supply retest during backtest)
    in_dem_zone = False
    in_sup_zone = False
    if mtf_zones:
        for z in mtf_zones:
            if z["side"] == "LONG" and l[i] <= z["high"] * 1.004 and c[i] >= z["low"] * 0.996:
                in_dem_zone = True
            if z["side"] == "SHORT" and h[i] >= z["low"] * 0.996 and c[i] <= z["high"] * 1.004:
                in_sup_zone = True
    else:
        lo48, hi48 = df["lo48"].values[i], df["hi48"].values[i]
        lo96, hi96 = df["lo96"].values[i], df["hi96"].values[i]
        in_dem_zone = (l[i] <= lo48 + 0.45 * atr[i]) or (l[i] <= lo96 + 0.55 * atr[i])
        in_sup_zone = (h[i] >= hi48 - 0.45 * atr[i]) or (h[i] >= hi96 - 0.55 * atr[i])

    s3_l = (
        in_dem_zone
        and bull_c
        and t4h != "BEAR"
        and (b_div or (rsi14[i] < 46.0 and rsi14[i] > rsi14[p]))
        and (lower_wick >= 0.7 * max(1e-9, body) or body >= 0.35 * atr[i])
    )
    s3_s = (
        in_sup_zone
        and bear_c
        and t4h != "BULL"
        and (s_div or (rsi14[i] > 54.0 and rsi14[i] < rsi14[p]))
        and (upper_wick >= 0.7 * max(1e-9, body) or body >= 0.35 * atr[i])
    )
    sig_s3 = _gate("LONG" if s3_l else ("SHORT" if s3_s else "NEUTRAL"), allow_reversion=True)

    # 4. S4: MACD + VWAP + RSI + 8/200 EMA Pullback (Refined, Non-Chasing)
    rsi_min6 = float(np.min(rsi14[max(0, i - 5):i + 1]))
    rsi_max6 = float(np.max(rsi14[max(0, i - 5):i + 1]))
    macd_up = (ml[i] > ms[i]) and any(ml[i - k] <= ms[i - k] for k in (1, 2, 3) if i - k >= 0)
    macd_dn = (ml[i] < ms[i]) and any(ml[i - k] >= ms[i - k] for k in (1, 2, 3) if i - k >= 0)
    s4_l = (
        c[i] > ema200[i]
        and t4h != "BEAR"
        and rsi_min6 < 46.0
        and rsi14[i] > rsi14[p]
        and macd_up
        and bull_c
        and c[i] > vw24[i]
        and c[i] > ema8[i]
        and l[i] <= ema21[i] + 0.8 * atr[i]
    )
    s4_s = (
        c[i] < ema200[i]
        and t4h != "BULL"
        and rsi_max6 > 54.0
        and rsi14[i] < rsi14[p]
        and macd_dn
        and bear_c
        and c[i] < vw24[i]
        and c[i] < ema8[i]
        and h[i] >= ema21[i] - 0.8 * atr[i]
    )
    sig_s4 = _gate("LONG" if s4_l else ("SHORT" if s4_s else "NEUTRAL"))

    # 5. S5: Low-Vol Squeeze Early Ignition (strictly capped so it never chases late breakouts)
    hi12, lo12 = df["hi12"].values[i], df["lo12"].values[i]
    tight_sq = (bb_w[p] < bb_wa[p] * 0.86) or (bb_w[max(0, p - 1)] < bb_wa[max(0, p - 1)] * 0.86)
    s5_l = (
        tight_sq
        and t4h == "BULL"
        and c[i] > ema200[i]
        and c[i] > hi12
        and c[p] <= df["hi12"].values[p]
        and c[i] <= hi12 + 0.55 * atr[i]   # Early ignition only
        and body_atr <= 1.35
        and bull_c
        and v[i] >= vavg[i] * 1.30
    )
    s5_s = (
        tight_sq
        and t4h == "BEAR"
        and c[i] < ema200[i]
        and c[i] < lo12
        and c[p] >= df["lo12"].values[p]
        and c[i] >= lo12 - 0.55 * atr[i]   # Early ignition only
        and body_atr <= 1.35
        and bear_c
        and v[i] >= vavg[i] * 1.30
    )
    sig_s5 = _gate("LONG" if s5_l else ("SHORT" if s5_s else "NEUTRAL"))

    # 6. S6 (SCALP): 9/21 EMA + VWAP Pullback Rejection
    s6_l = (
        t4h != "BEAR"
        and adx[i] >= 18.0
        and c[i] > ema200[i]
        and ema9[i] > ema21[i]
        and c[i] > vw24[i]
        and l[i] <= ema9[i] * 1.0025
        and c[i] > ema9[i]
        and bull_c
        and 42.0 <= rsi14[i] <= 64.0
        and lower_wick >= 0.35 * max(1e-9, body)
    )
    s6_s = (
        t4h != "BULL"
        and adx[i] >= 18.0
        and c[i] < ema200[i]
        and ema9[i] < ema21[i]
        and c[i] < vw24[i]
        and h[i] >= ema9[i] * 0.9975
        and c[i] < ema9[i]
        and bear_c
        and 36.0 <= rsi14[i] <= 58.0
        and upper_wick >= 0.35 * max(1e-9, body)
    )
    sig_s6 = _gate("LONG" if s6_l else ("SHORT" if s6_s else "NEUTRAL"))

    # 7. S7 (SCALP): BB(20,2) + RSI(7) Snap-Back Reversal (filtered against strong opposite trends)
    s7_l = (
        l[i] < bb_l[i]
        and c[i] > bb_l[i]
        and rsi7[i] < 22.0
        and bull_c
        and lower_wick >= 1.0 * max(1e-9, body)
        and adx[i] < 26.0
    )
    s7_s = (
        h[i] > bb_u[i]
        and c[i] < bb_u[i]
        and rsi7[i] > 78.0
        and bear_c
        and upper_wick >= 1.0 * max(1e-9, body)
        and adx[i] < 26.0
    )
    sig_s7 = _gate("LONG" if s7_l else ("SHORT" if s7_s else "NEUTRAL"), allow_reversion=True)

    # Standby R1: Broken 12H S/R Retest
    r1_l = (
        t4h == "BULL"
        and c[p] > df["hi12"].values[p]
        and l[i] <= df["hi12"].values[p] * 1.004
        and c[i] > df["hi12"].values[p]
        and bull_c
    )
    r1_s = (
        t4h == "BEAR"
        and c[p] < df["lo12"].values[p]
        and h[i] >= df["lo12"].values[p] * 0.996
        and c[i] < df["lo12"].values[p]
        and bear_c
    )
    sig_r1 = _gate("LONG" if r1_l else ("SHORT" if r1_s else "NEUTRAL"))

    # Standby R2: Stoch RSI Trend Pullback Scalp
    r2_l = (
        t4h == "BULL"
        and c[i] > ema21[i]
        and srsi[p] <= 22.0
        and srsi[i] > 22.0
        and bull_c
    )
    r2_s = (
        t4h == "BEAR"
        and c[i] < ema21[i]
        and srsi[p] >= 78.0
        and srsi[i] < 78.0
        and bear_c
    )
    sig_r2 = _gate("LONG" if r2_l else ("SHORT" if r2_s else "NEUTRAL"))

    return {
        "TREND_PULLBACK": sig_s1,
        "LIQ_SWEEP_RECLAIM": sig_s2,
        "MTF_OB_FVG_RETEST": sig_s3,
        "MACD_VWAP_PULLBACK": sig_s4,
        "SQUEEZE_EARLY_BREAK": sig_s5,
        "SCALP_EMA9_VWAP": sig_s6,
        "SCALP_BB_RSI7_SNAP": sig_s7,
        "STRUCTURE_RETEST": sig_r1,
        "STOCH_PULLBACK_SCALP": sig_r2,
    }


# ==================== EXACT STRUCTURAL LEVEL ENGINE (ANCHORED TO LIMIT ENTRY) ====================
def compute_levels_at_bar(
    df: pd.DataFrame, i: int, st: dict, side: str, sym: str, mtf_zones: list[dict] | None = None
) -> tuple[float, float, float, float, float, float, str]:
    """
    Computes Maker Limit Entry, Structural SL, TP1 (1.0R -> 50% + BE), and TP2 (1.9R-2.4R)
    strictly anchored to limit_px with hard safety bounds on SL%.
    """
    cur_px = float(df["close"].values[i])
    o_px = float(df["open"].values[i])
    atr = float(df["atr"].values[i])
    if cur_px <= 0 or atr <= 0 or side not in ("LONG", "SHORT"):
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, 0.0, "Wait for confirmed pullback/reclaim trigger."

    highs, lows = df["high"].values, df["low"].values
    ema8 = float(df["ema8"].values[i])
    ema9 = float(df["ema9"].values[i])
    vw24 = float(df["vwap24"].values[i])
    s = 1 if side == "LONG" else -1
    rc = st["rule_code"]
    is_scalp = st.get("style") == "SCALP"

    # Tight structural swing-wick SL
    look_bars = 3 if is_scalp else 5
    sw_lo = float(np.min(lows[max(0, i - look_bars + 1):i + 1]))
    sw_hi = float(np.max(highs[max(0, i - look_bars + 1):i + 1]))
    buf = (0.20 if is_scalp else 0.25) * atr

    raw_sl = (sw_lo - buf) if s == 1 else (sw_hi + buf)
    raw_dist = abs(cur_px - raw_sl)
    min_d = atr * (0.90 if is_scalp else 1.10)
    max_d = atr * (1.45 if is_scalp else 1.85)
    clamped_d = max(min_d, min(max_d, raw_dist))
    sl_px = (cur_px - clamped_d) if s == 1 else (cur_px + clamped_d)

    # Passive Post-Only Maker Entry: sits just inside the pullback close (0.06%-0.15%)
    # Avoids adverse selection (waiting for a deep second dip only fills failing trades and misses real bounces)
    passive_off = min(cur_px * 0.0015, max(cur_px * 0.0005, 0.08 * atr))
    limit_px = (cur_px - passive_off) if s == 1 else (cur_px + passive_off)

    # Anchor Risk & Targets strictly to limit_px
    risk_d = abs(limit_px - sl_px)
    sl_pct = risk_d / max(1e-9, limit_px)
    max_sl_pct = MAX_SL_PCT_SCALP if is_scalp else MAX_SL_PCT_SWING

    if sl_pct < MIN_SL_PCT or sl_pct > max_sl_pct:
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, 0.0, f"Filtered: SL {sl_pct*100:.2f}% outside safe cap ({MIN_SL_PCT*100:.2f}%-{max_sl_pct*100:.1f}%)"

    tp1_mult = st.get("tp1_rr", 1.0)
    tp2_mult = st.get("tp2_rr", 2.2)

    tp1_px = limit_px + (risk_d * tp1_mult * s)
    tp2_px = limit_px + (risk_d * tp2_mult * s)
    if tp1_px <= 0 or tp2_px <= 0:
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, 0.0, "Filtered: invalid non-positive target price"

    rr = round(abs(tp2_px - limit_px) / max(1e-9, risk_d), 2)
    reason = f"Maker Limit {fmt_price(limit_px)} | SL {fmt_price(sl_px)} ({sl_pct*100:.2f}%) | TP1 1:{tp1_mult} (60%+BE) | TP2 1:{rr}"
    return round(cur_px, 8), round(limit_px, 8), round(sl_px, 8), round(tp1_px, 8), round(tp2_px, 8), rr, reason


# ==================== LEAK-FREE BAR-BY-BAR HISTORICAL BACKTESTER ====================
def backtest_strategy_on_df(df: pd.DataFrame, st: dict, sym: str, turnover_usd: float) -> dict:
    """
    Simulates real maker limit fills (must fill within 4 bars), 50% partial at TP1 (1.0R)
    with BE+fee stop move, full TP2 exit, and 36H time exit after realistic Delta fees & slippage.
    """
    n = len(df)
    if n < 100:
        return {"trades": 0, "wins": 0, "losses": 0, "be": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0}

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    rc = st["rule_code"]
    rt_cost = get_round_trip_cost(sym, turnover_usd, maker_entry=True)

    wins = 0
    losses = 0
    bes = 0
    gross_win = 0.0
    gross_loss = 0.0
    net_sum = 0.0

    i = 60
    end_idx = n - 3
    while i < end_idx:
        sigs = evaluate_signals_at_bar(df, i, mtf_zones=None, news_regime="NEUTRAL")
        side = sigs.get(rc, "NEUTRAL")
        if side not in ("LONG", "SHORT"):
            i += 1
            continue

        _, limit_px, sl_px, tp1_px, tp2_px, _, _ = compute_levels_at_bar(df, i, st, side, sym, mtf_zones=None)
        if limit_px <= 0 or sl_px <= 0 or tp2_px <= 0:
            i += 1
            continue

        # Realistic passive limit fill within next 2 bars (falls back to bar i+1 open if touched)
        fill_bar = -1
        for k in range(i + 1, min(i + 3, n - 1)):
            if side == "LONG":
                if lows[k] <= limit_px:
                    fill_bar = k
                    break
                if highs[k] >= tp1_px:
                    break
            else:
                if highs[k] >= limit_px:
                    fill_bar = k
                    break
                if lows[k] <= tp1_px:
                    break

        if fill_bar == -1:
            i += 1
            continue

        # Manage trade from fill_bar+1 (conservative: if fill bar itself wicks SL, count SL)
        tp1_hit = False
        active_sl = sl_px
        outcome_ret = None
        exit_bar = min(fill_bar + MAX_TRADE_HOLD_HOURS, n - 2)

        for k in range(fill_bar, exit_bar + 1):
            hi_k = highs[k]
            lo_k = lows[k]
            if side == "LONG":
                # Conservative ordering: check SL before TP on the same candle
                if lo_k <= active_sl:
                    if tp1_hit:
                        outcome_ret = 0.6 * ((tp1_px - limit_px) / limit_px) + 0.4 * ((active_sl - limit_px) / limit_px) - rt_cost
                    else:
                        outcome_ret = ((active_sl - limit_px) / limit_px) - rt_cost
                    exit_bar = k
                    break
                if not tp1_hit and hi_k >= tp1_px:
                    tp1_hit = True
                    active_sl = limit_px * (1.0 + rt_cost)
                if hi_k >= tp2_px:
                    outcome_ret = 0.6 * ((tp1_px - limit_px) / limit_px) + 0.4 * ((tp2_px - limit_px) / limit_px) - rt_cost
                    exit_bar = k
                    break
            else:
                if hi_k >= active_sl:
                    if tp1_hit:
                        outcome_ret = 0.6 * ((limit_px - tp1_px) / limit_px) + 0.4 * ((limit_px - active_sl) / limit_px) - rt_cost
                    else:
                        outcome_ret = ((limit_px - active_sl) / limit_px) - rt_cost
                    exit_bar = k
                    break
                if not tp1_hit and lo_k <= tp1_px:
                    tp1_hit = True
                    active_sl = limit_px * (1.0 - rt_cost)
                if lo_k <= tp2_px:
                    outcome_ret = 0.6 * ((limit_px - tp1_px) / limit_px) + 0.4 * ((limit_px - tp2_px) / limit_px) - rt_cost
                    exit_bar = k
                    break

        if outcome_ret is None:
            raw_r = ((closes[exit_bar] - limit_px) / limit_px) if side == "LONG" else ((limit_px - closes[exit_bar]) / limit_px)
            if tp1_hit:
                tp1_r = ((tp1_px - limit_px) / limit_px) if side == "LONG" else ((limit_px - tp1_px) / limit_px)
                outcome_ret = 0.6 * tp1_r + 0.4 * raw_r - rt_cost
            else:
                outcome_ret = raw_r - rt_cost

        pnl_pct = outcome_ret * 100.0
        net_sum += pnl_pct
        if pnl_pct > 0.08:
            wins += 1
            gross_win += pnl_pct
        elif pnl_pct < -0.08:
            losses += 1
            gross_loss += abs(pnl_pct)
        else:
            bes += 1

        i = exit_bar + 1

    total = wins + losses + bes
    wr = round((wins / total) * 100.0, 1) if total > 0 else 0.0
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (3.5 if gross_win > 0 else 0.0)
    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "be": bes,
        "win_rate": wr,
        "pf": pf,
        "net_pct": round(net_sum, 2),
    }


def build_when_to_enter_text(df: pd.DataFrame, st: dict) -> str:
    r = df.iloc[-2]
    rc = st["rule_code"]
    if rc == "TREND_PULLBACK":
        return f"Wait for 1H dip into EMA21 ({fmt_price(r['ema21'])}) / VWAP ({fmt_price(r['vwap24'])}) aligned with 4H trend."
    if rc == "LIQ_SWEEP_RECLAIM":
        return f"Wait for sweep below {fmt_price(r['lo16'])} or above {fmt_price(r['hi16'])} closing back inside with divergence."
    if rc == "MTF_OB_FVG_RETEST":
        return f"Wait for price to tap an unmitigated 1D/4H/1H Demand/Supply OB or FVG near {fmt_price(r['close'])}."
    if rc == "MACD_VWAP_PULLBACK":
        return f"Wait for pullback near 8 EMA ({fmt_price(r['ema8'])}) & VWAP ({fmt_price(r['vwap24'])}) aligned with 200 EMA ({fmt_price(r['ema200'])})."
    if rc == "SQUEEZE_EARLY_BREAK":
        return f"Wait for tight BB squeeze release above {fmt_price(r['hi12'])} or below {fmt_price(r['lo12'])} (body <= 1.35 ATR)."
    if rc == "SCALP_EMA9_VWAP":
        return f"Scalp: wait for 9 EMA ({fmt_price(r['ema9'])}) rejection aligned with VWAP ({fmt_price(r['vwap24'])})."
    if rc == "SCALP_BB_RSI7_SNAP":
        return f"Scalp: wait for wick outside BB ({fmt_price(r['bb_l20'])} / {fmt_price(r['bb_u20'])}) snapping back with RSI(7) extreme."
    return f"Wait for confirmed {st['name']} retest near {fmt_price(r['close'])}."


def compute_margin_and_leverage(entry: float, sl: float) -> tuple[str, str]:
    if entry <= 0 or sl <= 0:
        return "Isolated 3x", "3x"
    sl_pct = abs(entry - sl) / entry
    if sl_pct <= 0:
        return "Isolated 3x", "3x"
    # Cap isolated leverage so liquidation is always safely far beyond SL
    safe_lev = int(max(2, min(5, math.floor(0.25 / sl_pct))))
    return f"Isolated {safe_lev}x (SL {sl_pct*100:.2f}%)", f"{safe_lev}x"


# ==================== LIVE JOURNAL, CIRCUIT BREAKER & 30D ROTATION ====================
def update_strategy_live_trades(journal: dict, ticker_map: dict):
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

        rt_cost = get_round_trip_cost(sym, safe_float(tinfo.get("turnover_usd")), maker_entry=True)
        tr["mark_price"] = round(px, 8)
        tr["mark_str"] = fmt_price(px)
        raw_flt = ((px - entry) / entry) if tr["side"] == "LONG" else ((entry - px) / entry)
        tr["floating_pnl_pct"] = round((raw_flt - rt_cost) * 100.0, 2)

        if tp1 > 0 and not tr.get("tp1_hit"):
            if (px >= tp1) if tr["side"] == "LONG" else (px <= tp1):
                tr["tp1_hit"] = True
                tr["sl"] = round(entry * (1.0 + rt_cost) if tr["side"] == "LONG" else entry * (1.0 - rt_cost), 8)
                sl = tr["sl"]

        opened_ts = int(safe_float(tr.get("opened_ts"), now_ts))
        hold_hours = min(float(MAX_TRADE_HOLD_HOURS), max(0.0, (now_ts - opened_ts) / 3600.0))
        funding_8h = safe_float(tinfo.get("funding_rate"))
        signed_fund = (funding_8h if tr["side"] == "LONG" else -funding_8h) * (hold_hours / 8.0)

        outcome = None
        pnl_ret = 0.0
        if tr["side"] == "LONG":
            if px <= sl:
                if tr.get("tp1_hit"):
                    pnl_ret = 0.6 * ((tp1 - entry) / entry) + 0.4 * ((sl - entry) / entry) - rt_cost - signed_fund
                    outcome = "WIN" if pnl_ret > 0.0005 else "BE"
                else:
                    pnl_ret = ((sl - entry) / entry) - rt_cost - signed_fund
                    outcome = "LOSS"
            elif px >= tp:
                blended = 0.6 * ((tp1 - entry) / entry) + 0.4 * ((tp - entry) / entry) if tp1 > 0 else ((tp - entry) / entry)
                pnl_ret = blended - rt_cost - signed_fund
                outcome = "WIN"
        else:
            if px >= sl:
                if tr.get("tp1_hit"):
                    pnl_ret = 0.6 * ((entry - tp1) / entry) + 0.4 * ((entry - sl) / entry) - rt_cost - signed_fund
                    outcome = "WIN" if pnl_ret > 0.0005 else "BE"
                else:
                    pnl_ret = ((entry - sl) / entry) - rt_cost - signed_fund
                    outcome = "LOSS"
            elif px <= tp:
                blended = 0.6 * ((entry - tp1) / entry) + 0.4 * ((entry - tp) / entry) if tp1 > 0 else ((entry - tp) / entry)
                pnl_ret = blended - rt_cost - signed_fund
                outcome = "WIN"

        if outcome is None and ((now_ts - opened_ts) / 3600.0) >= MAX_TRADE_HOLD_HOURS:
            if tr.get("tp1_hit") and tp1 > 0:
                tp1_ret = ((tp1 - entry) / entry) if tr["side"] == "LONG" else ((entry - tp1) / entry)
                pnl_ret = (0.6 * tp1_ret + 0.4 * raw_flt) - rt_cost - signed_fund
            else:
                pnl_ret = raw_flt - rt_cost - signed_fund
            outcome = "WIN" if pnl_ret > 0.0008 else ("LOSS" if pnl_ret < -0.0008 else "BE")

        if outcome:
            tr["status"] = outcome
            tr["exit_price"] = round(px, 8)
            tr["exit_str"] = fmt_price(px)
            tr["closed_at"] = now_ist_str()
            tr["closed_date"] = today_ist_date_str()
            tr["pnl_pct"] = round(pnl_ret * 100.0, 2)


def record_new_top_signals_to_journal(journal: dict, final_trades: list[dict]):
    live = journal.setdefault("strategy_live_trades", [])
    open_trades = [t for t in live if t.get("status") == "OPEN"]
    open_keys = {(t.get("symbol"), t.get("strategy_id")) for t in open_trades}
    now_ts = int(time.time())

    for ft in final_trades:
        if len(open_trades) >= MAX_OPEN_JOURNAL_TRADES:
            break
        key = (ft["symbol"], ft["lead_strategy_id"])
        if key in open_keys:
            continue
        ent = safe_float(ft.get("limit_entry_px")) or safe_float(ft.get("entry_px"))
        sl = safe_float(ft.get("sl_px"))
        tp1 = safe_float(ft.get("tp1_px"))
        tp = safe_float(ft.get("tp_px"))
        if ent <= 0 or sl <= 0 or tp <= 0:
            continue
        rec = {
            "id": f"slive_{ft['lead_strategy_id']}_{ft['symbol']}_{now_ts}",
            "strategy_id": ft["lead_strategy_id"],
            "strategy_name": ft["lead_strategy_name"],
            "style": ft["lead_style"],
            "symbol": ft["symbol"],
            "side": ft["suggested_side"],
            "entry": ent,
            "entry_str": fmt_price(ent),
            "sl": sl,
            "sl_str": fmt_price(sl),
            "tp1": tp1,
            "tp1_str": fmt_price(tp1),
            "tp": tp,
            "tp_str": fmt_price(tp),
            "mark_price": safe_float(ft.get("entry_px"), ent),
            "mark_str": fmt_price(safe_float(ft.get("entry_px"), ent)),
            "tp1_hit": False,
            "opened_ts": now_ts,
            "opened_at": now_ist_str(),
            "opened_date": today_ist_date_str(),
            "status": "OPEN",
            "floating_pnl_pct": 0.0,
            "pnl_pct": 0.0,
            "level_reason": (ft.get("plan_notes") or [""])[0],
        }
        live.append(rec)
        open_trades.append(rec)
        open_keys.add(key)


def evaluate_circuit_breaker(journal: dict) -> dict:
    live = journal.get("strategy_live_trades", [])
    closed = [t for t in live if t.get("status") in ("WIN", "LOSS", "BE")]
    recent3 = closed[-3:]
    consec_losses = len(recent3) == 3 and all(t.get("status") == "LOSS" for t in recent3)

    now_ts = int(time.time())
    day_closed = [t for t in closed if (now_ts - int(safe_float(t.get("opened_ts"), 0))) <= 86400]
    day_pnl = round(sum(safe_float(t.get("pnl_pct")) for t in day_closed), 2)

    if consec_losses or day_pnl <= -6.0:
        reason = "3 consecutive stops" if consec_losses else f"24H drawdown {day_pnl:+.2f}%"
        return {"tripped": True, "label": f"Circuit Breaker Active ({reason}): Size Reduced / Caution"}
    return {"tripped": False, "label": "Circuit Breaker: Clear"}


def auto_replace_losing_strategies_30d(journal: dict):
    """Require BOTH 30 real calendar days AND >= 20 closed trades before rotating out a losing strategy."""
    now_ts = int(time.time())
    cutoff_30d = now_ts - (AUTO_REPLACE_WINDOW_DAYS * 86400)
    all_live = journal.get("strategy_live_trades", [])
    active_ids = list(journal.get("active_strategy_ids") or DEFAULT_ACTIVE_IDS)
    retired = journal.setdefault("retired_strategies", [])
    retired_ids = {r.get("old_id") for r in retired}

    available_standby = [sid for sid in STANDBY_IDS if sid not in active_ids and sid not in retired_ids]
    if not available_standby:
        return

    updated_active = list(active_ids)
    for idx, sid in enumerate(active_ids):
        recs = [t for t in all_live if t.get("strategy_id") == sid and t.get("status") in ("WIN", "LOSS", "BE")]
        if not recs:
            continue
        first_ts = min(int(safe_float(t.get("opened_ts"), now_ts)) for t in recs)
        recs_30d = [t for t in recs if int(safe_float(t.get("opened_ts"), now_ts)) >= cutoff_30d]
        net_30d = round(sum(safe_float(t.get("pnl_pct")) for t in recs_30d), 2)
        age_days = (now_ts - first_ts) / 86400.0

        if age_days >= AUTO_REPLACE_WINDOW_DAYS and len(recs_30d) >= AUTO_REPLACE_MIN_TRADES and net_30d < 0.0 and available_standby:
            new_sid = available_standby.pop(0)
            updated_active[idx] = new_sid
            retired.append({
                "old_id": sid,
                "old_name": STRATEGY_CATALOG.get(sid, {}).get("name", sid),
                "new_id": new_sid,
                "new_name": STRATEGY_CATALOG.get(new_sid, {}).get("name", new_sid),
                "reason": f"30-day live net PnL was {net_30d:+.2f}% across {len(recs_30d)} closed trades",
                "replaced_at": now_ist_str(),
            })

    journal["active_strategy_ids"] = updated_active


def build_strategy_accuracy_report(journal: dict, active_pool: list[dict], bt_global: dict) -> dict:
    today_str = today_ist_date_str()
    all_live = journal.get("strategy_live_trades", [])
    strat_rows = []

    for st in active_pool:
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
        live_pf = round(g_w / g_l, 2) if g_l > 0 else (3.5 if g_w > 0 else 0.0)
        live_net = round(sum(safe_float(t.get("pnl_pct")) for t in closed_recs), 2)

        today_recs = [t for t in recs if t.get("opened_date") == today_str or t.get("closed_date") == today_str]
        today_open = sum(1 for t in today_recs if t.get("status") == "OPEN")
        today_w = sum(1 for t in today_recs if t.get("status") == "WIN" and t.get("closed_date") == today_str)
        today_l = sum(1 for t in today_recs if t.get("status") == "LOSS" and t.get("closed_date") == today_str)
        today_pnl = round(sum(safe_float(t.get("pnl_pct")) for t in today_recs if t.get("status") in ("WIN", "LOSS", "BE") and t.get("closed_date") == today_str), 2)

        gbt = bt_global.get(sid, {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0})
        verdict = "TESTING LIVE" if len(closed_recs) < 5 else ("PROVEN LIVE" if live_net >= 0 else "AT RISK (30D SWAP)")

        strat_rows.append({
            "id": sid,
            "name": st["name"],
            "style": st["style"],
            "live_total": len(recs),
            "live_open": len(open_recs),
            "live_closed": len(closed_recs),
            "live_wins": wins,
            "live_losses": losses,
            "live_be": bes,
            "live_wr": live_wr,
            "live_pf": live_pf,
            "live_net_pnl_pct": live_net,
            "bt_trades": gbt["trades"],
            "bt_wr": gbt["win_rate"],
            "bt_pf": gbt["pf"],
            "bt_net_pct": gbt["net_pct"],
            "today_total": len(today_recs),
            "today_open": today_open,
            "today_wins": today_w,
            "today_losses": today_l,
            "today_pnl_pct": today_pnl,
            "verdict": verdict,
        })

    by_day = {}
    for t in all_live:
        dkey = t.get("opened_date") or today_str
        row = by_day.setdefault(dkey, {"date": dkey, "total": 0, "open": 0, "wins": 0, "losses": 0, "be": 0, "pnl_pct": 0.0})
        row["total"] += 1
        st_v = t.get("status")
        if st_v == "OPEN":
            row["open"] += 1
        elif st_v in ("WIN", "LOSS", "BE"):
            if st_v == "WIN":
                row["wins"] += 1
            elif st_v == "LOSS":
                row["losses"] += 1
            else:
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

    equity_curve = []
    cum = 0.0
    for t in all_closed[-60:]:
        cum = round(cum + safe_float(t.get("pnl_pct")), 2)
        equity_curve.append({"date": t.get("closed_date") or today_str, "cum_pnl": cum})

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
        "retired_strategies": journal.get("retired_strategies", [])[-20:][::-1],
        "daily_log": daily_log,
        "recent_setups": list(reversed(all_live[-120:])),
        "equity_curve": equity_curve,
    }


def build_quality_checklist(
    sym: str, side: str, turnover_usd: float, atr_pct: float, btc_ok: bool, trend_4h: str,
    trend_ok: bool, ext_ok: bool, ext_note: str, sl_pct: float, rr: float, lead_bt: dict,
    news: dict, funding_pct: float
) -> tuple[list[dict], int]:
    checks = [
        {"label": "Crypto Liquidity", "passed": turnover_usd >= MIN_TOP_SIGNAL_TURNOVER_USD, "detail": f"${turnover_usd/1e6:.1f}M 24h volume"},
        {"label": "Healthy Volatility", "passed": MIN_TOP_SIGNAL_ATR_PCT <= atr_pct <= MAX_TOP_SIGNAL_ATR_PCT, "detail": f"{atr_pct:.2f}% 1H ATR"},
        {"label": "Anti-Chase Gate", "passed": ext_ok, "detail": ext_note},
        {"label": "4H Trend Alignment", "passed": trend_ok, "detail": f"4H {trend_4h} vs {side}"},
        {"label": "BTC Market Guard", "passed": btc_ok, "detail": "Aligned with BTC regime" if btc_ok else "Blocked by BTC dump/pump"},
        {"label": "Tight Safe Stop-Loss", "passed": (MIN_SL_PCT <= sl_pct <= MAX_SL_PCT_SWING), "detail": f"SL distance {sl_pct*100:.2f}%"},
        {"label": "Maker Limit R:R", "passed": rr >= 1.85, "detail": f"1:{rr} to TP2 with 60% BE at TP1"},
        {"label": "30D Coin Backtest Edge", "passed": (lead_bt["trades"] == 0 or lead_bt["pf"] >= 1.15), "detail": f"{lead_bt['wins']}W/{lead_bt['losses']}L (WR {lead_bt['win_rate']}% | PF {lead_bt['pf']})"},
        {"label": "News Risk Clear", "passed": not (news["regime"] == "MARKET_BREAK" and side == "LONG"), "detail": news["regime_label"]},
        {"label": "Funding Rate Fair", "passed": not ((side == "LONG" and funding_pct > 0.05) or (side == "SHORT" and funding_pct < -0.05)), "detail": f"Funding {funding_pct:+.4f}%"},
    ]
    passed = sum(1 for c in checks if c["passed"])
    return checks, passed


def run_cli_backtest(top_n: int = 25):
    print(f"Running 30-day bar-by-bar backtest across top {top_n} liquid crypto perpetuals...")
    symbols, ticker_map = fetch_delta_universe(top_n)
    pool = [STRATEGY_CATALOG[sid] for sid in DEFAULT_ACTIVE_IDS]
    agg = {st["id"]: {"name": st["name"], "trades": 0, "wins": 0, "losses": 0, "be": 0, "gw": 0.0, "gl": 0.0, "net": 0.0} for st in pool}

    scanned = 0
    for sym in symbols:
        df = fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue
        scanned += 1
        turn = ticker_map[sym]["turnover_usd"]
        for st in pool:
            res = backtest_strategy_on_df(df, st, sym, turn)
            a = agg[st["id"]]
            a["trades"] += res["trades"]
            a["wins"] += res["wins"]
            a["losses"] += res["losses"]
            a["be"] += res["be"]
            a["net"] += res["net_pct"]
            if res["net_pct"] > 0:
                a["gw"] += res["net_pct"]
            else:
                a["gl"] += abs(res["net_pct"])
        time.sleep(0.03)

    print(f"\nBacktest Summary ({scanned} valid crypto coins, 30D 1H bars, Maker entry + Taker exit + slippage):")
    print(f"{'Strategy':42s} | {'Trades':6s} | {'W/L/BE':11s} | {'WinRate':7s} | {'NetPnL%':8s}")
    print("-" * 88)
    for sid, a in agg.items():
        wr = (a["wins"] / a["trades"] * 100.0) if a["trades"] else 0.0
        print(f"{a['name'][:42]:42s} | {a['trades']:6d} | {a['wins']:3d}/{a['losses']:3d}/{a['be']:3d} | {wr:6.1f}% | {a['net']:+7.2f}%")


def main():
    parser = argparse.ArgumentParser(description="APEX HQ Anti-Chase Crypto Scanner")
    parser.add_argument("--backtest", action="store_true", help="Run 30D walk-forward backtest report and exit")
    parser.add_argument("--top", type=int, default=25, help="Number of coins for --backtest")
    args = parser.parse_args()

    if args.backtest:
        run_cli_backtest(args.top)
        return

    journal = load_journal()
    fg = fetch_fear_greed()
    news = fetch_live_news_filter()
    session_info = get_session_info()
    symbols, ticker_map = fetch_delta_universe(MAX_COINS_TO_SCAN)

    df_btc = fetch_candles("BTCUSD", LOOKBACK_HOURS) if "BTCUSD" in ticker_map else None
    btc_guard = evaluate_btc_guard(ticker_map, df_btc=df_btc)

    update_strategy_live_trades(journal, ticker_map)
    auto_replace_losing_strategies_30d(journal)
    circuit_breaker = evaluate_circuit_breaker(journal)
    active_pool = get_active_strategy_pool(journal)

    # Aggregate 30D backtest stats across scanned coins
    bt_global_acc = {
        st["id"]: {"trades": 0, "wins": 0, "losses": 0, "be": 0, "gw": 0.0, "gl": 0.0, "net_pct": 0.0}
        for st in active_pool
    }

    watchlist = []
    coin_charts = {}

    for sym in symbols:
        df = df_btc if (sym == "BTCUSD" and df_btc is not None) else fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue

        tinfo = ticker_map[sym]
        recent_bars = extract_recent_bars(df, 100)
        coin_charts[sym] = recent_bars

        i_closed = len(df) - 2
        r = df.iloc[i_closed]
        entry_row = df.iloc[-1]
        entry_ts = int(safe_float(entry_row["time"], time.time()))
        cur_px = safe_float(entry_row["open"]) or tinfo["mark_price"]
        atr_val = safe_float(r["atr"])
        atr_pct = round((atr_val / max(1e-9, cur_px)) * 100.0, 2)
        turnover_usd = round(safe_float(tinfo.get("turnover_usd")), 0)
        funding_pct = round(safe_float(tinfo.get("funding_rate")) * 100.0, 4)
        entry_ist = ts_to_ist_str(entry_ts)
        mtf_zones = extract_mtf_zones(df, cur_px)
        trend_4h = str(r["trend_4h"])

        sig_map = evaluate_signals_at_bar(df, i_closed, mtf_zones=mtf_zones, news_regime=news["regime"])
        coin_strats = []

        for idx, st in enumerate(active_pool, start=1):
            live_vote = sig_map.get(st["rule_code"], "NEUTRAL")
            s_entry, s_limit, s_sl, s_tp1, s_tp2, s_rr, s_reason = compute_levels_at_bar(
                df, i_closed, st, live_vote, sym, mtf_zones=mtf_zones
            )
            # If level safety caps rejected the SL/TP geometry, demote signal to NEUTRAL
            if live_vote in ("LONG", "SHORT") and s_limit <= 0:
                live_vote = "NEUTRAL"

            # Run 30D historical backtest for this strategy on liquid coins (fast: ~3ms per coin/strategy)
            bt = backtest_strategy_on_df(df, st, sym, turnover_usd) if turnover_usd >= MIN_TOP_SIGNAL_TURNOVER_USD else {
                "trades": 0, "wins": 0, "losses": 0, "be": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0
            }
            ga = bt_global_acc[st["id"]]
            ga["trades"] += bt["trades"]
            ga["wins"] += bt["wins"]
            ga["losses"] += bt["losses"]
            ga["be"] += bt["be"]
            ga["net_pct"] += bt["net_pct"]
            if bt["net_pct"] > 0:
                ga["gw"] += bt["net_pct"]
            else:
                ga["gl"] += abs(bt["net_pct"])

            coin_strats.append({
                "rank": idx,
                "coin": sym,
                "id": st["id"],
                "name": st["name"],
                "style": st["style"],
                "category_priority": st["priority"],
                "rule_code": st["rule_code"],
                "indicator_type": st["indicator_type"],
                "entry_px": s_entry,
                "limit_entry_px": s_limit,
                "limit_entry_str": fmt_price(s_limit) if s_limit > 0 else "--",
                "sl_px": s_sl,
                "tp1_px": s_tp1,
                "tp_px": s_tp2,
                "rr_ratio": s_rr,
                "level_reason": s_reason,
                "easy_how_it_works": st["easy_how_it_works"],
                "when_to_enter": build_when_to_enter_text(df, st),
                "live_signal": live_vote,
                "win_rate_6m": bt["win_rate"],
                "pf_6m": bt["pf"],
                "net_pct_6m": bt["net_pct"],
                "wins_6m": bt["wins"],
                "losses_6m": bt["losses"],
                "trades_6m": bt["trades"],
                "wins_30d_oos": bt["wins"],
                "losses_30d_oos": bt["losses"],
                "wr_30d_oos": bt["win_rate"],
            })

        # Pick direction only if strategies do not conflict
        long_list = [s for s in coin_strats if s["live_signal"] == "LONG"]
        short_list = [s for s in coin_strats if s["live_signal"] == "SHORT"]
        if long_list and not short_list:
            side, agreeing = "LONG", long_list
        elif short_list and not long_list:
            side, agreeing = "SHORT", short_list
        elif len(long_list) > len(short_list):
            side, agreeing = "LONG", long_list
        elif len(short_list) > len(long_list):
            side, agreeing = "SHORT", short_list
        else:
            side, agreeing = "NEUTRAL", []

        # Rank agreeing strategies by best 30D Profit Factor then priority
        if agreeing:
            agreeing.sort(key=lambda s: (s["pf_6m"] >= 1.15, s["pf_6m"], -s["category_priority"]), reverse=True)
            lead = agreeing[0]
            limit_px = lead["limit_entry_px"]
            sl_px, tp1_px, tp_px, rr_ratio = lead["sl_px"], lead["tp1_px"], lead["tp_px"], lead["rr_ratio"]
            lead_strat_id, lead_strat_name, lead_style = lead["id"], lead["name"], lead["style"]
            lead_bt = {
                "trades": lead["trades_6m"], "wins": lead["wins_6m"], "losses": lead["losses_6m"],
                "win_rate": lead["win_rate_6m"], "pf": lead["pf_6m"], "net_pct": lead["net_pct_6m"]
            }
            plan_notes = [lead["level_reason"]]
        else:
            limit_px, sl_px, tp1_px, tp_px, rr_ratio = 0.0, 0.0, 0.0, 0.0, 0.0
            lead_strat_id, lead_strat_name, lead_style = coin_strats[0]["id"], coin_strats[0]["name"], coin_strats[0]["style"]
            lead_bt = {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0}
            plan_notes = []

        overext, dist_ema_atr, ext_note = check_extension_at(df, i_closed, side) if side in ("LONG", "SHORT") else (False, 0.0, "Waiting for pullback")
        sl_pct = abs(limit_px - sl_px) / max(1e-9, limit_px) if (limit_px > 0 and sl_px > 0) else 0.0
        margin_label, lev_str = compute_margin_and_leverage(limit_px or cur_px, sl_px)

        is_btc = sym.startswith("BTC")
        btc_ok = is_btc or not ((side == "LONG" and btc_guard["block_alt_longs"]) or (side == "SHORT" and btc_guard["block_alt_shorts"]))
        trend_ok = (side == "LONG" and trend_4h != "BEAR") or (side == "SHORT" and trend_4h != "BULL")
        bt_edge_ok = (lead_bt["trades"] < 2) or (lead_bt["pf"] >= 1.15 and lead_bt["win_rate"] >= 45.0)

        checklist, chk_passed = build_quality_checklist(
            sym, side, turnover_usd, atr_pct, btc_ok, trend_4h, trend_ok,
            not overext, ext_note, sl_pct, rr_ratio, lead_bt, news, funding_pct
        )

        # Calibrated Setup Score (replaces fake consensus-as-win-rate)
        if side in ("LONG", "SHORT"):
            base_wr = lead_bt["win_rate"] if lead_bt["trades"] >= 3 else 55.0
            setup_score = round(min(92.0, max(35.0, 0.50 * base_wr + 3.5 * chk_passed + min(8.0, len(agreeing) * 3.0))), 1)
        else:
            setup_score = 0.0

        min_chk_required = 9 if session_info["tighten_gate"] else 8
        top_signal_ok = bool(
            side in ("LONG", "SHORT")
            and not circuit_breaker["tripped"]
            and turnover_usd >= MIN_TOP_SIGNAL_TURNOVER_USD
            and MIN_TOP_SIGNAL_ATR_PCT <= atr_pct <= MAX_TOP_SIGNAL_ATR_PCT
            and btc_ok
            and trend_ok
            and not overext
            and bt_edge_ok
            and chk_passed >= min_chk_required
            and limit_px > 0
        )

        why_text = (
            f"{lead_strat_name} fired {side} ({ext_note}) on 4H {trend_4h} structure. "
            f"Maker Limit {fmt_price(limit_px)} with {sl_pct*100:.2f}% SL and 1:{rr_ratio} TP2 (60% booked + BE at TP1). "
            f"30D coin history: {lead_bt['wins']}W/{lead_bt['losses']}L (WR {lead_bt['win_rate']}%, PF {lead_bt['pf']})."
            if side in ("LONG", "SHORT")
            else f"No clean non-chased entry on {sym} right now. {coin_strats[0]['when_to_enter']}"
        )

        top_proof = [
            {"name": s["name"], "wr": s["win_rate_6m"], "pf": s["pf_6m"], "trades": s["trades_6m"], "oos": s["wr_30d_oos"]}
            for s in agreeing[:3]
        ]

        plan_steps = [
            f"Place Maker Limit {side} at {fmt_price(limit_px)} (Isolated {lev_str}, cancel if unfilled after 2H).",
            f"Set hard Stop-Loss at {fmt_price(sl_px)} ({sl_pct*100:.2f}% risk).",
            f"At TP1 ({fmt_price(tp1_px)}, 1:1), book 60% and move SL to Breakeven+fees. Book remaining 40% at TP2 ({fmt_price(tp_px)}, 1:{rr_ratio}).",
        ] if side in ("LONG", "SHORT") else []

        watchlist.append({
            "symbol": sym,
            "timeframe": "1H",
            "atr_pct": atr_pct,
            "turnover_usd": turnover_usd,
            "trend_4h": trend_4h,
            "top_signal_ok": top_signal_ok,
            "ext_note": ext_note,
            "dist_ema_atr": dist_ema_atr,
            "price": fmt_price(tinfo["mark_price"]),
            "funding_pct": funding_pct,
            "suggested_side": side,
            "lead_strategy_id": lead_strat_id,
            "lead_strategy_name": lead_strat_name,
            "lead_style": lead_style,
            "consensus_ratio": f"{len(agreeing)}/{len(coin_strats)}",
            "agree_count": len(agreeing),
            "total_strategies": len(coin_strats),
            "win_prob": setup_score,
            "checklist_score": f"{chk_passed}/10",
            "checklist_passed": chk_passed,
            "trade_checklist": checklist,
            "top_strats_proof": top_proof,
            "why_prob_high": why_text,
            "plan_steps": plan_steps,
            "bt_summary_30d": f"{lead_bt['wins']}W / {lead_bt['losses']}L ({lead_bt['net_pct']:+.1f}%)",
            "bt_summary_6m": f"PF {lead_bt['pf']} | WR {lead_bt['win_rate']}%",
            "grade": "A+" if chk_passed >= 10 else ("A" if chk_passed >= 9 else ("B" if chk_passed >= 8 else "WAIT")),
            "grade_label": f"{chk_passed}/10 Quality | {ext_note}" if side != "NEUTRAL" else f"WAIT | 4H {trend_4h}",
            "entry_candle_ts": entry_ts,
            "entry_time_ist": entry_ist,
            "entry_px": round(cur_px, 8),
            "limit_entry_px": round(limit_px, 8) if limit_px > 0 else 0.0,
            "sl_px": sl_px,
            "tp1_px": tp1_px,
            "tp_px": tp_px,
            "entry_str": fmt_price(cur_px),
            "limit_entry_str": fmt_price(limit_px) if limit_px > 0 else "--",
            "sl_str": fmt_price(sl_px) if sl_px > 0 else "--",
            "tp1_str": fmt_price(tp1_px) if tp1_px > 0 else "--",
            "tp_str": fmt_price(tp_px) if tp_px > 0 else "--",
            "rr_ratio": rr_ratio,
            "margin_info": margin_label,
            "leverage_str": lev_str,
            "plan_notes": plan_notes,
            "when_to_enter": (agreeing[0]["when_to_enter"] if agreeing else coin_strats[0]["when_to_enter"]),
            "mtf_zones": mtf_zones,
            "sweep_low": round(safe_float(r["lo16"]), 8),
            "sweep_high": round(safe_float(r["hi16"]), 8),
            "strategies_6m": coin_strats,
            "candles": recent_bars,
        })
        time.sleep(0.03)

    # Rank watchlist cleanly: qualified first, then checklist score, setup score, and liquidity
    watchlist.sort(
        key=lambda x: (x["top_signal_ok"], x["suggested_side"] != "NEUTRAL", x["checklist_passed"], x["win_prob"], x["turnover_usd"]),
        reverse=True,
    )
    for idx, c in enumerate(watchlist, start=1):
        c["rank"] = idx

    # Enforce strict directional cluster cap (max 2 LONGs + max 2 SHORTs)
    qualified = [c for c in watchlist if c["top_signal_ok"]]
    final_trades = []
    l_cnt = 0
    s_cnt = 0
    for c in qualified:
        if len(final_trades) >= MAX_DAILY_FINAL_TRADES:
            break
        if c["suggested_side"] == "LONG" and l_cnt < MAX_LONGS_PER_SCAN:
            final_trades.append(c)
            l_cnt += 1
        elif c["suggested_side"] == "SHORT" and s_cnt < MAX_SHORTS_PER_SCAN:
            final_trades.append(c)
            s_cnt += 1

    corr_warn = {
        "high_corr": (l_cnt >= 2 or s_cnt >= 2),
        "warning": (
            f"Correlation Cap Active: Showing top {l_cnt} LONG / {s_cnt} SHORT setups (max 2 per direction to prevent BTC-correlated wipeouts). Split risk if taking both."
            if (l_cnt >= 2 or s_cnt >= 2)
            else ""
        ),
    }

    # Record qualified setups into live journal for forward-test tracking
    record_new_top_signals_to_journal(journal, final_trades)
    save_journal(journal)

    # Finalize global backtest summary per strategy
    bt_global = {}
    for sid, ga in bt_global_acc.items():
        wr = round((ga["wins"] / ga["trades"]) * 100.0, 1) if ga["trades"] else 0.0
        pf = round(ga["gw"] / ga["gl"], 2) if ga["gl"] > 0 else (3.5 if ga["gw"] > 0 else 0.0)
        bt_global[sid] = {
            "trades": ga["trades"], "wins": ga["wins"], "losses": ga["losses"],
            "win_rate": wr, "pf": pf, "net_pct": round(ga["net_pct"], 2)
        }

    strategy_accuracy = build_strategy_accuracy_report(journal, active_pool, bt_global)
    open_backend = [t for t in journal.get("strategy_live_trades", []) if t.get("status") == "OPEN"]

    market_status = {
        "level": "PAUSED" if (news["regime"] == "MARKET_BREAK" or circuit_breaker["tripped"]) else (
            "CAUTION" if (btc_guard["block_alt_longs"] or btc_guard["block_alt_shorts"] or session_info["tighten_gate"]) else "READY"
        ),
        "title": circuit_breaker["label"] if circuit_breaker["tripped"] else news["regime_label"],
        "detail": f"{btc_guard['label']} | {session_info['session']} | News: {news['fast_momentum_count']} Fast / {news['market_break_count']} Break",
    }

    dashboard = {
        "updated_ist": now_ist_str(),
        "pool_size_tested": len(active_pool),
        "scanned_coins": len(watchlist),
        "fear_greed": fg,
        "news_guard": news,
        "btc_guard": btc_guard,
        "session_info": session_info,
        "circuit_breaker": circuit_breaker,
        "correlation_guard": corr_warn,
        "market_status": market_status,
        "active_trades": open_backend,
        "coin_charts": coin_charts,
        "big_rally_radar": [],
        "final_confirmed_trades": final_trades,
        "qualified_coins": watchlist,
        "strategy_accuracy": strategy_accuracy,
        "equity_curve": strategy_accuracy["equity_curve"],
        "muted_families": [],
        "stats": {
            "total_closed": strategy_accuracy["summary"]["total_closed"],
            "actual_wr": strategy_accuracy["summary"]["live_wr"],
            "net_base_pnl_pct": strategy_accuracy["summary"]["live_net_pnl_pct"],
        },
    }
    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2, default=_json_default), encoding="utf-8")
    print(
        f"Done. Active Strategies: {len(active_pool)} | Clean Crypto Coins: {len(watchlist)} "
        f"| Top Anti-Chase Signals: {len(final_trades)} ({l_cnt}L/{s_cnt}S) | News: {news['regime']}"
    )


if __name__ == "__main__":
    main()
