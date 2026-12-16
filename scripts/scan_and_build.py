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

# ==================== SETTINGS (HIGH-MOMENTUM PULLBACK + 3-TIER RUNNER ENGINE) ====================
DELTA_BASE = "https://api.india.delta.exchange"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
JOURNAL_FILE = DATA_DIR / "journal.json"
DASHBOARD_FILE = DATA_DIR / "dashboard.json"

MAX_COINS_TO_SCAN = 70
LOOKBACK_HOURS = 1440                # 60 days of 1H candles (Delta API supports up to 2000 bars/req)
MIN_CANDLES_REQUIRED = 240
MIN_TOP_SIGNAL_TURNOVER_USD = 15_000_000.0  # Liquid Tier-1 & Tier-2 crypto leaders only
MIN_TOP_SIGNAL_OI_USD = 1_500_000.0         # Avoid thin meme-coin wick traps
MAX_TOP_SIGNAL_SPREAD_PCT = 0.12            # Max 12 bps bid/ask spread
MIN_TOP_SIGNAL_ATR_PCT = 0.55               # Need real movement potential
MAX_TOP_SIGNAL_ATR_PCT = 4.20               # Skip untradeable vertical spikes
MAX_ZERO_VOL_RATIO = 0.10                   # Drop dead charts with >10% zero-volume bars

# Delta Exchange India Perpetual Futures fees (0.02% maker / 0.05% taker + 18% GST)
TAKER_FEE_PER_SIDE = 0.00059
MAKER_FEE_PER_SIDE = 0.000236

# Anti-chase & Volatility-Aware Risk Geometry
MAX_DIST_EMA21_ATR = 1.30            # Block entries stretched >1.30 ATR past EMA21
MAX_DIST_VWAP_ATR = 1.55             # Block entries stretched >1.55 ATR past 24H VWAP
MAX_3H_MOVE_ATR = 1.95               # Never chase after a 2+ ATR 3-hour move
MAX_SIGNAL_BODY_ATR = 1.55           # Reject exhaustion spike candles

MIN_SL_PCT = 0.0055                  # 0.55% minimum SL (survives normal 1H wicks)
MAX_SL_PCT_SWING = 0.042             # 4.2% hard max SL (protects capital & sizing)

# 3-Tier Exit Architecture (High Win Rate Core + Big Win Momentum Runner)
# 50% booked at TP1 (1.15R) + SL moved to BE+fees -> locks high win rate
# 30% booked at TP2 (2.30R) -> captures core swing
# 20% trails to TP3 (4.00R) via 2.2 ATR Chandelier stop -> catches big momentum runners
TP1_WEIGHT = 0.50
TP2_WEIGHT = 0.30
TP3_WEIGHT = 0.20
RUNNER_TRAIL_ATR = 2.2

MAX_LONGS_PER_SCAN = 2               # Strict correlation cap per direction
MAX_SHORTS_PER_SCAN = 2
MAX_DAILY_FINAL_TRADES = 4
MAX_OPEN_JOURNAL_TRADES = 4
MAX_TRADE_HOLD_HOURS = 48
AUTO_REPLACE_WINDOW_DAYS = 30
AUTO_REPLACE_MIN_TRADES = 20

# Exclude tokenized equities, ETFs, commodities, FX, and stablecoins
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


def get_round_trip_cost(sym: str, turnover_usd: float = 0.0, maker_entry: bool = True) -> float:
    u = sym.upper()
    if u.startswith(("BTC", "ETH", "SOL", "XRP", "BNB")) or turnover_usd >= 50_000_000.0:
        slip = 0.00022
    elif turnover_usd >= 15_000_000.0:
        slip = 0.00040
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


# ==================== LIVE NEWS & CONTRARIAN REGIME GUARD ====================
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
        for h in _fetch_rss_fallback_headlines():
            if h["impact_code"] == "FAST_MOMENTUM":
                fast_cnt += 1
            elif h["impact_code"] == "MARKET_BREAK":
                break_cnt += 1
            else:
                neutral_cnt += 1
            headlines.append(h)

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


def evaluate_contrarian_squeeze_guard(fg: dict, news: dict, btc_guard: dict) -> dict:
    """
    Prevents shorting into capitulation relief bounces (Extreme Fear + Bullish News / stabilizing BTC)
    and prevents longing into euphoric crash news (Extreme Greed + Market Break).
    """
    fg_val = int(safe_float(fg.get("value"), 50))
    news_reg = news.get("regime", "NEUTRAL")
    btc_1h = safe_float(btc_guard.get("change_1h_pct"), 0.0)

    block_shorts = False
    block_longs = False
    label = "Sentiment Guard: Clear"

    if fg_val <= 15 and (news_reg == "FAST_MOMENTUM" or btc_1h > -0.60):
        block_shorts = True
        label = f"Short-Squeeze Guard (F&G {fg_val} + {news_reg}): Alt SHORTs Paused"
    elif fg_val >= 85 and (news_reg == "MARKET_BREAK" or btc_1h < 0.60):
        block_longs = True
        label = f"Euphoria Flush Guard (F&G {fg_val} + {news_reg}): Alt LONGs Paused"

    return {
        "block_shorts": block_shorts,
        "block_longs": block_longs,
        "label": label,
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
            mark = safe_float(t.get("mark_price") or t.get("close"))
            turnover = safe_float(t.get("turnover_usd") or t.get("volume"))
            oi_usd = safe_float(t.get("oi_value_usd"))
            if oi_usd <= 0:
                oi_contracts = safe_float(t.get("oi"))
                oi_usd = oi_contracts * mark if mark > 0 else 0.0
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


def fetch_candles(symbol: str, hours: int = LOOKBACK_HOURS) -> pd.DataFrame | None:
    end_ts = int(time.time())
    start_ts = end_ts - (hours * 3600)
    try:
        r = requests.get(
            f"{DELTA_BASE}/v2/history/candles",
            params={"symbol": symbol, "resolution": "1h", "start": start_ts, "end": end_ts},
            timeout=16,
        ).json()
        rows = r.get("result", [])
        if len(rows) < MIN_CANDLES_REQUIRED:
            return None
        df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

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
    """Leak-free 4H trend regime aligned to each 1H bar using only closed 4H candles."""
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


def attach_btc_relative_strength(df: pd.DataFrame, df_btc: pd.DataFrame | None, is_btc: bool = False) -> pd.DataFrame:
    """
    Computes leak-free Relative Strength vs BTC (6H and 24H return spread in %)
    so LONGs pick the fastest market leaders and SHORTs pick the weakest laggards.
    """
    n = len(df)
    if is_btc or df_btc is None or len(df_btc) < 30:
        df["rs_6h"] = 0.0
        df["rs_24h"] = 0.0
        return df

    c = df["close"].values
    t_coin = pd.to_numeric(df["time"], errors="coerce").fillna(0).astype("int64").values
    if t_coin.max() > 10**12:
        t_coin = t_coin // 1000

    t_btc = pd.to_numeric(df_btc["time"], errors="coerce").fillna(0).astype("int64").values
    if t_btc.max() > 10**12:
        t_btc = t_btc // 1000
    c_btc = df_btc["close"].values

    btc_map = {int(t_btc[k]): float(c_btc[k]) for k in range(len(t_btc))}
    btc_aligned = np.array([btc_map.get(int(ts), np.nan) for ts in t_coin], dtype=float)
    btc_s = pd.Series(btc_aligned).ffill().bfill().values

    coin_6 = (c / np.maximum(1e-9, np.roll(c, 6)) - 1.0) * 100.0
    btc_6 = (btc_s / np.maximum(1e-9, np.roll(btc_s, 6)) - 1.0) * 100.0
    coin_24 = (c / np.maximum(1e-9, np.roll(c, 24)) - 1.0) * 100.0
    btc_24 = (btc_s / np.maximum(1e-9, np.roll(btc_s, 24)) - 1.0) * 100.0

    rs6 = coin_6 - btc_6
    rs24 = coin_24 - btc_24
    rs6[:6] = 0.0
    rs24[:24] = 0.0
    df["rs_6h"] = np.round(rs6, 3)
    df["rs_24h"] = np.round(rs24, 3)
    return df


def evaluate_btc_guard(ticker_map: dict, df_btc: pd.DataFrame | None = None) -> dict:
    btc_sym = "BTCUSD" if "BTCUSD" in ticker_map else next((s for s in ticker_map if s.startswith("BTC")), None)
    if not btc_sym:
        return {
            "status": "NEUTRAL", "label": "BTC Guard: Neutral",
            "block_alt_longs": False, "block_alt_shorts": False,
            "btc_price": "--", "change_1h_pct": 0.0, "change_3h_pct": 0.0, "trend_4h": "NEUTRAL"
        }
    if df_btc is None:
        df_btc = fetch_candles(btc_sym, hours=LOOKBACK_HOURS)
    if df_btc is None or len(df_btc) < 40:
        return {
            "status": "NEUTRAL", "label": "BTC Guard: Neutral",
            "block_alt_longs": False, "block_alt_shorts": False,
            "btc_price": fmt_price(ticker_map[btc_sym]["mark_price"]), "change_1h_pct": 0.0, "change_3h_pct": 0.0, "trend_4h": "NEUTRAL"
        }

    t4h = str(df_btc["trend_4h"].iloc[-2]) if "trend_4h" in df_btc.columns else "NEUTRAL"
    r = df_btc.iloc[-2]
    prev = df_btc.iloc[-3]
    c_now = safe_float(r["close"])
    c_prev = safe_float(prev["close"], c_now)
    c_3h = safe_float(df_btc.iloc[-5]["close"], c_now)
    chg_1h = round(((c_now - c_prev) / max(1e-9, c_prev)) * 100.0, 2)
    chg_3h = round(((c_now - c_3h) / max(1e-9, c_3h)) * 100.0, 2)

    # Trigger directional guard only on active impulsive breakdown/breakout, not mild drift
    if (t4h == "BEAR" and c_now < safe_float(r["ema50"]) and chg_3h <= -1.2) or chg_1h <= -1.2 or chg_3h <= -2.4:
        return {
            "status": "BEAR_DUMP",
            "label": f"BTC Bear Guard ({chg_1h:+.2f}% 1H / {chg_3h:+.2f}% 3H) | Alt LONGs Paused",
            "block_alt_longs": True, "block_alt_shorts": False,
            "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "change_3h_pct": chg_3h, "trend_4h": t4h
        }
    if (t4h == "BULL" and c_now > safe_float(r["ema50"]) and chg_3h >= 1.2) or chg_1h >= 1.2 or chg_3h >= 2.4:
        return {
            "status": "BULL_BREAKOUT",
            "label": f"BTC Bull Guard ({chg_1h:+.2f}% 1H / {chg_3h:+.2f}% 3H) | Alt SHORTs Paused",
            "block_alt_longs": False, "block_alt_shorts": True,
            "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "change_3h_pct": chg_3h, "trend_4h": t4h
        }
    return {
        "status": "NEUTRAL",
        "label": f"BTC Clear ({t4h} 4H | {chg_1h:+.2f}% 1H / {chg_3h:+.2f}% 3H)",
        "block_alt_longs": False, "block_alt_shorts": False,
        "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "change_3h_pct": chg_3h, "trend_4h": t4h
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

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    cols["atr"] = atr

    # Keltner Channel (20 EMA +/- 1.5 ATR) for true TTM Squeeze detection
    cols["kc_u"] = cols["ema20"] + 1.5 * atr
    cols["kc_l"] = cols["ema20"] - 1.5 * atr
    cols["squeeze_on"] = (cols["bb_u20"] < cols["kc_u"]) & (cols["bb_l20"] > cols["kc_l"])

    delta = c.diff()
    g14 = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l14 = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    cols["rsi14"] = 100.0 - (100.0 / (1.0 + g14 / l14))

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    cols["macd_line"] = macd_line
    cols["macd_sig"] = macd_sig
    cols["macd_hist"] = macd_line - macd_sig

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
    out["rs_6h"] = 0.0
    out["rs_24h"] = 0.0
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


# ==================== FOCUSED 5-ARCHETYPE MOMENTUM + HIGH-WR CATALOG ====================
ALL_STRATEGY_SPECS = [
    ("S1_RS_MOMENTUM_PULLBACK", "RS Leader 4H Trend Pullback", "SWING", 1, "RS_MOMENTUM_PULLBACK", "MASTER_CONFLUENCE", 1.15, 2.30, 4.00,
     "Buys dips into the EMA9-21 / VWAP zone on the strongest Relative Strength leaders vs BTC inside a confirmed 4H trend (reverse for weak laggard shorts)."),
    ("S2_SQUEEZE_IGNITION", "TTM Squeeze Momentum Ignition", "MOMENTUM", 2, "SQUEEZE_IGNITION", "CONFIRMED_BIG_RALLY", 1.20, 2.50, 4.50,
     "Catches explosive multi-day moves on the first tight candle firing out of a Bollinger-Keltner squeeze with 1.4x+ volume and RS leadership."),
    ("S3_LIQ_SWEEP_RECLAIM", "Liquidity Sweep + Structure Reclaim", "SWING", 3, "LIQ_SWEEP_RECLAIM", "SL_HUNT", 1.15, 2.25, 3.80,
     "Enters right as a stop-hunt sweep past 16H highs/lows snaps back inside structure with wick rejection, volume, and RSI/MACD divergence."),
    ("S4_MACD_VWAP_SNIPER", "MACD + VWAP + RSI + 8/200 EMA Sniper", "SWING", 4, "MACD_VWAP_SNIPER", "MACD_VWAP_EMA8", 1.15, 2.30, 3.80,
     "Aligned with EMA 200 and 4H regime, RSI turning out of pullback, fresh MACD cross, and close reclaiming VWAP & 8 EMA without overextension."),
    ("S5_MTF_OB_FVG_RETEST", "MTF 1D/4H/1H OB & FVG Retest", "SWING", 5, "MTF_OB_FVG_RETEST", "MTF_ZONES", 1.15, 2.35, 4.00,
     "Enters directly at unmitigated higher-timeframe Demand/Supply Order Blocks and Fair Value Gaps with reversal confirmation."),

    # Standby replacement strategies (only rotated after 30 real calendar days AND 20 closed trades in net loss)
    ("R1_BROKEN_SR_RETEST", "Standby: Broken 12H S/R Retest", "SWING", 6, "BROKEN_SR_RETEST", "PURE_PA_SR", 1.15, 2.30, 3.80,
     "Waits for a clean 12H breakout to pull back and successfully retest the broken level before entering."),
    ("R2_EMA_RIBBON_MOMENTUM", "Standby: Stacked 8/13/21 Momentum Bounce", "MOMENTUM", 7, "EMA_RIBBON_MOMENTUM", "SCALP_EMA9_VWAP", 1.10, 2.20, 3.80,
     "Fast momentum continuation when 8/13/21 EMAs fan out with ADX >= 22 and price rejects the 13 EMA."),
]

STRATEGY_CATALOG = {
    sid: {
        "id": sid,
        "name": name,
        "style": style,
        "priority": pri,
        "rule_code": rc,
        "indicator_type": ind_t,
        "tp1_rr": tp1_r,
        "tp2_rr": tp2_r,
        "tp3_rr": tp3_r,
        "rr_ratio": round(tp3_r, 2),
        "easy_how_it_works": desc,
    }
    for (sid, name, style, pri, rc, ind_t, tp1_r, tp2_r, tp3_r, desc) in ALL_STRATEGY_SPECS
}

DEFAULT_ACTIVE_IDS = [s[0] for s in ALL_STRATEGY_SPECS[:5]]
STANDBY_IDS = [s[0] for s in ALL_STRATEGY_SPECS[5:]]


def get_active_strategy_pool(journal: dict) -> list[dict]:
    active_ids = journal.get("active_strategy_ids") or list(DEFAULT_ACTIVE_IDS)
    active_ids = [sid for sid in active_ids if sid in STRATEGY_CATALOG]
    if len(active_ids) < 4:
        active_ids = list(DEFAULT_ACTIVE_IDS)
    journal["active_strategy_ids"] = active_ids
    return [STRATEGY_CATALOG[sid] for sid in active_ids]


# ==================== ANTI-CHASE EXTENSION CHECK ====================
def check_extension_at(df: pd.DataFrame, i: int, side: str) -> tuple[bool, float, str]:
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
        return True, round(dist_ema, 2), f"Chased: moved {move_3h:.2f} ATR in 3H"
    if body_atr > MAX_SIGNAL_BODY_ATR:
        return True, round(dist_ema, 2), f"Exhaustion candle ({body_atr:.2f} ATR)"
    return False, round(dist_ema, 2), f"Early Entry ({dist_ema:+.2f} ATR vs EMA21)"


# ==================== SIGNAL ENGINE ====================
def evaluate_signals_at_bar(
    df: pd.DataFrame, i: int, mtf_zones: list[dict] | None = None, news_regime: str = "NEUTRAL"
) -> dict[str, str]:
    if i < 60 or i >= len(df):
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
    ema13 = df["ema13"].values
    ema21 = df["ema21"].values
    ema50 = df["ema50"].values
    ema200 = df["ema200"].values
    vw24 = df["vwap24"].values
    rsi14 = df["rsi14"].values
    ml = df["macd_line"].values
    ms = df["macd_sig"].values
    mh = df["macd_hist"].values
    adx = df["adx"].values
    bb_w = df["bb_w"].values
    bb_wa = df["bb_w_avg"].values
    sq_on = df["squeeze_on"].values
    t4h = str(df["trend_4h"].values[i])
    rs6 = float(df["rs_6h"].values[i])
    rs24 = float(df["rs_24h"].values[i])

    bull_c = c[i] > o[i]
    bear_c = c[i] < o[i]
    rng = max(1e-9, h[i] - l[i])
    body = abs(c[i] - o[i])
    lower_wick = min(o[i], c[i]) - l[i]
    upper_wick = h[i] - max(o[i], c[i])
    body_atr = body / atr[i]

    # Relative Strength leadership filter (BTC itself passes with rs=0.0)
    rs_long_ok = (rs6 >= -0.25 and rs24 >= -0.40) and (rs6 >= 0.0 or rs24 >= 0.0)
    rs_short_ok = (rs6 <= 0.25 and rs24 <= 0.40) and (rs6 <= 0.0 or rs24 <= 0.0)

    def _gate(raw_side: str, allow_reversion: bool = False) -> str:
        if raw_side not in ("LONG", "SHORT"):
            return "NEUTRAL"
        if news_regime == "MARKET_BREAK" and raw_side == "LONG":
            return "NEUTRAL"
        if allow_reversion:
            if body_atr > 1.70:
                return "NEUTRAL"
            return raw_side
        overext, _, _ = check_extension_at(df, i, raw_side)
        return "NEUTRAL" if overext else raw_side

    # 1. S1: RS Leader 4H Trend Pullback (High Win Rate Core)
    val_hi = max(ema21[i], vw24[i])
    val_lo = min(ema21[i], vw24[i])
    s1_l = (
        t4h == "BULL"
        and rs_long_ok
        and adx[i] >= 20.0
        and c[i] > ema200[i]
        and c[i] > ema50[i]
        and ema21[i] > ema50[i]
        and (l[i] <= val_hi * 1.003 or l[p] <= max(ema21[p], vw24[p]) * 1.003)
        and bull_c
        and c[i] > ema8[i]
        and rsi14[i] > rsi14[p]
        and 38.0 <= rsi14[i] <= 62.0
        and (lower_wick >= 0.35 * max(1e-9, body) or body >= 0.35 * atr[i])
    )
    s1_s = (
        t4h == "BEAR"
        and rs_short_ok
        and adx[i] >= 20.0
        and c[i] < ema200[i]
        and c[i] < ema50[i]
        and ema21[i] < ema50[i]
        and (h[i] >= val_lo * 0.997 or h[p] >= min(ema21[p], vw24[p]) * 0.997)
        and bear_c
        and c[i] < ema8[i]
        and rsi14[i] < rsi14[p]
        and 38.0 <= rsi14[i] <= 62.0
        and (upper_wick >= 0.35 * max(1e-9, body) or body >= 0.35 * atr[i])
    )
    sig_s1 = _gate("LONG" if s1_l else ("SHORT" if s1_s else "NEUTRAL"))

    # 2. S2: TTM Squeeze Momentum Ignition (Big Momentum Runners)
    hi12, lo12 = df["hi12"].values[i], df["lo12"].values[i]
    was_squeezed = bool(sq_on[p]) or bool(sq_on[max(0, p - 1)]) or (bb_w[p] < bb_wa[p] * 0.85)
    s2_l = (
        was_squeezed
        and t4h == "BULL"
        and rs_long_ok
        and c[i] > ema200[i]
        and c[i] > vw24[i]
        and c[i] > hi12
        and c[p] <= df["hi12"].values[p]
        and c[i] <= hi12 + 0.60 * atr[i]
        and body_atr <= 1.45
        and bull_c
        and mh[i] > mh[p]
        and v[i] >= vavg[i] * 1.35
    )
    s2_s = (
        was_squeezed
        and t4h == "BEAR"
        and rs_short_ok
        and c[i] < ema200[i]
        and c[i] < vw24[i]
        and c[i] < lo12
        and c[p] >= df["lo12"].values[p]
        and c[i] >= lo12 - 0.60 * atr[i]
        and body_atr <= 1.45
        and bear_c
        and mh[i] < mh[p]
        and v[i] >= vavg[i] * 1.35
    )
    sig_s2 = _gate("LONG" if s2_l else ("SHORT" if s2_s else "NEUTRAL"))

    # 3. S3: Liquidity Sweep + Structure Reclaim + Divergence
    lo16, hi16 = df["lo16"].values[i], df["hi16"].values[i]
    bull_sw = ((l[i] < lo16) and (c[i] > lo16)) or ((l[p] < df["lo16"].values[p]) and (c[i] > lo16) and bull_c)
    bear_sw = ((h[i] > hi16) and (c[i] < hi16)) or ((h[p] > df["hi16"].values[p]) and (c[i] < hi16) and bear_c)
    b_div = bool(df["bull_rsi_div"].values[i]) or bool(df["bull_macd_div"].values[i])
    s_div = bool(df["bear_rsi_div"].values[i]) or bool(df["bear_macd_div"].values[i])
    s3_l = (
        bull_sw
        and bull_c
        and t4h != "BEAR"
        and (b_div or (rsi14[i] < 44.0 and rsi14[i] > rsi14[p]))
        and (lower_wick >= 0.70 * max(1e-9, body) or body >= 0.45 * rng)
        and v[i] >= vavg[i] * 1.10
    )
    s3_s = (
        bear_sw
        and bear_c
        and t4h != "BULL"
        and (s_div or (rsi14[i] > 56.0 and rsi14[i] < rsi14[p]))
        and (upper_wick >= 0.70 * max(1e-9, body) or body >= 0.45 * rng)
        and v[i] >= vavg[i] * 1.10
    )
    sig_s3 = _gate("LONG" if s3_l else ("SHORT" if s3_s else "NEUTRAL"), allow_reversion=True)

    # 4. S4: MACD + VWAP + RSI + 8/200 EMA Sniper (Refined with RS + Anti-Chase)
    rsi_min6 = float(np.min(rsi14[max(0, i - 5):i + 1]))
    rsi_max6 = float(np.max(rsi14[max(0, i - 5):i + 1]))
    macd_up = ((ml[i] > ms[i]) and any(ml[i - k] <= ms[i - k] for k in (1, 2, 3) if i - k >= 0)) or (mh[i] > mh[p] and mh[p] <= mh[max(0, p - 1)])
    macd_dn = ((ml[i] < ms[i]) and any(ml[i - k] >= ms[i - k] for k in (1, 2, 3) if i - k >= 0)) or (mh[i] < mh[p] and mh[p] >= mh[max(0, p - 1)])
    s4_l = (
        c[i] > ema200[i]
        and t4h != "BEAR"
        and rs_long_ok
        and rsi_min6 < 58.0
        and rsi14[i] <= 66.0
        and rsi14[i] > rsi14[p]
        and macd_up
        and bull_c
        and c[i] > vw24[i]
        and c[i] > ema8[i]
        and l[i] <= ema21[i] + 0.85 * atr[i]
    )
    s4_s = (
        c[i] < ema200[i]
        and t4h != "BULL"
        and rs_short_ok
        and rsi_max6 > 42.0
        and rsi14[i] >= 34.0
        and rsi14[i] < rsi14[p]
        and macd_dn
        and bear_c
        and c[i] < vw24[i]
        and c[i] < ema8[i]
        and h[i] >= ema21[i] - 0.85 * atr[i]
    )
    sig_s4 = _gate("LONG" if s4_l else ("SHORT" if s4_s else "NEUTRAL"))

    # 5. S5: MTF 1D/4H/1H OB & FVG Retest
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

    s5_l = (
        in_dem_zone
        and bull_c
        and t4h != "BEAR"
        and (b_div or (rsi14[i] < 46.0 and rsi14[i] > rsi14[p]))
        and (lower_wick >= 0.70 * max(1e-9, body) or body >= 0.35 * atr[i])
    )
    s5_s = (
        in_sup_zone
        and bear_c
        and t4h != "BULL"
        and (s_div or (rsi14[i] > 54.0 and rsi14[i] < rsi14[p]))
        and (upper_wick >= 0.70 * max(1e-9, body) or body >= 0.35 * atr[i])
    )
    sig_s5 = _gate("LONG" if s5_l else ("SHORT" if s5_s else "NEUTRAL"), allow_reversion=True)

    # Standby R1: Broken 12H S/R Retest
    r1_l = t4h == "BULL" and rs_long_ok and c[p] > df["hi12"].values[p] and l[i] <= df["hi12"].values[p] * 1.004 and c[i] > df["hi12"].values[p] and bull_c
    r1_s = t4h == "BEAR" and rs_short_ok and c[p] < df["lo12"].values[p] and h[i] >= df["lo12"].values[p] * 0.996 and c[i] < df["lo12"].values[p] and bear_c
    sig_r1 = _gate("LONG" if r1_l else ("SHORT" if r1_s else "NEUTRAL"))

    # Standby R2: Stacked 8/13/21 EMA Momentum Bounce
    r2_l = t4h == "BULL" and rs_long_ok and adx[i] >= 22.0 and ema8[i] > ema13[i] > ema21[i] and l[i] <= ema13[i] * 1.002 and c[i] > ema8[i] and bull_c
    r2_s = t4h == "BEAR" and rs_short_ok and adx[i] >= 22.0 and ema8[i] < ema13[i] < ema21[i] and h[i] >= ema13[i] * 0.998 and c[i] < ema8[i] and bear_c
    sig_r2 = _gate("LONG" if r2_l else ("SHORT" if r2_s else "NEUTRAL"))

    return {
        "RS_MOMENTUM_PULLBACK": sig_s1,
        "SQUEEZE_IGNITION": sig_s2,
        "LIQ_SWEEP_RECLAIM": sig_s3,
        "MACD_VWAP_SNIPER": sig_s4,
        "MTF_OB_FVG_RETEST": sig_s5,
        "BROKEN_SR_RETEST": sig_r1,
        "EMA_RIBBON_MOMENTUM": sig_r2,
    }


# ==================== 3-TIER STRUCTURAL LEVELS (HIGH-WR CORE + RUNNER) ====================
def compute_levels_at_bar(
    df: pd.DataFrame, i: int, st: dict, side: str, sym: str
) -> tuple[float, float, float, float, float, float, float, str]:
    """
    Returns (cur_px, limit_px, sl_px, tp1_px, tp2_px, tp3_px, rr_tp3, reason)
    using a passive maker limit right inside the trigger close (avoids adverse selection).
    """
    cur_px = float(df["close"].values[i])
    atr = float(df["atr"].values[i])
    if cur_px <= 0 or atr <= 0 or side not in ("LONG", "SHORT"):
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "Wait for confirmed pullback/ignition trigger."

    highs, lows = df["high"].values, df["low"].values
    s = 1 if side == "LONG" else -1

    # Noise-resistant structural swing-wick SL (1.15 to 1.85 ATR)
    sw_lo = float(np.min(lows[max(0, i - 4):i + 1]))
    sw_hi = float(np.max(highs[max(0, i - 4):i + 1]))
    buf = 0.25 * atr
    raw_sl = (sw_lo - buf) if s == 1 else (sw_hi + buf)
    raw_dist = abs(cur_px - raw_sl)
    clamped_d = max(1.15 * atr, min(1.85 * atr, raw_dist))
    sl_px = (cur_px - clamped_d) if s == 1 else (cur_px + clamped_d)

    # Tight passive post-only Maker entry (0.05%-0.14% inside trigger close)
    passive_off = min(cur_px * 0.0014, max(cur_px * 0.0005, 0.07 * atr))
    limit_px = (cur_px - passive_off) if s == 1 else (cur_px + passive_off)

    risk_d = abs(limit_px - sl_px)
    sl_pct = risk_d / max(1e-9, limit_px)
    if sl_pct < MIN_SL_PCT or sl_pct > MAX_SL_PCT_SWING:
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"Filtered: SL {sl_pct*100:.2f}% outside safe bounds ({MIN_SL_PCT*100:.2f}%-{MAX_SL_PCT_SWING*100:.1f}%)"

    tp1_r = st.get("tp1_rr", 1.15)
    tp2_r = st.get("tp2_rr", 2.30)
    tp3_r = st.get("tp3_rr", 4.00)

    tp1_px = limit_px + risk_d * tp1_r * s
    tp2_px = limit_px + risk_d * tp2_r * s
    tp3_px = limit_px + risk_d * tp3_r * s
    if tp1_px <= 0 or tp2_px <= 0 or tp3_px <= 0:
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "Filtered: invalid target price"

    reason = (
        f"Maker {fmt_price(limit_px)} | SL {fmt_price(sl_px)} ({sl_pct*100:.2f}%) | "
        f"TP1 {tp1_r}R (50%+BE) | TP2 {tp2_r}R (30%) | Runner {tp3_r}R (20% Trail)"
    )
    return (
        round(cur_px, 8), round(limit_px, 8), round(sl_px, 8),
        round(tp1_px, 8), round(tp2_px, 8), round(tp3_px, 8),
        round(tp3_r, 2), reason
    )


# ==================== 60-DAY WALK-FORWARD BACKTESTER (3-TIER RUNNER + CHANDELIER TRAIL) ====================
def backtest_strategy_on_df(df: pd.DataFrame, st: dict, sym: str, turnover_usd: float) -> dict:
    n = len(df)
    if n < 150:
        return {"trades": 0, "wins": 0, "losses": 0, "be": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0, "exp_r": 0.0, "oos_wr": 0.0, "oos_trades": 0}

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr"].values
    rc = st["rule_code"]
    rt_cost = get_round_trip_cost(sym, turnover_usd, maker_entry=True)
    oos_split = n - min(720, n // 2)

    wins = losses = bes = 0
    oos_wins = oos_total = 0
    gross_win = gross_loss = net_sum = r_sum = 0.0

    i = 65
    end_idx = n - 3
    while i < end_idx:
        sigs = evaluate_signals_at_bar(df, i, mtf_zones=None, news_regime="NEUTRAL")
        side = sigs.get(rc, "NEUTRAL")
        if side not in ("LONG", "SHORT"):
            i += 1
            continue

        _, limit_px, sl_px, tp1_px, tp2_px, tp3_px, _, _ = compute_levels_at_bar(df, i, st, side, sym)
        if limit_px <= 0 or sl_px <= 0 or tp3_px <= 0:
            i += 1
            continue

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

        s = 1 if side == "LONG" else -1
        risk_pct = abs(limit_px - sl_px) / limit_px
        tp1_hit = False
        tp2_hit = False
        active_sl = sl_px
        peak_px = limit_px
        realized_ret = 0.0
        rem_weight = 1.0
        exit_bar = min(fill_bar + MAX_TRADE_HOLD_HOURS, n - 2)

        for k in range(fill_bar, exit_bar + 1):
            hi_k, lo_k, atr_k = highs[k], lows[k], max(1e-9, atrs[k])
            if side == "LONG":
                # Conservative: check stop before targets on same bar
                if lo_k <= active_sl:
                    realized_ret += rem_weight * ((active_sl - limit_px) / limit_px)
                    rem_weight = 0.0
                    exit_bar = k
                    break
                if hi_k > peak_px:
                    peak_px = hi_k
                if not tp1_hit and hi_k >= tp1_px:
                    tp1_hit = True
                    realized_ret += TP1_WEIGHT * ((tp1_px - limit_px) / limit_px)
                    rem_weight -= TP1_WEIGHT
                    active_sl = max(active_sl, limit_px * (1.0 + rt_cost))
                if not tp2_hit and hi_k >= tp2_px:
                    tp2_hit = True
                    realized_ret += TP2_WEIGHT * ((tp2_px - limit_px) / limit_px)
                    rem_weight -= TP2_WEIGHT
                    active_sl = max(active_sl, tp1_px)
                if hi_k >= tp3_px:
                    realized_ret += rem_weight * ((tp3_px - limit_px) / limit_px)
                    rem_weight = 0.0
                    exit_bar = k
                    break
                if tp2_hit:
                    active_sl = max(active_sl, peak_px - RUNNER_TRAIL_ATR * atr_k)
            else:
                if hi_k >= active_sl:
                    realized_ret += rem_weight * ((limit_px - active_sl) / limit_px)
                    rem_weight = 0.0
                    exit_bar = k
                    break
                if lo_k < peak_px:
                    peak_px = lo_k
                if not tp1_hit and lo_k <= tp1_px:
                    tp1_hit = True
                    realized_ret += TP1_WEIGHT * ((limit_px - tp1_px) / limit_px)
                    rem_weight -= TP1_WEIGHT
                    active_sl = min(active_sl, limit_px * (1.0 - rt_cost))
                if not tp2_hit and lo_k <= tp2_px:
                    tp2_hit = True
                    realized_ret += TP2_WEIGHT * ((limit_px - tp2_px) / limit_px)
                    rem_weight -= TP2_WEIGHT
                    active_sl = min(active_sl, tp1_px)
                if lo_k <= tp3_px:
                    realized_ret += rem_weight * ((limit_px - tp3_px) / limit_px)
                    rem_weight = 0.0
                    exit_bar = k
                    break
                if tp2_hit:
                    active_sl = min(active_sl, peak_px + RUNNER_TRAIL_ATR * atr_k)

        if rem_weight > 0.0:
            raw_r = ((closes[exit_bar] - limit_px) / limit_px) * s
            realized_ret += rem_weight * raw_r

        net_ret = realized_ret - rt_cost
        pnl_pct = net_ret * 100.0
        r_mult = net_ret / max(1e-6, risk_pct)
        net_sum += pnl_pct
        r_sum += r_mult

        is_oos = fill_bar >= oos_split
        if is_oos:
            oos_total += 1
        if pnl_pct > 0.08:
            wins += 1
            gross_win += pnl_pct
            if is_oos:
                oos_wins += 1
        elif pnl_pct < -0.08:
            losses += 1
            gross_loss += abs(pnl_pct)
        else:
            bes += 1

        i = exit_bar + 1

    total = wins + losses + bes
    wr = round((wins / total) * 100.0, 1) if total > 0 else 0.0
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (3.5 if gross_win > 0 else 0.0)
    exp_r = round(r_sum / total, 2) if total > 0 else 0.0
    oos_wr = round((oos_wins / oos_total) * 100.0, 1) if oos_total > 0 else wr
    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "be": bes,
        "win_rate": wr,
        "pf": pf,
        "net_pct": round(net_sum, 2),
        "exp_r": exp_r,
        "oos_wr": oos_wr,
        "oos_trades": oos_total,
    }


def build_when_to_enter_text(df: pd.DataFrame, st: dict) -> str:
    r = df.iloc[-2]
    rc = st["rule_code"]
    if rc == "RS_MOMENTUM_PULLBACK":
        return f"Wait for RS leader dip into EMA21 ({fmt_price(r['ema21'])}) / VWAP ({fmt_price(r['vwap24'])}) inside 4H trend."
    if rc == "SQUEEZE_IGNITION":
        return f"Wait for TTM squeeze ignition past {fmt_price(r['hi12'])} / {fmt_price(r['lo12'])} with 1.35x+ volume."
    if rc == "LIQ_SWEEP_RECLAIM":
        return f"Wait for sweep beyond {fmt_price(r['lo16'])} / {fmt_price(r['hi16'])} snapping back inside with divergence."
    if rc == "MACD_VWAP_SNIPER":
        return f"Wait for pullback reclaiming 8 EMA ({fmt_price(r['ema8'])}) & VWAP ({fmt_price(r['vwap24'])}) aligned with 200 EMA ({fmt_price(r['ema200'])})."
    if rc == "MTF_OB_FVG_RETEST":
        return f"Wait for retest of unmitigated 1D/4H/1H OB/FVG near {fmt_price(r['close'])}."
    return f"Wait for clean non-chased {st['name']} trigger near {fmt_price(r['close'])}."


def compute_margin_and_leverage(entry: float, sl: float) -> tuple[str, str]:
    if entry <= 0 or sl <= 0:
        return "Isolated 3x", "3x"
    sl_pct = abs(entry - sl) / entry
    if sl_pct <= 0:
        return "Isolated 3x", "3x"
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
        tp2 = safe_float(tr.get("tp"))
        tp3 = safe_float(tr.get("tp3")) or tp2
        if px <= 0 or entry <= 0:
            continue

        s = 1 if tr["side"] == "LONG" else -1
        rt_cost = get_round_trip_cost(sym, safe_float(tinfo.get("turnover_usd")), maker_entry=True)
        tr["mark_price"] = round(px, 8)
        tr["mark_str"] = fmt_price(px)
        raw_flt = ((px - entry) / entry) * s
        tr["floating_pnl_pct"] = round((raw_flt - rt_cost) * 100.0, 2)

        if tp1 > 0 and not tr.get("tp1_hit"):
            if (px >= tp1) if s == 1 else (px <= tp1):
                tr["tp1_hit"] = True
                tr["sl"] = round(entry * (1.0 + rt_cost * s), 8)
                sl = tr["sl"]

        if tp2 > 0 and not tr.get("tp2_hit"):
            if (px >= tp2) if s == 1 else (px <= tp2):
                tr["tp2_hit"] = True
                if tp1 > 0:
                    tr["sl"] = round(tp1, 8)
                    sl = tr["sl"]

        opened_ts = int(safe_float(tr.get("opened_ts"), now_ts))
        hold_hours = min(float(MAX_TRADE_HOLD_HOURS), max(0.0, (now_ts - opened_ts) / 3600.0))
        funding_8h = safe_float(tinfo.get("funding_rate"))
        signed_fund = (funding_8h * s) * (hold_hours / 8.0)

        outcome = None
        pnl_ret = 0.0
        hit_sl = (px <= sl) if s == 1 else (px >= sl)
        hit_tp3 = (px >= tp3) if s == 1 else (px <= tp3)

        if hit_tp3:
            r1 = ((tp1 - entry) / entry) * s if tp1 > 0 else ((tp3 - entry) / entry) * s
            r2 = ((tp2 - entry) / entry) * s if tp2 > 0 else ((tp3 - entry) / entry) * s
            r3 = ((tp3 - entry) / entry) * s
            pnl_ret = (TP1_WEIGHT * r1 + TP2_WEIGHT * r2 + TP3_WEIGHT * r3) - rt_cost - signed_fund
            outcome = "WIN"
        elif hit_sl:
            r_sl = ((sl - entry) / entry) * s
            if tr.get("tp2_hit") and tp1 > 0 and tp2 > 0:
                r1 = ((tp1 - entry) / entry) * s
                r2 = ((tp2 - entry) / entry) * s
                pnl_ret = (TP1_WEIGHT * r1 + TP2_WEIGHT * r2 + TP3_WEIGHT * r_sl) - rt_cost - signed_fund
                outcome = "WIN"
            elif tr.get("tp1_hit") and tp1 > 0:
                r1 = ((tp1 - entry) / entry) * s
                pnl_ret = (TP1_WEIGHT * r1 + (1.0 - TP1_WEIGHT) * r_sl) - rt_cost - signed_fund
                outcome = "WIN" if pnl_ret > 0.0005 else "BE"
            else:
                pnl_ret = r_sl - rt_cost - signed_fund
                outcome = "LOSS"
        elif ((now_ts - opened_ts) / 3600.0) >= MAX_TRADE_HOLD_HOURS:
            if tr.get("tp2_hit") and tp1 > 0 and tp2 > 0:
                pnl_ret = (TP1_WEIGHT * ((tp1 - entry) / entry) * s + TP2_WEIGHT * ((tp2 - entry) / entry) * s + TP3_WEIGHT * raw_flt) - rt_cost - signed_fund
            elif tr.get("tp1_hit") and tp1 > 0:
                pnl_ret = (TP1_WEIGHT * ((tp1 - entry) / entry) * s + (1.0 - TP1_WEIGHT) * raw_flt) - rt_cost - signed_fund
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
    open_longs = sum(1 for t in open_trades if t.get("side") == "LONG")
    open_shorts = sum(1 for t in open_trades if t.get("side") == "SHORT")
    now_ts = int(time.time())

    for ft in final_trades:
        if len(open_trades) >= MAX_OPEN_JOURNAL_TRADES:
            break
        side = ft["suggested_side"]
        if side == "LONG" and open_longs >= MAX_LONGS_PER_SCAN:
            continue
        if side == "SHORT" and open_shorts >= MAX_SHORTS_PER_SCAN:
            continue
        key = (ft["symbol"], ft["lead_strategy_id"])
        if key in open_keys:
            continue
        ent = safe_float(ft.get("limit_entry_px")) or safe_float(ft.get("entry_px"))
        sl = safe_float(ft.get("sl_px"))
        tp1 = safe_float(ft.get("tp1_px"))
        tp2 = safe_float(ft.get("tp_px"))
        tp3 = safe_float(ft.get("tp3_px")) or tp2
        if ent <= 0 or sl <= 0 or tp2 <= 0:
            continue
        rec = {
            "id": f"slive_{ft['lead_strategy_id']}_{ft['symbol']}_{now_ts}",
            "strategy_id": ft["lead_strategy_id"],
            "strategy_name": ft["lead_strategy_name"],
            "style": ft["lead_style"],
            "symbol": ft["symbol"],
            "side": side,
            "entry": ent,
            "entry_str": fmt_price(ent),
            "sl": sl,
            "sl_str": fmt_price(sl),
            "tp1": tp1,
            "tp1_str": fmt_price(tp1),
            "tp": tp2,
            "tp_str": fmt_price(tp2),
            "tp3": tp3,
            "tp3_str": fmt_price(tp3),
            "mark_price": safe_float(ft.get("entry_px"), ent),
            "mark_str": fmt_price(safe_float(ft.get("entry_px"), ent)),
            "tp1_hit": False,
            "tp2_hit": False,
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
        if side == "LONG":
            open_longs += 1
        else:
            open_shorts += 1


def evaluate_circuit_breaker(journal: dict) -> dict:
    live = journal.get("strategy_live_trades", [])
    closed = [t for t in live if t.get("status") in ("WIN", "LOSS", "BE")]
    recent3 = closed[-3:]
    consec_losses = len(recent3) == 3 and all(t.get("status") == "LOSS" for t in recent3)

    now_ts = int(time.time())
    day_closed = [t for t in closed if (now_ts - int(safe_float(t.get("opened_ts"), 0))) <= 86400]
    day_pnl = round(sum(safe_float(t.get("pnl_pct")) for t in day_closed), 2)

    if consec_losses or day_pnl <= -5.5:
        reason = "3 consecutive stops" if consec_losses else f"24H drawdown {day_pnl:+.2f}%"
        return {"tripped": True, "label": f"Circuit Breaker Active ({reason}): New Signals Paused"}
    return {"tripped": False, "label": "Circuit Breaker: Clear"}


def auto_replace_losing_strategies_30d(journal: dict):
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

        gbt = bt_global.get(sid, {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0, "exp_r": 0.0})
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
            "bt_exp_r": gbt.get("exp_r", 0.0),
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
    sym: str, side: str, turnover_usd: float, oi_usd: float, spread_pct: float,
    atr_pct: float, btc_ok: bool, squeeze_ok: bool, squeeze_label: str,
    trend_4h: str, trend_ok: bool, rs_6h: float, rs_24h: float,
    ext_ok: bool, ext_note: str, sl_pct: float, lead_bt: dict, funding_pct: float
) -> tuple[list[dict], int]:
    rs_ok = sym.startswith("BTC") or ((rs_6h >= 0 or rs_24h >= 0) if side == "LONG" else (rs_6h <= 0 or rs_24h <= 0))
    liq_ok = (turnover_usd >= MIN_TOP_SIGNAL_TURNOVER_USD and oi_usd >= MIN_TOP_SIGNAL_OI_USD and spread_pct <= MAX_TOP_SIGNAL_SPREAD_PCT)
    checks = [
        {"label": "Tier-1 Liquidity & Spread", "passed": liq_ok, "detail": f"Vol ${turnover_usd/1e6:.1f}M | OI ${oi_usd/1e6:.1f}M | Spread {spread_pct:.3f}%"},
        {"label": "Relative Strength vs BTC", "passed": rs_ok, "detail": f"6H {rs_6h:+.2f}% | 24H {rs_24h:+.2f}% vs BTC"},
        {"label": "Anti-Chase Gate", "passed": ext_ok, "detail": ext_note},
        {"label": "4H Trend Alignment", "passed": trend_ok, "detail": f"4H {trend_4h} vs {side}"},
        {"label": "BTC Market Guard", "passed": btc_ok, "detail": "Aligned with BTC regime" if btc_ok else "Blocked by BTC impulse guard"},
        {"label": "Contrarian Squeeze Guard", "passed": squeeze_ok, "detail": squeeze_label},
        {"label": "Healthy Movement ATR", "passed": MIN_TOP_SIGNAL_ATR_PCT <= atr_pct <= MAX_TOP_SIGNAL_ATR_PCT, "detail": f"{atr_pct:.2f}% 1H ATR"},
        {"label": "Tight Safe Stop-Loss", "passed": (MIN_SL_PCT <= sl_pct <= MAX_SL_PCT_SWING), "detail": f"SL {sl_pct*100:.2f}% (3-Tier Runner 4R)"},
        {"label": "60D Backtest Edge", "passed": (lead_bt["trades"] < 3 or (lead_bt["pf"] >= 1.25 and lead_bt["win_rate"] >= 48.0)), "detail": f"{lead_bt['wins']}W/{lead_bt['losses']}L | WR {lead_bt['win_rate']}% | PF {lead_bt['pf']} | Exp {lead_bt.get('exp_r', 0):+.2f}R"},
        {"label": "Funding Rate Fair", "passed": not ((side == "LONG" and funding_pct > 0.05) or (side == "SHORT" and funding_pct < -0.05)), "detail": f"Funding {funding_pct:+.4f}%"},
    ]
    passed = sum(1 for c in checks if c["passed"])
    return checks, passed


def run_cli_backtest(top_n: int = 25):
    print(f"Running 60-day bar-by-bar 3-tier runner backtest across top {top_n} liquid crypto perpetuals...")
    symbols, ticker_map = fetch_delta_universe(top_n)
    df_btc = fetch_candles("BTCUSD", LOOKBACK_HOURS) if "BTCUSD" in ticker_map else None
    pool = [STRATEGY_CATALOG[sid] for sid in DEFAULT_ACTIVE_IDS]
    agg = {st["id"]: {"name": st["name"], "trades": 0, "wins": 0, "losses": 0, "be": 0, "gw": 0.0, "gl": 0.0, "net": 0.0, "r_sum": 0.0} for st in pool}

    scanned = 0
    for sym in symbols:
        tinfo = ticker_map[sym]
        if tinfo["turnover_usd"] < MIN_TOP_SIGNAL_TURNOVER_USD:
            continue
        df = df_btc.copy() if (sym == "BTCUSD" and df_btc is not None) else fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue
        df = attach_btc_relative_strength(df, df_btc, is_btc=sym.startswith("BTC"))
        scanned += 1
        for st in pool:
            res = backtest_strategy_on_df(df, st, sym, tinfo["turnover_usd"])
            a = agg[st["id"]]
            a["trades"] += res["trades"]
            a["wins"] += res["wins"]
            a["losses"] += res["losses"]
            a["be"] += res["be"]
            a["net"] += res["net_pct"]
            a["r_sum"] += res["exp_r"] * res["trades"]
            if res["net_pct"] > 0:
                a["gw"] += res["net_pct"]
            else:
                a["gl"] += abs(res["net_pct"])
        time.sleep(0.03)

    print(f"\n60D Backtest Summary ({scanned} Tier-1 liquid crypto pairs | 50% TP1->BE, 30% TP2, 20% 4R Chandelier Runner):")
    print(f"{'Strategy':38s} | {'Trades':6s} | {'W/L/BE':11s} | {'WinRate':7s} | {'Exp(R)':7s} | {'NetPnL%':8s}")
    print("-" * 92)
    for sid, a in agg.items():
        wr = (a["wins"] / a["trades"] * 100.0) if a["trades"] else 0.0
        exp_r = (a["r_sum"] / a["trades"]) if a["trades"] else 0.0
        print(f"{a['name'][:38]:38s} | {a['trades']:6d} | {a['wins']:3d}/{a['losses']:3d}/{a['be']:3d} | {wr:6.1f}% | {exp_r:+6.2f}R | {a['net']:+7.2f}%")


def main():
    parser = argparse.ArgumentParser(description="APEX HQ Momentum + High-WR Crypto Engine")
    parser.add_argument("--backtest", action="store_true", help="Run 60D backtest report and exit")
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
    squeeze_guard = evaluate_contrarian_squeeze_guard(fg, news, btc_guard)

    update_strategy_live_trades(journal, ticker_map)
    auto_replace_losing_strategies_30d(journal)
    circuit_breaker = evaluate_circuit_breaker(journal)
    active_pool = get_active_strategy_pool(journal)

    bt_global_acc = {
        st["id"]: {"trades": 0, "wins": 0, "losses": 0, "be": 0, "gw": 0.0, "gl": 0.0, "net_pct": 0.0, "r_sum": 0.0}
        for st in active_pool
    }

    watchlist = []
    coin_charts = {}

    for sym in symbols:
        df = df_btc.copy() if (sym == "BTCUSD" and df_btc is not None) else fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue

        is_btc = sym.startswith("BTC")
        df = attach_btc_relative_strength(df, df_btc, is_btc=is_btc)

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
        oi_usd = round(safe_float(tinfo.get("oi_usd")), 0)
        spread_pct = safe_float(tinfo.get("spread_pct"), 0.05)
        funding_pct = round(safe_float(tinfo.get("funding_rate")) * 100.0, 4)
        rs_6h = safe_float(r["rs_6h"])
        rs_24h = safe_float(r["rs_24h"])
        adx_val = round(safe_float(r["adx"]), 1)
        vol_surge_x = round(safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"])), 2)
        entry_ist = ts_to_ist_str(entry_ts)
        mtf_zones = extract_mtf_zones(df, cur_px)
        trend_4h = str(r["trend_4h"])

        sig_map = evaluate_signals_at_bar(df, i_closed, mtf_zones=mtf_zones, news_regime=news["regime"])
        coin_strats = []

        for idx, st in enumerate(active_pool, start=1):
            live_vote = sig_map.get(st["rule_code"], "NEUTRAL")
            s_entry, s_limit, s_sl, s_tp1, s_tp2, s_tp3, s_rr, s_reason = compute_levels_at_bar(df, i_closed, st, live_vote, sym)
            if live_vote in ("LONG", "SHORT") and s_limit <= 0:
                live_vote = "NEUTRAL"

            # Full 60D backtest on Tier-1 liquid coins
            is_tier1 = turnover_usd >= MIN_TOP_SIGNAL_TURNOVER_USD and oi_usd >= MIN_TOP_SIGNAL_OI_USD
            bt = backtest_strategy_on_df(df, st, sym, turnover_usd) if is_tier1 else {
                "trades": 0, "wins": 0, "losses": 0, "be": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0, "exp_r": 0.0, "oos_wr": 0.0, "oos_trades": 0
            }
            ga = bt_global_acc[st["id"]]
            ga["trades"] += bt["trades"]
            ga["wins"] += bt["wins"]
            ga["losses"] += bt["losses"]
            ga["be"] += bt["be"]
            ga["net_pct"] += bt["net_pct"]
            ga["r_sum"] += bt["exp_r"] * bt["trades"]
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
                "tp3_px": s_tp3,
                "rr_ratio": s_rr,
                "level_reason": s_reason,
                "easy_how_it_works": st["easy_how_it_works"],
                "when_to_enter": build_when_to_enter_text(df, st),
                "live_signal": live_vote,
                "win_rate_6m": bt["win_rate"],
                "pf_6m": bt["pf"],
                "net_pct_6m": bt["net_pct"],
                "exp_r_60d": bt["exp_r"],
                "wins_6m": bt["wins"],
                "losses_6m": bt["losses"],
                "trades_6m": bt["trades"],
                "wr_30d_oos": bt["oos_wr"],
            })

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

        if agreeing:
            agreeing.sort(key=lambda s: (s["pf_6m"] >= 1.25, s["exp_r_60d"], s["pf_6m"], -s["category_priority"]), reverse=True)
            lead = agreeing[0]
            limit_px = lead["limit_entry_px"]
            sl_px, tp1_px, tp2_px, tp3_px, rr_ratio = lead["sl_px"], lead["tp1_px"], lead["tp_px"], lead["tp3_px"], lead["rr_ratio"]
            lead_strat_id, lead_strat_name, lead_style = lead["id"], lead["name"], lead["style"]
            lead_bt = {
                "trades": lead["trades_6m"], "wins": lead["wins_6m"], "losses": lead["losses_6m"],
                "win_rate": lead["win_rate_6m"], "pf": lead["pf_6m"], "net_pct": lead["net_pct_6m"], "exp_r": lead["exp_r_60d"]
            }
            plan_notes = [lead["level_reason"]]
        else:
            limit_px = sl_px = tp1_px = tp2_px = tp3_px = rr_ratio = 0.0
            lead_strat_id, lead_strat_name, lead_style = coin_strats[0]["id"], coin_strats[0]["name"], coin_strats[0]["style"]
            lead_bt = {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_pct": 0.0, "exp_r": 0.0}
            plan_notes = []

        overext, dist_ema_atr, ext_note = check_extension_at(df, i_closed, side) if side in ("LONG", "SHORT") else (False, 0.0, "Waiting for pullback")
        sl_pct = abs(limit_px - sl_px) / max(1e-9, limit_px) if (limit_px > 0 and sl_px > 0) else 0.0
        margin_label, lev_str = compute_margin_and_leverage(limit_px or cur_px, sl_px)

        btc_ok = is_btc or not ((side == "LONG" and btc_guard["block_alt_longs"]) or (side == "SHORT" and btc_guard["block_alt_shorts"]))
        squeeze_ok = is_btc or not ((side == "SHORT" and squeeze_guard["block_shorts"]) or (side == "LONG" and squeeze_guard["block_longs"]))
        trend_ok = (side == "LONG" and trend_4h != "BEAR") or (side == "SHORT" and trend_4h != "BULL")
        bt_edge_ok = (lead_bt["trades"] < 3) or (lead_bt["pf"] >= 1.25 and lead_bt["win_rate"] >= 48.0)

        checklist, chk_passed = build_quality_checklist(
            sym, side, turnover_usd, oi_usd, spread_pct, atr_pct,
            btc_ok, squeeze_ok, squeeze_guard["label"], trend_4h, trend_ok,
            rs_6h, rs_24h, not overext, ext_note, sl_pct, lead_bt, funding_pct
        )

        # Momentum Power Score (rewards RS leadership + ADX + volume expansion + checklist quality)
        dir_rs = (rs_6h + 0.5 * rs_24h) if side == "LONG" else (-(rs_6h + 0.5 * rs_24h) if side == "SHORT" else 0.0)
        momentum_score = round(min(99.0, max(10.0, 45.0 + dir_rs * 5.0 + max(0.0, adx_val - 15.0) * 0.8 + min(15.0, vol_surge_x * 6.0))), 1) if side != "NEUTRAL" else 0.0

        if side in ("LONG", "SHORT"):
            base_wr = lead_bt["win_rate"] if lead_bt["trades"] >= 3 else 56.0
            setup_score = round(min(94.0, max(40.0, 0.45 * base_wr + 3.4 * chk_passed + min(10.0, len(agreeing) * 3.5) + min(6.0, max(0.0, dir_rs)))), 1)
        else:
            setup_score = 0.0

        min_chk_required = 9 if session_info["tighten_gate"] else 8
        top_signal_ok = bool(
            side in ("LONG", "SHORT")
            and not circuit_breaker["tripped"]
            and turnover_usd >= MIN_TOP_SIGNAL_TURNOVER_USD
            and oi_usd >= MIN_TOP_SIGNAL_OI_USD
            and spread_pct <= MAX_TOP_SIGNAL_SPREAD_PCT
            and MIN_TOP_SIGNAL_ATR_PCT <= atr_pct <= MAX_TOP_SIGNAL_ATR_PCT
            and btc_ok
            and squeeze_ok
            and trend_ok
            and not overext
            and bt_edge_ok
            and chk_passed >= min_chk_required
            and limit_px > 0
        )

        why_text = (
            f"{lead_strat_name} ({side}) on Tier-1 pair (${turnover_usd/1e6:.1f}M vol, ${oi_usd/1e6:.1f}M OI). "
            f"RS vs BTC: {rs_6h:+.2f}% (6H) / {rs_24h:+.2f}% (24H) | {ext_note}. "
            f"3-Tier Exit: 50% TP1 ({fmt_price(tp1_px)}) + BE, 30% TP2 ({fmt_price(tp2_px)}), 20% Runner ({fmt_price(tp3_px)}). "
            f"60D Backtest: {lead_bt['wins']}W/{lead_bt['losses']}L (WR {lead_bt['win_rate']}%, PF {lead_bt['pf']}, Exp {lead_bt['exp_r']:+.2f}R)."
            if side in ("LONG", "SHORT")
            else f"No clean early setup on {sym}. {coin_strats[0]['when_to_enter']}"
        )

        top_proof = [
            {"name": s["name"], "wr": s["win_rate_6m"], "pf": s["pf_6m"], "trades": s["trades_6m"], "oos": s["wr_30d_oos"], "exp_r": s["exp_r_60d"]}
            for s in agreeing[:3]
        ]

        plan_steps = [
            f"Place Post-Only Maker Limit {side} at {fmt_price(limit_px)} (Isolated {lev_str}, cancel if unfilled in 2H).",
            f"Hard Stop-Loss at {fmt_price(sl_px)} ({sl_pct*100:.2f}% risk).",
            f"TP1 ({fmt_price(tp1_px)}): book 50% and move SL to Breakeven + fees.",
            f"TP2 ({fmt_price(tp2_px)}): book 30% and move SL to TP1. Let final 20% run to TP3 ({fmt_price(tp3_px)}) trailing 2.2 ATR.",
        ] if side in ("LONG", "SHORT") else []

        watchlist.append({
            "symbol": sym,
            "timeframe": "1H",
            "atr_pct": atr_pct,
            "turnover_usd": turnover_usd,
            "oi_usd": oi_usd,
            "spread_pct": spread_pct,
            "rs_6h": rs_6h,
            "rs_24h": rs_24h,
            "momentum_score": momentum_score,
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
            "bt_summary_6m": f"WR {lead_bt['win_rate']}% | PF {lead_bt['pf']} | {lead_bt['exp_r']:+.2f}R",
            "grade": "A+" if chk_passed >= 10 else ("A" if chk_passed >= 9 else ("B" if chk_passed >= 8 else "WAIT")),
            "grade_label": f"{chk_passed}/10 | RS {rs_6h:+.1f}% | {ext_note}" if side != "NEUTRAL" else f"WAIT | 4H {trend_4h}",
            "entry_candle_ts": entry_ts,
            "entry_time_ist": entry_ist,
            "entry_px": round(cur_px, 8),
            "limit_entry_px": round(limit_px, 8) if limit_px > 0 else 0.0,
            "sl_px": sl_px,
            "tp1_px": tp1_px,
            "tp_px": tp2_px,
            "tp3_px": tp3_px,
            "entry_str": fmt_price(cur_px),
            "limit_entry_str": fmt_price(limit_px) if limit_px > 0 else "--",
            "sl_str": fmt_price(sl_px) if sl_px > 0 else "--",
            "tp1_str": fmt_price(tp1_px) if tp1_px > 0 else "--",
            "tp_str": fmt_price(tp2_px) if tp2_px > 0 else "--",
            "tp3_str": fmt_price(tp3_px) if tp3_px > 0 else "--",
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

    # Sort by qualification, checklist quality, momentum leadership, setup score, and liquidity
    watchlist.sort(
        key=lambda x: (x["top_signal_ok"], x["suggested_side"] != "NEUTRAL", x["checklist_passed"], x["momentum_score"], x["win_prob"], x["turnover_usd"]),
        reverse=True,
    )
    for idx, c in enumerate(watchlist, start=1):
        c["rank"] = idx

    qualified = [c for c in watchlist if c["top_signal_ok"]]
    final_trades = []
    l_cnt = s_cnt = 0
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
            f"Correlation Cap Active: Showing top {l_cnt} LONG / {s_cnt} SHORT Tier-1 setups (max 2 per direction)."
            if (l_cnt >= 2 or s_cnt >= 2)
            else ""
        ),
    }

    record_new_top_signals_to_journal(journal, final_trades)
    save_journal(journal)

    bt_global = {}
    for sid, ga in bt_global_acc.items():
        wr = round((ga["wins"] / ga["trades"]) * 100.0, 1) if ga["trades"] else 0.0
        pf = round(ga["gw"] / ga["gl"], 2) if ga["gl"] > 0 else (3.5 if ga["gw"] > 0 else 0.0)
        exp_r = round(ga["r_sum"] / ga["trades"], 2) if ga["trades"] else 0.0
        bt_global[sid] = {
            "trades": ga["trades"], "wins": ga["wins"], "losses": ga["losses"],
            "win_rate": wr, "pf": pf, "net_pct": round(ga["net_pct"], 2), "exp_r": exp_r
        }

    strategy_accuracy = build_strategy_accuracy_report(journal, active_pool, bt_global)
    open_backend = [t for t in journal.get("strategy_live_trades", []) if t.get("status") == "OPEN"]

    any_caution = (
        btc_guard["block_alt_longs"]
        or btc_guard["block_alt_shorts"]
        or squeeze_guard["block_shorts"]
        or squeeze_guard["block_longs"]
        or session_info["tighten_gate"]
    )
    market_status = {
        "level": "PAUSED" if (news["regime"] == "MARKET_BREAK" or circuit_breaker["tripped"]) else ("CAUTION" if any_caution else "READY"),
        "title": circuit_breaker["label"] if circuit_breaker["tripped"] else (
            squeeze_guard["label"] if (squeeze_guard["block_shorts"] or squeeze_guard["block_longs"]) else news["regime_label"]
        ),
        "detail": f"{btc_guard['label']} | {session_info['session']} | News: {news['fast_momentum_count']} Fast / {news['market_break_count']} Break",
    }

    dashboard = {
        "updated_ist": now_ist_str(),
        "pool_size_tested": len(active_pool),
        "scanned_coins": len(watchlist),
        "fear_greed": fg,
        "news_guard": news,
        "btc_guard": btc_guard,
        "squeeze_guard": squeeze_guard,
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
        f"Done. Active Strategies: {len(active_pool)} | Tier-1+ Crypto Coins: {len(watchlist)} "
        f"| Top Momentum Signals: {len(final_trades)} ({l_cnt}L/{s_cnt}S) | Squeeze Guard: {squeeze_guard['label']}"
    )


if __name__ == "__main__":
    main()
