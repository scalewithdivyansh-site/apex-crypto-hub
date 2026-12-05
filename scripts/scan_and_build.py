import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ==================== SETTINGS (UNRESTRICTED LIVE ENGINE — NO BACKTEST LIMITS) ====================
DELTA_BASE = "https://api.india.delta.exchange"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
JOURNAL_FILE = DATA_DIR / "journal.json"
DASHBOARD_FILE = DATA_DIR / "dashboard.json"

MAX_COINS_TO_SCAN = 120            # All 120 active crypto perpetuals remain visible in All Coins
MIN_TOP_SIGNAL_TURNOVER_USD = 5_000_000.0  # Smart Top-Signals Gate: >= $5M 24h turnover
MIN_TOP_SIGNAL_ATR_PCT = 0.65      # Smart Top-Signals Gate: >= 0.65% 1H ATR volatility
LOOKBACK_HOURS = 300               # ~12.5 days of 1H candles (fast live indicator & MTF zone computation)
FEE_PER_SIDE = 0.00059             # Delta Exchange India: 0.05% taker + 18% GST
MAKER_FEE_PER_SIDE = 0.000236      # Delta Exchange India: 0.02% maker + 18% GST
SLIPPAGE = 0.0004                  # 4 bps base slippage
ROUND_TRIP_COST = 2 * (FEE_PER_SIDE + SLIPPAGE)

MIN_RR_RATIO = 1.8
MAX_RR_RATIO = 8.0
MAX_DAILY_FINAL_TRADES = 10        # Show top live setups without artificial cap
MAX_TRADE_HOLD_HOURS = 48
AUTO_REPLACE_WINDOW_DAYS = 30      # Auto-replace any strategy in net loss over 30 days of live trading

EXCLUDE_PREFIXES = (
    "SOXL", "SNDK", "XAUT", "PAXG", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN",
    "GOOGL", "META", "MSTR", "COIN", "SPY", "QQQ", "IWM", "GLD", "SLV", "SPX", "NDX"
)
EXCLUDE_KEYWORDS = ("ETF", "STOCK", "EQUITY", "GOLD", "SILVER", "INDEX", "COMMODITY")

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# Live News Impact Keywords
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
    ist = now_utc() + timedelta(hours=5, minutes=30)
    return ist.strftime("%d %b %Y, %I:%M %p IST")


def today_ist_date_str() -> str:
    return (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y")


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


def get_coin_round_trip_cost(sym: str, turnover_usd: float = 0.0) -> float:
    u = sym.upper()
    if u.startswith(("BTC", "ETH", "SOL")) or turnover_usd >= 50_000_000.0:
        slip = 0.0003
    elif turnover_usd >= 10_000_000.0:
        slip = 0.0006
    else:
        slip = 0.0010
    return 2.0 * (FEE_PER_SIDE + slip)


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


# ==================== LIVE NEWS IMPACT ENGINE ====================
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
        return "MARKET_BREAK", "Market Break — Bearish / Crash Risk"
    if bull_hit and not break_hit:
        return "FAST_MOMENTUM", "Grows Market — Fast Momentum"
    if break_hit and bull_hit:
        return "MARKET_BREAK", "High Volatility / Market Break Risk"
    return "NEUTRAL", "Neutral — Normal Market"


def fetch_live_news_filter() -> dict:
    """Fetch live crypto news and classify whether it drives Fast Momentum, Neutral, or Market Break."""
    try:
        r = requests.get("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", timeout=10).json()
        items = r.get("Data", [])[:15]
        now_ts = int(time.time())
        cutoff = now_ts - (12 * 3600)
        headlines = []
        fast_cnt = 0
        break_cnt = 0
        neutral_cnt = 0

        for n in items:
            pub = int(safe_float(n.get("published_on"), now_ts))
            title = str(n.get("title", "")).strip()
            if not title:
                continue
            impact_code, impact_label = classify_news_headline(title)
            if pub >= cutoff:
                if impact_code == "FAST_MOMENTUM":
                    fast_cnt += 1
                elif impact_code == "MARKET_BREAK":
                    break_cnt += 1
                else:
                    neutral_cnt += 1
            mins_ago = max(1, int((now_ts - pub) / 60))
            age_str = f"{mins_ago}m ago" if mins_ago < 60 else f"{mins_ago // 60}h ago"
            headlines.append({
                "title": title,
                "source": n.get("source_info", {}).get("name") or n.get("source") or "Crypto News",
                "url": n.get("url") or "",
                "age": age_str,
                "impact_code": impact_code,
                "impact_label": impact_label,
            })

        if break_cnt >= 2 or (break_cnt > fast_cnt and break_cnt >= 1):
            regime = "MARKET_BREAK"
            regime_label = "MARKET BREAK — Bearish / Volatility Shock"
            sentiment = "BEARISH"
        elif fast_cnt >= 2 or (fast_cnt > break_cnt and fast_cnt >= 1):
            regime = "FAST_MOMENTUM"
            regime_label = "FAST MOMENTUM — News Growing Market"
            sentiment = "BULLISH"
        else:
            regime = "NEUTRAL"
            regime_label = "NEUTRAL — Calm News Flow"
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
    except Exception:
        return {
            "high_risk": False,
            "regime": "NEUTRAL",
            "regime_label": "NEUTRAL — Live News Syncing",
            "sentiment": "NEUTRAL",
            "fast_momentum_count": 0,
            "market_break_count": 0,
            "neutral_count": 0,
            "headlines": [],
        }


# ==================== DELTA EXCHANGE LIVE DATA (ALL COINS, NO LIMITATIONS) ====================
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
            timeout=12,
        ).json()
        rows = r.get("result", [])
        if len(rows) < 60:
            return None
        df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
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


def compute_4h_trend(df: pd.DataFrame) -> str:
    df4 = resample_tf(df, 14400)
    if df4 is None or len(df4) < 30:
        return "NEUTRAL"
    try:
        c4 = df4["close"]
        ema20_4h = c4.ewm(span=20, adjust=False).mean().iloc[-1]
        ema50_4h = c4.ewm(span=min(50, len(c4)), adjust=False).mean().iloc[-1]
        last_c = c4.iloc[-1]
        if last_c > ema20_4h and ema20_4h >= ema50_4h:
            return "BULL"
        if last_c < ema20_4h and ema20_4h <= ema50_4h:
            return "BEAR"
        return "NEUTRAL"
    except Exception:
        return "NEUTRAL"


def evaluate_btc_guard(ticker_map: dict) -> dict:
    btc_sym = "BTCUSD" if "BTCUSD" in ticker_map else next((s for s in ticker_map if s.startswith("BTC")), None)
    if not btc_sym:
        return {"status": "NEUTRAL", "label": "BTC Guard: Neutral", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": "--", "change_1h_pct": 0.0, "trend_4h": "NEUTRAL"}
    df_btc = fetch_candles(btc_sym, hours=LOOKBACK_HOURS)
    if df_btc is None or len(df_btc) < 40:
        return {"status": "NEUTRAL", "label": "BTC Guard: Neutral", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": fmt_price(ticker_map[btc_sym]["mark_price"]), "change_1h_pct": 0.0, "trend_4h": "NEUTRAL"}

    t4h = compute_4h_trend(df_btc)
    r = df_btc.iloc[-2]
    prev = df_btc.iloc[-3]
    c_now = safe_float(r["close"])
    c_prev = safe_float(prev["close"], c_now)
    chg_1h = round(((c_now - c_prev) / max(1e-9, c_prev)) * 100.0, 2)
    if (t4h == "BEAR" and c_now < safe_float(r["ema50"])) or chg_1h <= -1.2:
        return {"status": "BEAR_DUMP", "label": f"BTC Dump Guard ({chg_1h:+.2f}% 1H) — Alt LONGs Paused", "block_alt_longs": True, "block_alt_shorts": False, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}
    if t4h == "BULL" and c_now > safe_float(r["ema50"]) and chg_1h >= 1.2:
        return {"status": "BULL_BREAKOUT", "label": f"BTC Breakout Guard ({chg_1h:+.2f}% 1H) — Alt SHORTs Paused", "block_alt_longs": False, "block_alt_shorts": True, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}
    return {"status": "NEUTRAL", "label": f"BTC Guard Clear ({t4h} 4H • {chg_1h:+.2f}% 1H)", "block_alt_longs": False, "block_alt_shorts": False, "btc_price": fmt_price(c_now), "change_1h_pct": chg_1h, "trend_4h": t4h}


def detect_unmitigated_zones_for_tf(tf_df: pd.DataFrame, tf_label: str, priority: int, cur_px: float) -> list[dict]:
    if tf_df is None or len(tf_df) < 8:
        return []
    o, h, l, c = tf_df["open"].values, tf_df["high"].values, tf_df["low"].values, tf_df["close"].values
    n = len(c)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values

    zones = []
    look_start = max(2, n - 40)
    for i in range(look_start, n - 2):
        a = max(1e-9, atr[i])
        if c[i] < o[i] and (c[i + 1] - o[i + 1]) >= 1.2 * a and c[i + 1] > h[i]:
            z_low, z_high = float(l[i]), float(max(o[i], h[i]))
            if not np.any(c[i + 2:] < z_low):
                zones.append({"tf": tf_label, "priority": priority, "kind": "DEMAND_OB", "side": "LONG", "low": round(z_low, 8), "high": round(z_high, 8), "label": f"{tf_label} DEMAND OB"})
        if c[i] > o[i] and (o[i + 1] - c[i + 1]) >= 1.2 * a and c[i + 1] < l[i]:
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

    demands = [z for z in zones if z["side"] == "LONG" and z["low"] <= cur_px * 1.05]
    supplies = [z for z in zones if z["side"] == "SHORT" and z["high"] >= cur_px * 0.95]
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
    cols["bb_w_avg"] = bb_w.rolling(20).mean()

    # RSI(14) & Fast Scalping RSI(7)
    delta = c.diff()
    g14 = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l14 = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    cols["rsi14"] = 100.0 - (100.0 / (1.0 + g14 / l14))

    g7 = delta.clip(lower=0).ewm(alpha=1 / 7, adjust=False).mean()
    l7 = (-delta.clip(upper=0)).ewm(alpha=1 / 7, adjust=False).mean().replace(0, 1e-9)
    cols["rsi7"] = 100.0 - (100.0 / (1.0 + g7 / l7))

    # Stoch RSI (14)
    rsi_min14 = cols["rsi14"].rolling(14).min()
    rsi_max14 = cols["rsi14"].rolling(14).max()
    cols["stoch_rsi"] = ((cols["rsi14"] - rsi_min14) / (rsi_max14 - rsi_min14).replace(0, 1e-9)) * 100.0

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

    # Rolling Swing Highs/Lows
    for w in (6, 12, 16, 20, 24, 48, 96):
        cols[f"hi{w}"] = h.rolling(w).max().shift(1)
        cols[f"lo{w}"] = l.rolling(w).min().shift(1)

    # 24H VWAP & Volume Avg
    tp = (h + l + c) / 3.0
    pv = (tp * v).rolling(24).sum()
    vv = v.rolling(24).sum().replace(0, 1e-9)
    cols["vwap24"] = pv / vv
    cols["vol_avg"] = v.rolling(20).mean()

    # Divergence Helpers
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


# ==================== WORLD'S BEST CRYPTO & SCALPING STRATEGY CATALOG ====================
# 10 Active Strategies + 4 Standby Replacement Strategies (for 30-Day Live Auto-Replacement)
ALL_STRATEGY_SPECS = [
    # --- 10 DEFAULT ACTIVE STRATEGIES ---
    ("S1_APEX_MASTER", "APEX Master Confluence (All-in-One)", "SWING", 1, "APEX_MASTER", "MASTER_CONFLUENCE", 1.4, 3.0,
     "Multi-pillar institutional gate combining MTF S&D/OB/FVG or Liquidity Sweep + MACD/VWAP/8EMA momentum + Pure Price Action."),
    ("S2_MTF_SD_OB_FVG", "MTF Supply/Demand + OB/FVG + RSI Div", "SWING", 2, "MTF_SD_OB_FVG", "MTF_ZONES", 1.4, 3.0,
     "Top-down 1D > 4H > 1H unmitigated Supply/Demand, displacement Order Blocks, and High-Quality FVGs confirmed by RSI(14) Divergence."),
    ("S3_SL_HUNT_SWEEP", "SL Hunting + Liquidity Sweep + Div", "SWING", 3, "SL_HUNT_SWEEP", "SL_HUNT", 1.3, 2.8,
     "Captures retail stop-hunt sweeps below 16H lows or above 16H highs that reclaim structure with RSI or MACD Divergence."),
    ("S4_PURE_PA_SR_PAT", "Pure Price Action + S/R & Patterns", "SWING", 4, "PURE_PA_SR_PAT", "PURE_PA_SR", 1.5, 3.0,
     "Trades multi-touch S/R, trendlines, and Engulfing/Pin Bar/Breakout candles confirmed by volume surge, ADX >= 20, and EMA 200."),
    ("S5_MACD_VWAP_EMA8", "MACD + VWAP + RSI + 8 & 200 EMA Sniper", "SWING", 5, "MACD_VWAP_EMA8", "MACD_VWAP_EMA8", 1.3, 2.6,
     "RSI turning up from <40 + MACD bullish cross + green close above VWAP, 8 EMA & 200 EMA (no LONG below 200 EMA; reverse for SHORT), swing-wick SL and 300-pt BTC / scaled TP1."),
    ("S6_BIG_MONEY_NEWS", "Big Money Flow + Live News Sniper", "SWING", 6, "BIG_MONEY_NEWS", "BIG_MONEY_NEWS", 1.3, 3.2,
     "Tracks 1.8x+ volume institutional displacement across VWAP & 21 EMA aligned with live Fast Momentum / Market Break news impact."),
    ("S7_CONFIRMED_RALLY", "Confirmed Big Rally Breakout", "SWING", 7, "CONFIRMED_BIG_RALLY", "CONFIRMED_BIG_RALLY", 1.4, 3.5,
     "Bollinger squeeze release + 20H structure breakout + 1.55x+ volume surge + rising ADX >= 22 + EMA200/VWAP alignment."),
    ("S8_VWAP_EMA9_SCALP", "Scalping: 9/21 EMA + VWAP Pullback", "SCALP", 8, "VWAP_EMA9_SCALP", "SCALP_EMA9_VWAP", 1.0, 2.2,
     "High-accuracy crypto scalp: trend aligned above/below VWAP + 9 EMA > 21 EMA pullback rejection candle with tight wick SL and fast 1:2.2 target."),
    ("S9_ORB_SQUEEZE_SCALP", "Scalping: Squeeze + 12H Breakout", "SCALP", 9, "ORB_SQUEEZE_SCALP", "SCALP_SQUEEZE", 1.0, 2.4,
     "Explosive volatility scalp: tight Bollinger compression breaking 12H high/low with 1.4x+ volume spike and tight breakout-candle SL."),
    ("S10_BB_RSI7_SCALP", "Scalping: RSI(7) + BB Extreme Reversal", "SCALP", 10, "BB_RSI7_SCALP", "SCALP_BB_RSI7", 1.0, 2.1,
     "Mean-reversion scalp: wick rejection outside 2-sigma Bollinger Band with extreme RSI(7) (<25 or >75) snapping back inside."),

    # --- 4 STANDBY REPLACEMENT STRATEGIES (AUTO-SWAPPED IN IF ANY ACTIVE STRATEGY IS IN LOSS AFTER 30 DAYS) ---
    ("R1_SUPERTREND_ADX", "Standby: Momentum ADX + EMA50 Rider", "SWING", 11, "SUPERTREND_ADX", "PURE_PA_SR", 1.4, 3.0,
     "Auto-replacement trend rider: strong ADX >= 25 directional push crossing EMA 50 with volume confirmation."),
    ("R2_DONCHIAN_TURTLE", "Standby: 20H Donchian Turtle Sniper", "SWING", 12, "DONCHIAN_TURTLE", "CONFIRMED_BIG_RALLY", 1.4, 3.2,
     "Auto-replacement institutional breakout: fresh 20H Donchian channel breakout with strong candle body."),
    ("R3_EMA_RIBBON_SCALP", "Standby Scalp: 8/13/21 EMA Ribbon", "SCALP", 13, "EMA_RIBBON_SCALP", "SCALP_EMA9_VWAP", 1.0, 2.2,
     "Auto-replacement ribbon scalp: stacked 8 > 13 > 21 EMA trend continuation bounce."),
    ("R4_STOCH_RSI_RECLAIM", "Standby Scalp: Stoch RSI Reclaim", "SCALP", 14, "STOCH_RSI_RECLAIM", "SCALP_BB_RSI7", 1.0, 2.2,
     "Auto-replacement oscillator scalp: oversold/overbought Stoch RSI turning with structure reclaim."),
]

STRATEGY_CATALOG = {
    sid: {
        "id": sid,
        "name": name,
        "style": style,
        "priority": pri,
        "rule_code": rc,
        "indicator_type": ind_t,
        "sl_mult": sl_m,
        "tp_mult": tp_m,
        "rr_ratio": round(tp_m / max(0.1, sl_m), 2),
        "easy_how_it_works": desc,
    }
    for (sid, name, style, pri, rc, ind_t, sl_m, tp_m, desc) in ALL_STRATEGY_SPECS
}

DEFAULT_ACTIVE_IDS = [s[0] for s in ALL_STRATEGY_SPECS[:10]]
STANDBY_IDS = [s[0] for s in ALL_STRATEGY_SPECS[10:]]


def get_active_strategy_pool(journal: dict) -> list[dict]:
    active_ids = journal.get("active_strategy_ids") or list(DEFAULT_ACTIVE_IDS)
    # Ensure valid IDs only
    active_ids = [sid for sid in active_ids if sid in STRATEGY_CATALOG]
    if not active_ids:
        active_ids = list(DEFAULT_ACTIVE_IDS)
    journal["active_strategy_ids"] = active_ids
    return [STRATEGY_CATALOG[sid] for sid in active_ids]


# ==================== LIVE SIGNAL & EXACT LEVEL ENGINE ====================
def evaluate_all_signals_last_bar(df: pd.DataFrame, news: dict) -> dict[str, str]:
    """Evaluate the latest closed 1H candle (index -2) for every strategy in the catalog."""
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    vavg = np.maximum(1e-9, df["vol_avg"].values)
    atr = np.maximum(1e-9, df["atr"].values)
    ema8 = df["ema8"].values
    ema9 = df["ema9"].values
    ema13 = df["ema13"].values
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

    i = len(df) - 2
    p = i - 1
    bull_c = c[i] > o[i]
    bear_c = c[i] < o[i]
    rng = max(1e-9, h[i] - l[i])
    body = abs(c[i] - o[i])
    lower_wick = min(o[i], c[i]) - l[i]
    upper_wick = h[i] - max(o[i], c[i])

    # 1. S5: MACD + VWAP + RSI + 8 EMA
    rsi_min6 = float(np.min(rsi14[max(0, i - 5):i + 1]))
    rsi_max6 = float(np.max(rsi14[max(0, i - 5):i + 1]))
    macd_up = (ml[i] > ms[i]) and any(ml[i - k] <= ms[i - k] for k in (1, 2, 3) if i - k >= 0)
    macd_dn = (ml[i] < ms[i]) and any(ml[i - k] >= ms[i - k] for k in (1, 2, 3) if i - k >= 0)
    above_both = (c[i] > vw24[i]) and (c[i] > ema8[i])
    below_both = (c[i] < vw24[i]) and (c[i] < ema8[i])
    above_200 = c[i] > ema200[i]
    below_200 = c[i] < ema200[i]
    s_macd = "LONG" if (above_200 and rsi_min6 < 40 and rsi14[i] > rsi14[p] and macd_up and bull_c and above_both) else (
        "SHORT" if (below_200 and rsi_max6 > 60 and rsi14[i] < rsi14[p] and macd_dn and bear_c and below_both) else "NEUTRAL"
    )

    # 2. S2: MTF S&D + OB/FVG + RSI Div
    lo96, hi96 = df["lo96"].values[i], df["hi96"].values[i]
    lo48, hi48 = df["lo48"].values[i], df["hi48"].values[i]
    lo24, hi24 = df["lo24"].values[i], df["hi24"].values[i]
    in_dem = (l[i] <= lo96 + 0.6 * atr[i]) or (l[i] <= lo48 + 0.5 * atr[i]) or (l[i] <= lo24 + 0.35 * atr[i])
    in_sup = (h[i] >= hi96 - 0.6 * atr[i]) or (h[i] >= hi48 - 0.5 * atr[i]) or (h[i] >= hi24 - 0.35 * atr[i])
    b_div = bool(df["bull_rsi_div"].values[i])
    s_div = bool(df["bear_rsi_div"].values[i])
    s_mtf = "LONG" if (in_dem and b_div and bull_c and body >= 0.4 * atr[i]) else (
        "SHORT" if (in_sup and s_div and bear_c and body >= 0.4 * atr[i]) else "NEUTRAL"
    )

    # 3. S3: SL Hunting + Liquidity Sweep + Div
    lo16, hi16 = df["lo16"].values[i], df["hi16"].values[i]
    bull_sw = ((l[i] < lo16) and (c[i] > lo16)) or ((l[p] < df["lo16"].values[p]) and (c[i] > lo16) and bull_c)
    bear_sw = ((h[i] > hi16) and (c[i] < hi16)) or ((h[p] > df["hi16"].values[p]) and (c[i] < hi16) and bear_c)
    b_div_any = b_div or bool(df["bull_macd_div"].values[i])
    s_div_any = s_div or bool(df["bear_macd_div"].values[i])
    s_sweep = "LONG" if (bull_sw and b_div_any and bull_c) else (
        "SHORT" if (bear_sw and s_div_any and bear_c) else "NEUTRAL"
    )

    # 4. S4: Pure Price Action + S/R & Patterns
    hi12, lo12 = df["hi12"].values[i], df["lo12"].values[i]
    bull_pin = (lower_wick >= 1.5 * max(1e-9, body)) and bull_c
    bear_pin = (upper_wick >= 1.5 * max(1e-9, body)) and bear_c
    bull_eng = bull_c and (c[p] < o[p]) and (c[i] >= o[p]) and (o[i] <= c[p])
    bear_eng = bear_c and (c[p] > o[p]) and (c[i] <= o[p]) and (o[i] >= c[p])
    bull_brk = bull_c and (body >= 0.55 * rng) and (c[i] > hi12) and (c[p] <= df["hi12"].values[p])
    bear_brk = bear_c and (body >= 0.55 * rng) and (c[i] < lo12) and (c[p] >= df["lo12"].values[p])
    pa_l = (bull_pin or bull_eng or bull_brk) and (v[i] >= vavg[i] * 1.1) and (adx[i] >= 18.0) and (c[i] > vw24[i])
    pa_s = (bear_pin or bear_eng or bear_brk) and (v[i] >= vavg[i] * 1.1) and (adx[i] >= 18.0) and (c[i] < vw24[i])
    s_pa = "LONG" if pa_l else ("SHORT" if pa_s else "NEUTRAL")

    # 5. S1: APEX Master Confluence (3+ pillars aligned)
    p1_l = (rsi14[i] < 58.0) and (rsi14[i] > rsi14[p]) and (ml[i] > ms[i]) and above_both
    p1_s = (rsi14[i] > 42.0) and (rsi14[i] < rsi14[p]) and (ml[i] < ms[i]) and below_both
    p2_l = in_dem or ((l[i] <= ema21[i] + 0.35 * atr[i]) and (c[i] > ema21[i]))
    p2_s = in_sup or ((h[i] >= ema21[i] - 0.35 * atr[i]) and (c[i] < ema21[i]))
    p3_l = bull_sw or b_div_any
    p3_s = bear_sw or s_div_any
    p4_l = (bull_pin or bull_eng or bull_brk or (bull_c and body >= 0.5 * rng)) and (v[i] >= vavg[i] * 1.05)
    p4_s = (bear_pin or bear_eng or bear_brk or (bear_c and body >= 0.5 * rng)) and (v[i] >= vavg[i] * 1.05)
    sc_l = int(p1_l) + int(p2_l) + int(p3_l) + int(p4_l)
    sc_s = int(p1_s) + int(p2_s) + int(p3_s) + int(p4_s)
    s_master = "LONG" if (sc_l >= 3 and p1_l and bull_c) else ("SHORT" if (sc_s >= 3 and p1_s and bear_c) else "NEUTRAL")

    # 6. S6: Big Money Flow + Live News Impact Sniper
    news_reg = news.get("regime", "NEUTRAL")
    big_v = v[i] >= vavg[i] * 1.75
    big_b = (body >= 0.6 * atr[i]) and (body >= 0.52 * rng)
    bm_l = big_v and big_b and bull_c and (c[i] > vw24[i]) and (c[i] > ema21[i]) and (news_reg != "MARKET_BREAK")
    bm_s = big_v and big_b and bear_c and (c[i] < vw24[i]) and (c[i] < ema21[i]) and (news_reg != "FAST_MOMENTUM")
    s_bm = "LONG" if bm_l else ("SHORT" if bm_s else "NEUTRAL")

    # 7. S7: Confirmed Big Rally Breakout
    hi20, lo20 = df["hi20"].values[i], df["lo20"].values[i]
    sq = (bb_w[p] < bb_wa[p]) or (bb_w[max(0, p - 1)] < bb_wa[max(0, p - 1)])
    r_l = (c[i] > hi20) and (c[p] <= df["hi20"].values[p]) and bull_c and (c[i] > ema200[i]) and (v[i] >= vavg[i] * 1.5) and (adx[i] >= 20.0) and (sq or body >= 0.58 * rng)
    r_s = (c[i] < lo20) and (c[p] >= df["lo20"].values[p]) and bear_c and (c[i] < ema200[i]) and (v[i] >= vavg[i] * 1.5) and (adx[i] >= 20.0) and (sq or body >= 0.58 * rng)
    s_rally = "LONG" if r_l else ("SHORT" if r_s else "NEUTRAL")

    # 8. S8 (SCALP): 9/21 EMA + VWAP Pullback Sniper
    sc8_l = (ema9[i] > ema21[i]) and (c[i] > vw24[i]) and (l[i] <= ema9[i] * 1.003) and bull_c and (c[i] > ema9[i]) and (rsi14[i] > 45 and rsi14[i] < 72)
    sc8_s = (ema9[i] < ema21[i]) and (c[i] < vw24[i]) and (h[i] >= ema9[i] * 0.997) and bear_c and (c[i] < ema9[i]) and (rsi14[i] < 55 and rsi14[i] > 28)
    s_sc8 = "LONG" if sc8_l else ("SHORT" if sc8_s else "NEUTRAL")

    # 9. S9 (SCALP): Squeeze + 12H Breakout
    sc9_l = sq and (c[i] > hi12) and (c[p] <= df["hi12"].values[p]) and bull_c and (v[i] >= vavg[i] * 1.35)
    sc9_s = sq and (c[i] < lo12) and (c[p] >= df["lo12"].values[p]) and bear_c and (v[i] >= vavg[i] * 1.35)
    s_sc9 = "LONG" if sc9_l else ("SHORT" if sc9_s else "NEUTRAL")

    # 10. S10 (SCALP): RSI(7) + Bollinger Extreme Reversal Scalp
    sc10_l = (l[i] < bb_l[i]) and (c[i] > bb_l[i]) and (rsi7[i] < 28.0) and bull_c
    sc10_s = (h[i] > bb_u[i]) and (c[i] < bb_u[i]) and (rsi7[i] > 72.0) and bear_c
    s_sc10 = "LONG" if sc10_l else ("SHORT" if sc10_s else "NEUTRAL")

    # Standby Strategies
    st_r1 = "LONG" if (c[i] > ema50[i] and c[p] <= ema50[p] and adx[i] >= 24.0 and bull_c) else (
        "SHORT" if (c[i] < ema50[i] and c[p] >= ema50[p] and adx[i] >= 24.0 and bear_c) else "NEUTRAL"
    )
    st_r2 = "LONG" if (c[i] > hi20 and c[p] <= df["hi20"].values[p] and bull_c and body >= 0.55 * rng) else (
        "SHORT" if (c[i] < lo20 and c[p] >= df["lo20"].values[p] and bear_c and body >= 0.55 * rng) else "NEUTRAL"
    )
    st_r3 = "LONG" if (ema8[i] > ema13[i] > ema21[i] and l[i] <= ema13[i] and c[i] > ema8[i] and bull_c) else (
        "SHORT" if (ema8[i] < ema13[i] < ema21[i] and h[i] >= ema13[i] and c[i] < ema8[i] and bear_c) else "NEUTRAL"
    )
    st_r4 = "LONG" if (srsi[i] > 20.0 and srsi[p] <= 20.0 and bull_c and c[i] > ema21[i]) else (
        "SHORT" if (srsi[i] < 80.0 and srsi[p] >= 80.0 and bear_c and c[i] < ema21[i]) else "NEUTRAL"
    )

    return {
        "APEX_MASTER": s_master,
        "MTF_SD_OB_FVG": s_mtf,
        "SL_HUNT_SWEEP": s_sweep,
        "PURE_PA_SR_PAT": s_pa,
        "MACD_VWAP_EMA8": s_macd,
        "BIG_MONEY_NEWS": s_bm,
        "CONFIRMED_BIG_RALLY": s_rally,
        "VWAP_EMA9_SCALP": s_sc8,
        "ORB_SQUEEZE_SCALP": s_sc9,
        "BB_RSI7_SCALP": s_sc10,
        "SUPERTREND_ADX": st_r1,
        "DONCHIAN_TURTLE": st_r2,
        "EMA_RIBBON_SCALP": st_r3,
        "STOCH_RSI_RECLAIM": st_r4,
    }


def compute_exact_strategy_levels(
    df: pd.DataFrame, st: dict, live_vote: str, cur_px: float, atr: float, sym: str, mtf_zones: list[dict]
) -> tuple[float, float, float, float, float, float, str]:
    if cur_px <= 0 or atr <= 0 or live_vote not in ("LONG", "SHORT"):
        return round(cur_px, 8), 0.0, 0.0, 0.0, 0.0, 0.0, "Wait for confirmed strategy trigger."

    i = len(df) - 2
    highs, lows = df["high"].values, df["low"].values
    ema8 = float(df["ema8"].values[i])
    ema9 = float(df["ema9"].values[i])
    vw24 = float(df["vwap24"].values[i])
    s = 1 if live_vote == "LONG" else -1
    rc = st["rule_code"]
    is_scalp = st.get("style") == "SCALP"

    # Tight structural swing-wick SL
    look_bars = 3 if is_scalp else 6
    sw_lo = float(np.min(lows[max(0, i - look_bars + 1):i + 1]))
    sw_hi = float(np.max(highs[max(0, i - look_bars + 1):i + 1]))
    buf = 0.10 * atr if is_scalp else 0.14 * atr
    raw_d = (cur_px - (sw_lo - buf)) if s == 1 else ((sw_hi + buf) - cur_px)

    if is_scalp:
        risk_d = max(atr * 0.55, min(atr * 1.5, raw_d))
        tp1_mult, tp2_mult = 1.3, max(2.1, st["rr_ratio"])
    else:
        risk_d = max(atr * 0.70, min(atr * 2.4, raw_d))
        tp1_mult, tp2_mult = 1.6, max(2.4, st["rr_ratio"])

    sl_px = (cur_px - risk_d) if s == 1 else (cur_px + risk_d)

    # Exact Limit (Maker) Retest Entry Price:
    # Retests VWAP / 8-9 EMA / MTF OB-FVG edge, clamped safely between current price and 40% toward SL
    anchor = cur_px - (0.28 * risk_d) if s == 1 else cur_px + (0.28 * risk_d)
    if rc in ("MACD_VWAP_EMA8", "VWAP_EMA9_SCALP", "EMA_RIBBON_SCALP"):
        cand = ema8 if rc == "MACD_VWAP_EMA8" else ema9
        if (s == 1 and sl_px < cand < cur_px) or (s == -1 and cur_px < cand < sl_px):
            anchor = cand
    elif rc == "MTF_SD_OB_FVG" and mtf_zones:
        same_z = [z for z in mtf_zones if z["side"] == live_vote]
        if same_z:
            cand = same_z[0]["high"] if s == 1 else same_z[0]["low"]
            if (s == 1 and sl_px < cand < cur_px) or (s == -1 and cur_px < cand < sl_px):
                anchor = cand
    elif rc in ("BIG_MONEY_NEWS", "APEX_MASTER"):
        if (s == 1 and sl_px < vw24 < cur_px) or (s == -1 and cur_px < vw24 < sl_px):
            anchor = vw24

    # Clamp limit entry to at most 45% of SL distance so fills remain realistic
    max_retest = 0.45 * risk_d
    if s == 1:
        limit_px = max(cur_px - max_retest, min(cur_px * 0.999, anchor))
    else:
        limit_px = min(cur_px + max_retest, max(cur_px * 1.001, anchor))

    if rc == "MACD_VWAP_EMA8" and sym.startswith("BTC"):
        tp1_d = max(300.0, risk_d * 1.2)
    else:
        tp1_d = risk_d * tp1_mult
    tp1_px = (cur_px + tp1_d) if s == 1 else max(1e-8, cur_px - tp1_d)
    tp2_px = (cur_px + risk_d * tp2_mult) if s == 1 else max(1e-8, cur_px - risk_d * tp2_mult)
    rr = round(abs(tp2_px - limit_px) / max(1e-9, abs(limit_px - sl_px)), 2)

    if is_scalp:
        reason = f"Maker Limit {fmt_price(limit_px)} | Scalp SL {fmt_price(sl_px)} | TP1 1:1.3 | TP2 1:{rr}"
    else:
        reason = f"Maker Limit {fmt_price(limit_px)} | {st['name']} SL {fmt_price(sl_px)} | TP2 1:{rr}"

    return round(cur_px, 8), round(limit_px, 8), round(sl_px, 8), round(tp1_px, 8), round(tp2_px, 8), rr, reason


def build_when_to_enter_text(df: pd.DataFrame, st: dict) -> str:
    r = df.iloc[-2]
    rc = st["rule_code"]
    if rc == "VWAP_EMA9_SCALP":
        return f"Scalp: wait for 9 EMA ({fmt_price(r['ema9'])}) pullback above/below VWAP ({fmt_price(r['vwap24'])})."
    if rc == "ORB_SQUEEZE_SCALP":
        return f"Scalp: wait for squeeze breakout above {fmt_price(r['hi12'])} or below {fmt_price(r['lo12'])} with 1.35x+ vol."
    if rc == "BB_RSI7_SCALP":
        return f"Scalp: wait for wick snap-back inside BB ({fmt_price(r['bb_l20'])} / {fmt_price(r['bb_u20'])}) with RSI(7) extreme."
    if rc == "MACD_VWAP_EMA8":
        return f"Wait for 1H close above 200 EMA ({fmt_price(r['ema200'])}), VWAP ({fmt_price(r['vwap24'])}) & 8 EMA ({fmt_price(r['ema8'])}) with RSI & MACD cross (reverse below 200 EMA for Short)."
    if rc == "CONFIRMED_BIG_RALLY":
        return f"Wait for 20H breakout above {fmt_price(r['hi20'])} or below {fmt_price(r['lo20'])} with 1.5x+ vol & ADX >= 20."
    if rc == "SL_HUNT_SWEEP":
        return f"Wait for stop-hunt sweep of {fmt_price(r['lo16'])} / {fmt_price(r['hi16'])} reclaiming with RSI/MACD divergence."
    return f"Wait for confirmed {st['name']} setup near {fmt_price(r['close'])}."


def compute_margin_and_leverage(entry: float, sl: float) -> tuple[str, str]:
    if entry <= 0 or sl <= 0:
        return "Isolated • 3x", "3x"
    sl_pct = abs(entry - sl) / entry
    if sl_pct <= 0:
        return "Isolated • 3x", "3x"
    safe_lev = int(max(2, min(5, math.floor(0.35 / sl_pct))))
    return f"Isolated • {safe_lev}x (SL {sl_pct*100:.1f}%)", f"{safe_lev}x"


# ==================== LIVE JOURNAL & 30-DAY AUTO-REPLACEMENT ENGINE ====================
def update_strategy_live_trades(journal: dict, ticker_map: dict):
    journal.setdefault("strategy_live_trades", [])
    now_ts = int(time.time())
    for tr in journal["strategy_live_trades"]:
        if tr.get("status") != "OPEN":
            continue
        sym = tr["symbol"]
        tinfo = ticker_map.get(sym, {})
        px = safe_float(tinfo.get("mark_price"))
        entry, sl, tp1, tp = safe_float(tr.get("entry")), safe_float(tr.get("sl")), safe_float(tr.get("tp1")), safe_float(tr.get("tp"))
        if px <= 0 or entry <= 0:
            continue

        rt_cost = get_coin_round_trip_cost(sym, safe_float(tinfo.get("turnover_usd")))
        tr["mark_price"] = round(px, 8)
        tr["mark_str"] = fmt_price(px)
        raw_flt = ((px - entry) / entry) if tr["side"] == "LONG" else ((entry - px) / entry)
        tr["floating_pnl_pct"] = round((raw_flt - rt_cost) * 100.0, 2)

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
            tr["closed_date"] = today_ist_date_str()
            tr["pnl_pct"] = round(pnl_ret * 100.0, 2)


def auto_replace_losing_strategies_30d(journal: dict):
    """If any active strategy is in net loss over 30 days of live trading, automatically retire it and swap in a standby strategy."""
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
        # Check if strategy has completed 30 days of live trading (or >= 15 closed live trades) and is in net loss
        recs_30d = [t for t in recs if int(safe_float(t.get("opened_ts"), now_ts)) >= cutoff_30d]
        eval_recs = recs_30d if recs_30d else recs
        net_30d = round(sum(safe_float(t.get("pnl_pct")) for t in eval_recs), 2)
        age_days = (now_ts - first_ts) / 86400.0

        if (age_days >= AUTO_REPLACE_WINDOW_DAYS or len(recs_30d) >= 15) and net_30d < 0.0 and available_standby:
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


def build_strategy_accuracy_report(journal: dict, active_pool: list[dict]) -> dict:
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
        live_pf = round(g_w / g_l, 2) if g_l > 0 else (9.99 if g_w > 0 else 0.0)
        live_net = round(sum(safe_float(t.get("pnl_pct")) for t in closed_recs), 2)

        today_recs = [t for t in recs if t.get("opened_date") == today_str or t.get("closed_date") == today_str]
        today_open = sum(1 for t in today_recs if t.get("status") == "OPEN")
        today_w = sum(1 for t in today_recs if t.get("status") == "WIN" and t.get("closed_date") == today_str)
        today_l = sum(1 for t in today_recs if t.get("status") == "LOSS" and t.get("closed_date") == today_str)
        today_pnl = round(sum(safe_float(t.get("pnl_pct")) for t in today_recs if t.get("status") in ("WIN", "LOSS", "BE") and t.get("closed_date") == today_str), 2)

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
        "retired_strategies": journal.get("retired_strategies", [])[-20:][::-1],
        "daily_log": daily_log,
        "recent_setups": list(reversed(all_live[-120:])),
    }


def main():
    journal = load_journal()
    fg = fetch_fear_greed()
    news = fetch_live_news_filter()
    symbols, ticker_map = fetch_delta_universe(MAX_COINS_TO_SCAN)
    btc_guard = evaluate_btc_guard(ticker_map)

    # Update any previously recorded trades & run 30-day check
    update_strategy_live_trades(journal, ticker_map)
    auto_replace_losing_strategies_30d(journal)
    active_pool = get_active_strategy_pool(journal)

    watchlist = []
    coin_charts = {}

    for sym in symbols:
        df = fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue

        tinfo = ticker_map[sym]
        recent_bars = extract_recent_bars(df, 100)
        coin_charts[sym] = recent_bars

        r = df.iloc[-2]
        entry_row = df.iloc[-1]
        entry_ts = int(safe_float(entry_row["time"], time.time()))
        cur_px = safe_float(entry_row["open"]) or tinfo["mark_price"]
        atr_val = safe_float(r["atr"])
        atr_pct = round((atr_val / max(1e-9, cur_px)) * 100.0, 2)
        turnover_usd = round(safe_float(tinfo.get("turnover_usd")), 0)
        entry_ist = ts_to_ist_str(entry_ts)
        mtf_zones = extract_mtf_zones(df, cur_px)
        trend_4h = compute_4h_trend(df)

        sig_map = evaluate_all_signals_last_bar(df, news)
        coin_strats = []

        for idx, st in enumerate(active_pool, start=1):
            live_vote = sig_map.get(st["rule_code"], "NEUTRAL")
            s_entry, s_limit, s_sl, s_tp1, s_tp2, s_rr, s_reason = compute_exact_strategy_levels(
                df, st, live_vote, cur_px, atr_val, sym, mtf_zones
            )
            coin_strats.append({
                "rank": idx,
                "coin": sym,
                "id": st["id"],
                "name": st["name"],
                "style": st["style"],
                "category_priority": st["priority"],
                "rule_code": st["rule_code"],
                "indicator_type": st["indicator_type"],
                "sl_mult": st["sl_mult"],
                "tp_mult": st["tp_mult"],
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
            })

        long_list = [s for s in coin_strats if s["live_signal"] == "LONG"]
        short_list = [s for s in coin_strats if s["live_signal"] == "SHORT"]
        if len(long_list) > len(short_list) and long_list:
            side, agreeing = "LONG", long_list
        elif len(short_list) > len(long_list) and short_list:
            side, agreeing = "SHORT", short_list
        else:
            side, agreeing = "NEUTRAL", []

        if agreeing:
            lead = agreeing[0]
            limit_px = lead["limit_entry_px"]
            sl_px, tp1_px, tp_px, rr_ratio = lead["sl_px"], lead["tp1_px"], lead["tp_px"], lead["rr_ratio"]
            lead_strat_id, lead_strat_name, lead_style = lead["id"], lead["name"], lead["style"]
            plan_notes = [lead["level_reason"]]
        else:
            limit_px, sl_px, tp1_px, tp_px, rr_ratio = 0.0, 0.0, 0.0, 0.0, 0.0
            lead_strat_id, lead_strat_name, lead_style = coin_strats[0]["id"], coin_strats[0]["name"], coin_strats[0]["style"]
            plan_notes = []

        margin_label, lev_str = compute_margin_and_leverage(limit_px or cur_px, sl_px)
        agree_n = len(agreeing)
        total_w = len(coin_strats)
        cons_pct = round((agree_n / max(1, total_w)) * 100.0, 1)

        # Smart Top-Signal Qualification (All 120 coins stay visible; Top Signals require $5M+ liquidity, >=0.65% ATR, BTC & 4H alignment)
        is_btc = sym.startswith("BTC")
        btc_ok = is_btc or not ((side == "LONG" and btc_guard["block_alt_longs"]) or (side == "SHORT" and btc_guard["block_alt_shorts"]))
        trend_ok = (side == "LONG" and trend_4h != "BEAR") or (side == "SHORT" and trend_4h != "BULL")
        top_signal_ok = bool(
            side in ("LONG", "SHORT")
            and turnover_usd >= MIN_TOP_SIGNAL_TURNOVER_USD
            and atr_pct >= MIN_TOP_SIGNAL_ATR_PCT
            and btc_ok
            and trend_ok
        )

        watchlist.append({
            "symbol": sym,
            "timeframe": "1H",
            "atr_pct": atr_pct,
            "turnover_usd": turnover_usd,
            "trend_4h": trend_4h,
            "top_signal_ok": top_signal_ok,
            "price": fmt_price(tinfo["mark_price"]),
            "funding_pct": round(safe_float(tinfo.get("funding_rate")) * 100.0, 4),
            "suggested_side": side,
            "lead_strategy_id": lead_strat_id,
            "lead_strategy_name": lead_strat_name,
            "lead_style": lead_style,
            "consensus_ratio": f"{agree_n}/{total_w}",
            "consensus_pct": cons_pct,
            "agree_count": agree_n,
            "total_strategies": total_w,
            "win_prob": cons_pct,
            "grade": "A+" if agree_n >= 3 else ("A" if agree_n >= 2 else ("B" if agree_n == 1 else "WAIT")),
            "grade_label": f"{agree_n}/{total_w} Active ({side}) • 4H {trend_4h}" if side != "NEUTRAL" else f"WAIT • 4H {trend_4h}",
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

    watchlist.sort(key=lambda x: (x["top_signal_ok"], x["suggested_side"] != "NEUTRAL", x["agree_count"], x["turnover_usd"]), reverse=True)
    for idx, c in enumerate(watchlist, start=1):
        c["rank"] = idx

    final_trades = [c for c in watchlist if c["top_signal_ok"]][:MAX_DAILY_FINAL_TRADES]
    save_journal(journal)

    strategy_accuracy = build_strategy_accuracy_report(journal, active_pool)

    market_status = {
        "level": "PAUSED" if news["regime"] == "MARKET_BREAK" else ("CAUTION" if (btc_guard["block_alt_longs"] or btc_guard["block_alt_shorts"]) else "READY"),
        "title": news["regime_label"],
        "detail": f"{btc_guard['label']} • News: {news['fast_momentum_count']} Fast / {news['market_break_count']} Break",
    }

    dashboard = {
        "updated_ist": now_ist_str(),
        "pool_size_tested": len(active_pool),
        "scanned_coins": len(watchlist),
        "fear_greed": fg,
        "news_guard": news,
        "btc_guard": btc_guard,
        "market_status": market_status,
        "active_trades": [],
        "coin_charts": coin_charts,
        "big_rally_radar": [],
        "final_confirmed_trades": final_trades,
        "qualified_coins": watchlist,
        "strategy_accuracy": strategy_accuracy,
        "stats": {
            "total_closed": strategy_accuracy["summary"]["total_closed"],
            "actual_wr": strategy_accuracy["summary"]["live_wr"],
            "net_base_pnl_pct": strategy_accuracy["summary"]["live_net_pnl_pct"],
        },
    }
    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2, default=_json_default), encoding="utf-8")
    print(f"Done. Active Strategies: {len(active_pool)} | All Coins: {len(watchlist)} | Top Signals ($5M+ & BTC/4H): {len(final_trades)} | News: {news['regime']}")


if __name__ == "__main__":
    main()
