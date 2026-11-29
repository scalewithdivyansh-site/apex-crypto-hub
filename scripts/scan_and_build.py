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

TOP_N_COINS = 25
LOOKBACK_HOURS = 4320              # 180 days (6 months) of 1H candles
FEE_PER_SIDE = 0.00059             # 0.05% taker + 18% GST
SLIPPAGE = 0.0003                  # Conservative slippage
ROUND_TRIP_COST = 2 * (FEE_PER_SIDE + SLIPPAGE)

# Consensus, Ranking & Risk-Reward Gates
TOTAL_STRATEGIES = 20
CONSENSUS_MIN_PCT = 70.0           # >= 70% strategy agreement (>= 14/20)
CONSENSUS_MIN_COUNT = 14           # 14 out of 20 strategies
MIN_WIN_PROB = 70.0                # >= 70% estimated win probability
MIN_RR_RATIO = 2.0                 # At least 1:2 risk-to-reward
MAX_RR_RATIO = 10.0                # At most 1:10 risk-to-reward
MAX_TOP_SIGNALS = 10               # Rank #1-#10 in Final Confirmed Trade section
MAX_TRADE_HOLD_HOURS = 48          # Max hold window for exit time tracking
MAX_FUNDING_ABS = 0.0006           # Skip overcrowded 8h funding (>0.06%)

# Pure Crypto Filter (excludes tokenized stocks/ETFs, gold/metals, and index pairs)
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
    upper_sym = sym.upper()
    if upper_sym.startswith(EXCLUDE_PREFIXES):
        return True
    return any(k in upper_sym for k in EXCLUDE_KEYWORDS)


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


def load_journal() -> dict:
    if JOURNAL_FILE.exists():
        try:
            return json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"trades": [], "bans": {}, "daily_log": []}


def save_journal(journal: dict):
    JOURNAL_FILE.write_text(json.dumps(journal, indent=2), encoding="utf-8")


# ==================== EXTERNAL INSTITUTIONAL DATA ====================
def fetch_fear_greed() -> dict:
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=8).json()
        item = r["data"][0]
        return {"value": int(item["value"]), "label": item["value_classification"]}
    except Exception:
        return {"value": 50, "label": "Neutral"}


def fetch_news_guard() -> dict:
    try:
        r = requests.get(
            "https://min-api.cryptocompare.com/data/v2/news/?lang=EN", timeout=10
        ).json()
        items = r.get("Data", [])[:15]
        cutoff = time.time() - (6 * 3600)
        alerts = []
        headlines = []
        for n in items:
            title = n.get("title", "")
            pub = n.get("published_on", 0)
            if pub >= cutoff:
                headlines.append({"title": title, "source": n.get("source", "")})
                low = title.lower()
                if any(k in low for k in NEWS_RISK_KEYWORDS):
                    alerts.append(title)
        return {
            "high_risk": len(alerts) > 0,
            "risk_count": len(alerts),
            "risk_headlines": alerts[:3],
            "latest": headlines[:5],
        }
    except Exception:
        return {"high_risk": False, "risk_count": 0, "risk_headlines": [], "latest": []}


def fetch_delta_universe(limit: int = TOP_N_COINS) -> tuple[list[str], dict]:
    prod_res = requests.get(
        f"{DELTA_BASE}/v2/products",
        params={"contract_types": "perpetual_futures", "states": "live"},
        timeout=15,
    ).json()
    live_syms = {
        p["symbol"]
        for p in prod_res.get("result", [])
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
                "funding_rate": safe_float(t.get("funding_rate")),
                "oi": safe_float(t.get("oi")),
                "turnover_usd": turnover,
                "change_24h": safe_float(t.get("price_change_percent_24h")),
            }
            ranked.append((sym, turnover))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in ranked[:limit]], ticker_map


def fetch_candles(symbol: str, hours: int = LOOKBACK_HOURS) -> pd.DataFrame | None:
    """Fetch up to 6 months (4,320 hours) of 1H candles in chunks."""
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

        if len(all_rows) < 250:
            return None
        df = pd.DataFrame(all_rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        return add_indicators(df)
    except Exception:
        return None


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]

    df["ema9"] = c.ewm(span=9, adjust=False).mean()
    df["ema21"] = c.ewm(span=21, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema100"] = c.ewm(span=100, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["sma20"] = c.rolling(20).mean()

    std20 = c.rolling(20).std().replace(0, 1e-9)
    df["bb_upper"] = df["sma20"] + 2.0 * std20
    df["bb_lower"] = df["sma20"] - 2.0 * std20
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["sma20"].replace(0, 1e-9)
    df["bb_width_avg"] = df["bb_width"].rolling(20).mean()

    delta = c.diff()
    gain14 = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss14 = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    df["rsi"] = 100.0 - (100.0 / (1.0 + gain14 / loss14))

    gain7 = delta.clip(lower=0).ewm(alpha=1 / 7, adjust=False).mean()
    loss7 = (-delta.clip(upper=0)).ewm(alpha=1 / 7, adjust=False).mean().replace(0, 1e-9)
    df["rsi7"] = 100.0 - (100.0 / (1.0 + gain7 / loss7))

    rsi_min = df["rsi"].rolling(14).min()
    rsi_max = df["rsi"].rolling(14).max()
    df["stoch_rsi"] = 100.0 * (df["rsi"] - rsi_min) / (rsi_max - rsi_min).replace(0, 1e-9)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sig"]

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = df["atr"].replace(0, 1e-9)
    df["di_plus"] = 100.0 * pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    df["di_minus"] = 100.0 * pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = 100.0 * (df["di_plus"] - df["di_minus"]).abs() / (df["di_plus"] + df["di_minus"]).replace(0, 1e-9)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    df["kc_upper"] = df["ema21"] + 1.5 * df["atr"]
    df["kc_lower"] = df["ema21"] - 1.5 * df["atr"]

    df["hi20"] = h.rolling(20).max().shift(1)
    df["lo20"] = l.rolling(20).min().shift(1)
    df["hi10"] = h.rolling(10).max().shift(1)
    df["lo10"] = l.rolling(10).min().shift(1)

    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(20).mean()
    mad = (tp - tp_sma).abs().rolling(20).mean().replace(0, 1e-9)
    df["cci"] = (tp - tp_sma) / (0.015 * mad)

    hh14 = h.rolling(14).max()
    ll14 = l.rolling(14).min()
    df["willr"] = -100.0 * (hh14 - c) / (hh14 - ll14).replace(0, 1e-9)

    raw_mf = tp * v
    pos_mf = np.where(tp > tp.shift(1), raw_mf, 0.0)
    neg_mf = np.where(tp < tp.shift(1), raw_mf, 0.0)
    pos_sum = pd.Series(pos_mf).rolling(14).sum()
    neg_sum = pd.Series(neg_mf).rolling(14).sum().replace(0, 1e-9)
    df["mfi"] = 100.0 - (100.0 / (1.0 + pos_sum / neg_sum))

    pv = (tp * v).rolling(24).sum()
    vv = v.rolling(24).sum().replace(0, 1e-9)
    df["vwap24"] = pv / vv
    df["vol_avg"] = v.rolling(20).mean()

    df["st_upper"] = df["ema21"] + 2.5 * df["atr"]
    df["st_lower"] = df["ema21"] - 2.5 * df["atr"]
    return df


def extract_recent_bars(df: pd.DataFrame, count: int = 120) -> list[dict]:
    return [
        {
            "t": int(safe_float(row["time"])),
            "o": round(safe_float(row["open"]), 6),
            "h": round(safe_float(row["high"]), 6),
            "l": round(safe_float(row["low"]), 6),
            "c": round(safe_float(row["close"]), 6),
            "v": round(safe_float(row["volume"]), 2),
        }
        for _, row in df.tail(count).iterrows()
    ]


# ==================== TOP 20 STRATEGIES WITH EASY EXPLANATIONS ====================
# Tuple format: (id, name, category, sl_mult, tp_mult, easy_how_it_works)
STRATEGY_CATALOG = [
    ("S01", "BB + RSI Sniper Pullback", "Mean Reversion", 1.8, 3.6,
     "Buys when price dips to the lower band and RSI is oversold inside an uptrend (or shorts at upper band in a downtrend) as a green/red candle turns back."),
    ("S02", "Triple-RSI Trend Dip", "Mean Reversion", 1.8, 3.6,
     "Waits for 3 candles in a row where RSI turns higher from a dip in an uptrend (or lower from a peak in a downtrend) so you join after momentum curls."),
    ("S03", "Bollinger Extreme Snap", "Mean Reversion", 1.7, 3.4,
     "Spots price closing outside the Bollinger band on one candle and snapping back inside on the next candle in the direction of the trend."),
    ("S04", "StochRSI Oversold/Overbought Hook", "Momentum", 1.7, 3.4,
     "Looks for fast StochRSI hooking up from below 20 in an uptrend (or hooking down from above 80 in a downtrend) on a confirming candle."),
    ("S05", "24H VWAP Reclaim Reversion", "Mean Reversion", 1.8, 3.6,
     "Enters when price reclaims the 24-hour average price (VWAP) from below in an uptrend, or drops back under VWAP in a downtrend."),
    ("S06", "Keltner Channel Mean Snap", "Volatility", 1.7, 3.4,
     "Buys when price tags or pierces the lower ATR channel in an uptrend and bounces back inside (or rejects the upper ATR channel in a downtrend)."),
    ("S07", "CCI(20) +/-130 Trend Re-Entry", "Momentum", 1.8, 3.6,
     "Catches pullbacks where CCI drops below -130 and turns back up in an uptrend, or rises above +130 and turns down in a downtrend."),
    ("S08", "Williams %R Hook + EMA200", "Momentum", 1.7, 3.4,
     "Triggers when Williams %R crosses back above -80 from oversold in an uptrend, or drops back below -20 from overbought in a downtrend."),
    ("S09", "MFI(14) Volume-Weighted Reversal", "Volume", 1.8, 3.6,
     "Uses Money Flow Index (price + volume) to spot selling exhaustion (MFI <= 28) in an uptrend or buying exhaustion (MFI >= 72) in a downtrend."),
    ("S10", "SMC Liquidity Sweep Rejection", "Price Action", 1.6, 3.6,
     "Watches price briefly dip under a 10-candle low to grab stops and close back above it in an uptrend (or sweep above a 10-candle high and close below)."),
    ("S11", "EMA 9/21 Golden/Death Pullback", "Trend", 1.8, 3.6,
     "In a trend where fast EMA 9 is above EMA 21, waits for price to pull back near EMA 21 and reclaim EMA 9 with a directional candle."),
    ("S12", "EMA 21/50 Ribbon Continuation", "Trend", 1.8, 4.0,
     "Follows clean stacked trend ribbons (EMA 21 > EMA 50 > EMA 200) when price pulls back to EMA 50 and pushes back above EMA 21."),
    ("S13", "MACD Zero-Line Histogram Flip", "Momentum", 1.8, 3.6,
     "Enters when the MACD histogram flips positive in an uptrend (showing fresh upward push) or flips negative in a downtrend."),
    ("S14", "DMI + ADX(22) Directional Surge", "Trend", 1.7, 3.8,
     "Trades only when trend strength (ADX) is at least 22 and directional buyers (+DI) lead sellers (-DI) on a confirming candle."),
    ("S15", "Donchian 20H Volume Breakout", "Breakout", 1.6, 3.6,
     "Buys when price breaks cleanly above the highest high of the last 20 hours with at least 1.25x average volume (or breaks below the 20-hour low)."),
    ("S16", "BB Squeeze Expansion Breakout", "Volatility", 1.6, 4.0,
     "Waits for Bollinger Bands to tighten into a squeeze and then enter when price breaks out with a volume spike in the main trend direction."),
    ("S17", "SuperTrend ATR Trend Rider", "Trend", 1.8, 3.8,
     "Rides established trends above the ATR trend line when price pulls back to EMA 21 and closes bullish (or bearish below the upper ATR band)."),
    ("S18", "RSI(7) Fast Snap + EMA100 Filter", "Mean Reversion", 1.6, 3.2,
     "Uses a fast 7-period RSI to catch quick short-term oversold snaps (<= 25) above EMA 100, or overbought snaps (>= 75) below EMA 100."),
    ("S19", "Inside-Bar Breakout + Volume", "Price Action", 1.5, 3.4,
     "Spots a quiet inside candle trapped inside the prior bar's high and low, then enters when the next candle breaks out with solid volume."),
    ("S20", "VWAP + EMA50 Institutional Alignment", "Trend", 1.7, 3.6,
     "Enters when price trades above both 24H VWAP and EMA 50 with EMA 50 above EMA 200 and healthy volume (mirrored for shorts)."),
]


def eval_strategy_signal(sid: str, df: pd.DataFrame, i: int) -> str | None:
    if i < 205 or i >= len(df):
        return None
    r = df.iloc[i]
    p = df.iloc[i - 1]
    p2 = df.iloc[i - 2]

    bull_trend = r["close"] > r["ema200"]
    bear_trend = r["close"] < r["ema200"]
    bull_candle = r["close"] > r["open"]
    bear_candle = r["close"] < r["open"]
    vol_ok = r["volume"] >= r["vol_avg"] * 0.9

    if sid == "S01":
        if bull_trend and (r["low"] <= r["bb_lower"] or p["low"] <= p["bb_lower"]) and (r["rsi"] <= 35 or p["rsi"] <= 35) and bull_candle:
            return "LONG"
        if bear_trend and (r["high"] >= r["bb_upper"] or p["high"] >= p["bb_upper"]) and (r["rsi"] >= 65 or p["rsi"] >= 67) and bear_candle:
            return "SHORT"
    elif sid == "S02":
        if bull_trend and r["rsi"] < 42 and p["rsi"] < r["rsi"] and p2["rsi"] < p["rsi"] and bull_candle:
            return "LONG"
        if bear_trend and r["rsi"] > 58 and p["rsi"] > r["rsi"] and p2["rsi"] > p["rsi"] and bear_candle:
            return "SHORT"
    elif sid == "S03":
        if r["ema50"] > r["ema200"] and p["close"] <= p["bb_lower"] and r["close"] > r["bb_lower"] and bull_candle:
            return "LONG"
        if r["ema50"] < r["ema200"] and p["close"] >= p["bb_upper"] and r["close"] < r["bb_upper"] and bear_candle:
            return "SHORT"
    elif sid == "S04":
        if bull_trend and p["stoch_rsi"] <= 20 and r["stoch_rsi"] > p["stoch_rsi"] and bull_candle:
            return "LONG"
        if bear_trend and p["stoch_rsi"] >= 80 and r["stoch_rsi"] < p["stoch_rsi"] and bear_candle:
            return "SHORT"
    elif sid == "S05":
        if bull_trend and p["close"] < p["vwap24"] and r["close"] > r["vwap24"] and bull_candle:
            return "LONG"
        if bear_trend and p["close"] > p["vwap24"] and r["close"] < r["vwap24"] and bear_candle:
            return "SHORT"
    elif sid == "S06":
        if bull_trend and (r["low"] <= r["kc_lower"] or p["low"] <= p["kc_lower"]) and r["close"] > r["kc_lower"] and bull_candle:
            return "LONG"
        if bear_trend and (r["high"] >= r["kc_upper"] or p["high"] >= p["kc_upper"]) and r["close"] < r["kc_upper"] and bear_candle:
            return "SHORT"
    elif sid == "S07":
        if bull_trend and p["cci"] <= -130 and r["cci"] > p["cci"] and bull_candle:
            return "LONG"
        if bear_trend and p["cci"] >= 130 and r["cci"] < p["cci"] and bear_candle:
            return "SHORT"
    elif sid == "S08":
        if bull_trend and p["willr"] <= -80 and r["willr"] > -80 and bull_candle:
            return "LONG"
        if bear_trend and p["willr"] >= -20 and r["willr"] < -20 and bear_candle:
            return "SHORT"
    elif sid == "S09":
        if bull_trend and (r["mfi"] <= 28 or p["mfi"] <= 28) and bull_candle and vol_ok:
            return "LONG"
        if bear_trend and (r["mfi"] >= 72 or p["mfi"] >= 72) and bear_candle and vol_ok:
            return "SHORT"
    elif sid == "S10":
        if bull_trend and r["low"] < r["lo10"] and r["close"] > r["lo10"] and bull_candle:
            return "LONG"
        if bear_trend and r["high"] > r["hi10"] and r["close"] < r["hi10"] and bear_candle:
            return "SHORT"
    elif sid == "S11":
        if bull_trend and r["ema9"] > r["ema21"] and r["low"] <= r["ema21"] and r["close"] > r["ema9"] and bull_candle:
            return "LONG"
        if bear_trend and r["ema9"] < r["ema21"] and r["high"] >= r["ema21"] and r["close"] < r["ema9"] and bear_candle:
            return "SHORT"
    elif sid == "S12":
        if r["ema21"] > r["ema50"] > r["ema200"] and r["low"] <= r["ema50"] and r["close"] > r["ema21"]:
            return "LONG"
        if r["ema21"] < r["ema50"] < r["ema200"] and r["high"] >= r["ema50"] and r["close"] < r["ema21"]:
            return "SHORT"
    elif sid == "S13":
        if bull_trend and p["macd_hist"] <= 0 and r["macd_hist"] > 0 and bull_candle:
            return "LONG"
        if bear_trend and p["macd_hist"] >= 0 and r["macd_hist"] < 0 and bear_candle:
            return "SHORT"
    elif sid == "S14":
        if r["adx"] >= 22 and bull_trend and r["di_plus"] > r["di_minus"] and bull_candle and vol_ok:
            return "LONG"
        if r["adx"] >= 22 and bear_trend and r["di_minus"] > r["di_plus"] and bear_candle and vol_ok:
            return "SHORT"
    elif sid == "S15":
        if bull_trend and r["close"] > r["hi20"] and r["volume"] >= r["vol_avg"] * 1.25:
            return "LONG"
        if bear_trend and r["close"] < r["lo20"] and r["volume"] >= r["vol_avg"] * 1.25:
            return "SHORT"
    elif sid == "S16":
        if p["bb_width"] < p["bb_width_avg"] and r["close"] > r["bb_upper"] and bull_trend and r["volume"] >= r["vol_avg"] * 1.2:
            return "LONG"
        if p["bb_width"] < p["bb_width_avg"] and r["close"] < r["bb_lower"] and bear_trend and r["volume"] >= r["vol_avg"] * 1.2:
            return "SHORT"
    elif sid == "S17":
        if bull_trend and r["ema21"] > r["ema50"] and r["close"] > r["st_lower"] and p["low"] <= p["ema21"] and bull_candle:
            return "LONG"
        if bear_trend and r["ema21"] < r["ema50"] and r["close"] < r["st_upper"] and p["high"] >= p["ema21"] and bear_candle:
            return "SHORT"
    elif sid == "S18":
        if r["close"] > r["ema100"] and (r["rsi7"] <= 25 or p["rsi7"] <= 25) and bull_candle:
            return "LONG"
        if r["close"] < r["ema100"] and (r["rsi7"] >= 75 or p["rsi7"] >= 75) and bear_candle:
            return "SHORT"
    elif sid == "S19":
        inside = (p["high"] < p2["high"]) and (p["low"] > p2["low"])
        if inside and bull_trend and r["close"] > p["high"] and vol_ok:
            return "LONG"
        if inside and bear_trend and r["close"] < p["low"] and vol_ok:
            return "SHORT"
    elif sid == "S20":
        if r["close"] > r["vwap24"] and r["close"] > r["ema50"] and r["ema50"] > r["ema200"] and bull_candle and vol_ok:
            return "LONG"
        if r["close"] < r["vwap24"] and r["close"] < r["ema50"] and r["ema50"] < r["ema200"] and bear_candle and vol_ok:
            return "SHORT"
    return None


def enforce_rr_bounds(entry: float, sl: float, tp: float, side: str) -> tuple[float, float, bool, float]:
    if entry <= 0:
        return sl, tp, False, 0.0
    risk_d = abs(entry - sl)
    if risk_d <= 0:
        return sl, tp, False, 0.0
    reward_d = abs(tp - entry)
    rr = reward_d / risk_d
    if rr < MIN_RR_RATIO:
        reward_d = risk_d * MIN_RR_RATIO
        rr = MIN_RR_RATIO
    elif rr > MAX_RR_RATIO:
        reward_d = risk_d * MAX_RR_RATIO
        rr = MAX_RR_RATIO
    adj_tp = (entry + reward_d) if side == "LONG" else max(1e-8, entry - reward_d)
    final_rr = abs(adj_tp - entry) / risk_d
    valid = (MIN_RR_RATIO - 1e-6) <= final_rr <= (MAX_RR_RATIO + 1e-6)
    return sl, adj_tp, valid, round(final_rr, 2)


def backtest_single_strategy(df: pd.DataFrame, sym: str, sid: str, name: str, category: str, sl_m: float, tp_m: float, easy_explain: str) -> dict:
    wins = losses = 0
    g_win = g_loss = 0.0
    i, n = 205, len(df) - 2
    while i < n:
        side = eval_strategy_signal(sid, df, i)
        atr = safe_float(df.iloc[i]["atr"])
        if side and atr > 0:
            entry = float(df.iloc[i + 1]["open"])
            raw_sl = entry - atr * sl_m if side == "LONG" else entry + atr * sl_m
            raw_tp = entry + atr * max(tp_m, sl_m * MIN_RR_RATIO) if side == "LONG" else entry - atr * max(tp_m, sl_m * MIN_RR_RATIO)
            sl, tp, ok, _ = enforce_rr_bounds(entry, raw_sl, raw_tp, side)
            if ok:
                for j in range(i + 1, min(i + MAX_TRADE_HOLD_HOURS, len(df))):
                    c = df.iloc[j]
                    if side == "LONG":
                        if c["low"] <= sl:
                            losses += 1
                            g_loss += ((entry - sl) / entry) + ROUND_TRIP_COST
                            i = j
                            break
                        if c["high"] >= tp:
                            wins += 1
                            g_win += max(0.0, ((tp - entry) / entry) - ROUND_TRIP_COST)
                            i = j
                            break
                    else:
                        if c["high"] >= sl:
                            losses += 1
                            g_loss += ((sl - entry) / entry) + ROUND_TRIP_COST
                            i = j
                            break
                        if c["low"] <= tp:
                            wins += 1
                            g_win += max(0.0, ((entry - tp) / entry) - ROUND_TRIP_COST)
                            i = j
                            break
        i += 1

    total = wins + losses
    wr = round((wins / total) * 100.0, 1) if total else 0.0
    pf = round((g_win / g_loss), 2) if g_loss > 0 else (2.0 if g_win > 0 else 0.0)
    net_pct = round((g_win - g_loss) * 100.0, 2)
    live_vote = eval_strategy_signal(sid, df, len(df) - 2) or "NEUTRAL"

    # Combined quality score weighing winning ratio (win_rate_6m) and profitability (pf_6m & net_pct_6m)
    quality_score = round(wr * 0.55 + min(30.0, pf * 10.0) + max(-10.0, min(15.0, net_pct * 0.25)), 2)

    return {
        "coin": sym,
        "id": sid,
        "name": name,
        "category": category,
        "sl_mult": sl_m,
        "tp_mult": tp_m,
        "easy_how_it_works": easy_explain,
        "trades_6m": total,
        "wins_6m": wins,
        "losses_6m": losses,
        "win_rate_6m": wr,
        "pf_6m": pf,
        "net_pct_6m": net_pct,
        "quality_score": quality_score,
        "live_signal": live_vote,
        "live_opinion": f"{sym}: {live_vote}",
    }


def evaluate_20_strategies(df: pd.DataFrame, sym: str) -> dict:
    results = []
    long_votes = 0
    short_votes = 0

    for sid, name, cat, sl_m, tp_m, easy_explain in STRATEGY_CATALOG:
        res = backtest_single_strategy(df, sym, sid, name, cat, sl_m, tp_m, easy_explain)
        results.append(res)
        if res["live_signal"] == "LONG":
            long_votes += 1
        elif res["live_signal"] == "SHORT":
            short_votes += 1

    # Rank all 20 strategies by winning ratio and profitability
    results.sort(key=lambda x: (x["win_rate_6m"], x["pf_6m"], x["net_pct_6m"]), reverse=True)
    for idx, s in enumerate(results, start=1):
        s["rank"] = idx
        s["is_winner"] = (s["pf_6m"] >= 1.15 and s["net_pct_6m"] > 0)

    if long_votes >= short_votes and long_votes > 0:
        consensus_side = "LONG"
        agree_count = long_votes
    elif short_votes > long_votes:
        consensus_side = "SHORT"
        agree_count = short_votes
    else:
        consensus_side = "NEUTRAL"
        agree_count = 0

    consensus_pct = round((agree_count / TOTAL_STRATEGIES) * 100.0, 1)
    agreeing = [r for r in results if r["live_signal"] == consensus_side] if consensus_side != "NEUTRAL" else results
    avg_wr_6m = round(sum(r["win_rate_6m"] for r in agreeing) / max(1, len(agreeing)), 1)
    avg_pf_6m = round(sum(r["pf_6m"] for r in agreeing) / max(1, len(agreeing)), 2)
    avg_quality_6m = round(sum(r["quality_score"] for r in agreeing) / max(1, len(agreeing)), 2)

    return {
        "consensus_side": consensus_side,
        "agree_count": agree_count,
        "total_strategies": TOTAL_STRATEGIES,
        "consensus_ratio": f"{agree_count}/{TOTAL_STRATEGIES}",
        "consensus_pct": consensus_pct,
        "long_votes": long_votes,
        "short_votes": short_votes,
        "avg_wr_6m": avg_wr_6m,
        "avg_pf_6m": avg_pf_6m,
        "avg_quality_6m": avg_quality_6m,
        "strategies_6m": results,
    }


def compute_exact_target_stop_times(df: pd.DataFrame, entry_ts: int, side: str, sl: float, tp: float) -> tuple[str, str]:
    """Compute exact IST times for Stop-Loss and Target (actual candle hit time if already reached, or projected 1H candle time)."""
    entry_dt = ts_to_ist_dt(entry_ts)
    last_bar = df.iloc[-1]
    last_ts = int(safe_float(last_bar["time"], entry_ts))

    # Check if any candle since entry already hit SL or TP
    sl_hit_dt = None
    tp_hit_dt = None
    for _, bar in df.iterrows():
        b_ts = int(safe_float(bar["time"], 0))
        if b_ts < entry_ts:
            continue
        b_dt = ts_to_ist_dt(b_ts)
        if side == "LONG":
            if sl_hit_dt is None and safe_float(bar["low"]) <= sl:
                sl_hit_dt = b_dt
            if tp_hit_dt is None and safe_float(bar["high"]) >= tp:
                tp_hit_dt = b_dt
        else:
            if sl_hit_dt is None and safe_float(bar["high"]) >= sl:
                sl_hit_dt = b_dt
            if tp_hit_dt is None and safe_float(bar["low"]) <= tp:
                tp_hit_dt = b_dt

    # Estimate pace from recent 1H volatility if not yet hit
    atr_val = max(1e-9, safe_float(last_bar["atr"]))
    px_now = max(1e-9, safe_float(last_bar["close"]))
    bar_move = max(atr_val * 0.45, px_now * 0.003)

    if tp_hit_dt is None:
        bars_to_tp = max(1, min(MAX_TRADE_HOLD_HOURS, int(math.ceil(abs(tp - px_now) / bar_move))))
        base_dt = ts_to_ist_dt(last_ts)
        tp_hit_dt = base_dt + timedelta(hours=bars_to_tp)
        tp_label = f"~{tp_hit_dt.strftime('%d %b, %I:%M %p IST')} (Est)"
    else:
        tp_label = f"{tp_hit_dt.strftime('%d %b, %I:%M %p IST')} (Hit)"

    if sl_hit_dt is None:
        bars_to_sl = max(1, min(MAX_TRADE_HOLD_HOURS, int(math.ceil(abs(px_now - sl) / bar_move))))
        base_dt = ts_to_ist_dt(last_ts)
        sl_hit_dt = base_dt + timedelta(hours=bars_to_sl)
        sl_label = f"~{sl_hit_dt.strftime('%d %b, %I:%M %p IST')} (Est)"
    else:
        sl_label = f"{sl_hit_dt.strftime('%d %b, %I:%M %p IST')} (Hit)"

    return sl_label, tp_label


def estimate_consensus_win_prob(cons: dict, df: pd.DataFrame, funding: float, sym: str, journal: dict) -> float:
    live_hist = [t for t in journal["trades"] if t["symbol"] == sym and t["status"] in ("WIN", "LOSS")]
    live_w = sum(1 for t in live_hist if t["status"] == "WIN")

    base_wr = cons["avg_wr_6m"] if cons["avg_wr_6m"] > 0 else 55.0
    consensus_boost = max(0.0, (cons["consensus_pct"] - 50.0) * 0.45)
    pf_boost = 4.0 if cons["avg_pf_6m"] >= 1.5 else (2.0 if cons["avg_pf_6m"] >= 1.2 else 0.0)

    r = df.iloc[-2]
    vol_boost = 2.5 if safe_float(r["volume"]) >= safe_float(r["vol_avg"]) * 1.15 else 0.0
    side = cons["consensus_side"]
    fund_boost = 2.5 if ((side == "LONG" and funding <= 0) or (side == "SHORT" and funding >= 0)) else 0.0

    raw = base_wr * 0.65 + 22.0 + consensus_boost + pf_boost + vol_boost + fund_boost
    if live_hist:
        live_wr = (live_w / len(live_hist)) * 100.0
        raw = raw * 0.8 + live_wr * 0.2

    return round(max(45.0, min(92.0, raw)), 1)


# ==================== JOURNAL & 30-MIN TRADE LIFECYCLE ====================
def update_journal_trades(journal: dict, ticker_map: dict, active_symbols_now: set[str]):
    now = now_utc()
    journal["bans"] = {
        s: info for s, info in journal.get("bans", {}).items()
        if datetime.fromisoformat(info["until"]) > now
    }

    for tr in journal["trades"]:
        if tr["status"] != "OPEN":
            continue
        sym = tr["symbol"]
        px = safe_float(ticker_map.get(sym, {}).get("mark_price"))

        outcome = None
        pnl_pct = 0.0
        entry, sl, tp = safe_float(tr["entry"]), safe_float(tr["sl"]), safe_float(tr["tp"])

        if px > 0 and entry > 0:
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

        # If trade is finished (hit SL/TP) OR coin no longer matches live setup criteria, close & free slot
        if outcome is None and (sym not in active_symbols_now or sym in journal["bans"]):
            if px > 0 and entry > 0:
                raw_ret = ((px - entry) / entry) if tr["side"] == "LONG" else ((entry - px) / entry)
                pnl_pct = (raw_ret - ROUND_TRIP_COST) * 100.0
                outcome = "WIN" if pnl_pct >= 0 else "LOSS"
            else:
                outcome, pnl_pct = "LOSS", 0.0

        if outcome:
            tr["status"] = outcome
            tr["closed_at"] = now_ist_str()
            tr["pnl_pct"] = round(pnl_pct, 2)
            send_telegram(f"APEX CLOSED ({outcome})\n{sym} {tr['side']} | {pnl_pct:+.2f}% (1x base)")

            recent = [x for x in journal["trades"] if x["symbol"] == sym and x["status"] in ("WIN", "LOSS")][-2:]
            if len(recent) == 2 and all(x["status"] == "LOSS" for x in recent):
                journal["bans"][sym] = {
                    "until": (now + timedelta(days=7)).isoformat(),
                    "reason": "Auto-banned 7d after 2 straight losses",
                }


def main():
    journal = load_journal()
    fg = fetch_fear_greed()
    news = fetch_news_guard()
    symbols, ticker_map = fetch_delta_universe(TOP_N_COINS)

    # First pass over live coins to evaluate 20 strategies & see which coins currently match criteria
    coin_evaluations = {}
    coin_charts = {}

    for sym in symbols:
        if sym in journal["bans"]:
            continue
        df = fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue

        recent_bars = extract_recent_bars(df, 120)
        coin_charts[sym] = recent_bars

        cons = evaluate_20_strategies(df, sym)
        tinfo = ticker_map[sym]
        r = df.iloc[-2]
        entry_row = df.iloc[-1]
        entry_ts = int(safe_float(entry_row["time"], time.time()))
        cur_px = safe_float(entry_row["open"]) or tinfo["mark_price"]
        atr_val = safe_float(r["atr"])
        funding_val = safe_float(tinfo["funding_rate"])
        sig_candle_ist = ts_to_ist_str(r["time"]) if "time" in r else now_ist_str()
        entry_candle_ist = ts_to_ist_str(entry_row["time"]) if "time" in entry_row else now_ist_str()

        side = cons["consensus_side"] if cons["consensus_side"] != "NEUTRAL" else ("LONG" if r["close"] >= r["ema200"] else "SHORT")
        if atr_val > 0 and cur_px > 0:
            raw_sl = cur_px - atr_val * 1.7 if side == "LONG" else cur_px + atr_val * 1.7
            raw_tp = cur_px + atr_val * 3.8 if side == "LONG" else cur_px - atr_val * 3.8
            sug_sl, sug_tp, rr_ok, rr_val = enforce_rr_bounds(cur_px, raw_sl, raw_tp, side)
        else:
            sug_sl, sug_tp, rr_ok, rr_val = cur_px, cur_px, False, 0.0

        sl_time_ist, tp_time_ist = compute_exact_target_stop_times(df, entry_ts, side, sug_sl, sug_tp)
        win_prob = estimate_consensus_win_prob(cons, df, funding_val, sym, journal)

        passes_consensus = (
            cons["consensus_side"] in ("LONG", "SHORT")
            and cons["agree_count"] >= CONSENSUS_MIN_COUNT
            and cons["consensus_pct"] >= CONSENSUS_MIN_PCT
            and win_prob >= MIN_WIN_PROB
            and rr_ok
            and abs(funding_val) <= MAX_FUNDING_ABS
            and not news["high_risk"]
        )

        agree_names = [s["name"] for s in cons["strategies_6m"] if s["live_signal"] == cons["consensus_side"]][:4]
        why_text = (
            f"{cons['consensus_ratio']} ({cons['consensus_pct']}%) strategies confirm {side} on 1H "
            f"(6M avg WR {cons['avg_wr_6m']}% | PF {cons['avg_pf_6m']}); "
            f"top signals: {', '.join(agree_names) if agree_names else 'mixed'}."
        )

        coin_evaluations[sym] = {
            "symbol": sym,
            "timeframe": "1H",
            "entry_candle_ts": entry_ts,
            "candle_ist": entry_candle_ist,
            "entry_time_ist": entry_candle_ist,
            "signal_candle_ist": sig_candle_ist,
            "sl_time_ist": sl_time_ist,
            "tp_time_ist": tp_time_ist,
            "price": fmt_price(tinfo["mark_price"]),
            "funding_pct": round(funding_val * 100.0, 4),
            "suggested_side": side,
            "consensus_ratio": cons["consensus_ratio"],
            "consensus_pct": cons["consensus_pct"],
            "agree_count": cons["agree_count"],
            "total_strategies": TOTAL_STRATEGIES,
            "long_votes": cons["long_votes"],
            "short_votes": cons["short_votes"],
            "win_prob": win_prob,
            "avg_wr_6m": cons["avg_wr_6m"],
            "avg_pf_6m": cons["avg_pf_6m"],
            "avg_quality_6m": cons["avg_quality_6m"],
            "atr_px": round(atr_val, 6),
            "entry_px": round(cur_px, 6),
            "sl_px": round(sug_sl, 6),
            "tp_px": round(sug_tp, 6),
            "rr_ratio": rr_val,
            "entry_str": fmt_price(cur_px),
            "sl_str": fmt_price(sug_sl),
            "tp_str": fmt_price(sug_tp),
            "passes_70_gate": passes_consensus,
            "why_works": why_text,
            "strategies_6m": cons["strategies_6m"],
            "candles": recent_bars,
        }
        time.sleep(0.08)

    matching_symbols = {s for s, info in coin_evaluations.items() if info["passes_70_gate"]}
    update_journal_trades(journal, ticker_map, matching_symbols)

    open_syms = {t["symbol"] for t in journal["trades"] if t["status"] == "OPEN"}
    for sym in sorted(matching_symbols):
        if sym not in open_syms:
            info = coin_evaluations[sym]
            sig = {
                "id": f"{sym}_{int(time.time())}",
                "timeframe": "1H",
                "signal_candle_ist": info["signal_candle_ist"],
                "entry_candle_ist": info["entry_candle_ist"],
                "entry_time_ist": info["entry_time_ist"],
                "sl_time_ist": info["sl_time_ist"],
                "tp_time_ist": info["tp_time_ist"],
                "opened_at": now_ist_str(),
                "closed_at": None,
                "symbol": sym,
                "side": info["suggested_side"],
                "engine": f"CONSENSUS_{info['agree_count']}_OF_20",
                "consensus_ratio": info["consensus_ratio"],
                "consensus_pct": info["consensus_pct"],
                "agree_count": info["agree_count"],
                "avg_quality_6m": info["avg_quality_6m"],
                "entry": info["entry_px"],
                "sl": info["sl_px"],
                "tp": info["tp_px"],
                "rr_ratio": info["rr_ratio"],
                "entry_str": info["entry_str"],
                "sl_str": info["sl_str"],
                "tp_str": info["tp_str"],
                "win_prob": info["win_prob"],
                "bt_wr": info["avg_wr_6m"],
                "bt_pf": info["avg_pf_6m"],
                "funding_pct": info["funding_pct"],
                "why_works": info["why_works"],
                "strategies_6m": info["strategies_6m"],
                "candles": info["candles"],
                "status": "OPEN",
                "pnl_pct": 0.0,
            }
            journal["trades"].append(sig)
            send_telegram(
                f"APEX 20-STRATEGY SIGNAL: {sym} ({info['suggested_side']})\n"
                f"Proof: {info['consensus_ratio']} ({info['consensus_pct']}%) | Win Prob: {info['win_prob']}%\n"
                f"Entry: {info['entry_str']} @ {info['entry_time_ist']}\n"
                f"SL: {info['sl_str']} ({info['sl_time_ist']})\n"
                f"TP: {info['tp_str']} ({info['tp_time_ist']})"
            )

    watchlist = list(coin_evaluations.values())
    watchlist.sort(key=lambda x: (x["agree_count"], x["avg_quality_6m"], x["win_prob"]), reverse=True)
    for idx, item in enumerate(watchlist, start=1):
        item["rank"] = idx

    # Select Top 2-3 Final Daily Trades: prioritize >=70% consensus, then fill up to 3 with highest-probability positive-PF setups
    strict_matches = [coin_evaluations[s] for s in matching_symbols]
    strict_matches.sort(key=lambda x: (x["avg_quality_6m"], x["agree_count"], x["win_prob"]), reverse=True)
    if len(strict_matches) >= 2:
        final_trades = strict_matches[:3]
    else:
        candidates = [
            c for c in coin_evaluations.values()
            if c["agree_count"] >= 4 and c["avg_pf_6m"] >= 1.15 and c["rr_ratio"] >= MIN_RR_RATIO
        ]
        candidates.sort(key=lambda x: (1 if x["passes_70_gate"] else 0, x["win_prob"], x["agree_count"], x["avg_pf_6m"]), reverse=True)
        final_trades = candidates[:3]
    for idx, ft in enumerate(final_trades, start=1):
        ft["final_rank"] = idx

    active_list = [t for t in journal["trades"] if t["status"] == "OPEN"][::-1]
    for tr in active_list:
        if not tr.get("candles") and tr.get("symbol") in coin_charts:
            tr["candles"] = coin_charts[tr["symbol"]]

    closed = [t for t in journal["trades"] if t["status"] in ("WIN", "LOSS")]
    wins = sum(1 for t in closed if t["status"] == "WIN")
    actual_wr = round((wins / len(closed)) * 100.0, 1) if closed else 0.0
    net_base_pnl = round(sum(t["pnl_pct"] for t in closed), 2)

    journal["trades"] = journal["trades"][-120:]
    save_journal(journal)

    dashboard = {
        "updated_ist": now_ist_str(),
        "refresh_interval_minutes": 30,
        "timeframe": "1H",
        "backtest_window": "6 Months (180d)",
        "total_strategies": TOTAL_STRATEGIES,
        "consensus_gate_pct": CONSENSUS_MIN_PCT,
        "scanned_coins": len(symbols),
        "fear_greed": fg,
        "news_guard": news,
        "coin_charts": coin_charts,
        "stats": {
            "total_closed": len(closed),
            "wins": wins,
            "losses": len(closed) - wins,
            "actual_wr": actual_wr,
            "net_base_pnl_pct": net_base_pnl,
            "open_count": len(active_list),
            "banned_count": len(journal["bans"]),
        },
        "final_confirmed_trades": final_trades,
        "active_trades": active_list,
        "qualified_coins": watchlist,
        "recent_history": closed[-20:][::-1],
        "banned_coins": [
            {"symbol": k, "reason": v["reason"], "until": v["until"][:10]}
            for k, v in journal["bans"].items()
        ],
    }
    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    print(f"Done. Scanned: {len(watchlist)} | Final #1-#10 Trades: {len(final_trades)}")


if __name__ == "__main__":
    main()
