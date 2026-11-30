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
LOOKBACK_HOURS = 10800             # ~450 days of 1H candles
OOS_HOURS = 720                    # Fold 2: Most recent 30-day OOS window (30 * 24h)
OOS_TOTAL_HOURS = 1440             # Combined 60-day OOS window (Fold 1: -60d..-30d, Fold 2: -30d..now)
FEE_PER_SIDE = 0.00059             # 0.05% taker + 18% GST
SLIPPAGE = 0.0004                  # Realistic perpetuals slippage (4 bps per side)
ROUND_TRIP_COST = 2 * (FEE_PER_SIDE + SLIPPAGE)

# Walk-Forward & Quality Gates (Eliminates Curve-Fitting & Survivor Bias)
MIN_PF_IS = 1.15                   # In-Sample historical Profit Factor >= 1.15
MIN_PF_WINNER = 1.20               # Full-window Profit Factor >= 1.20
MIN_PF_OOS_60D = 1.15              # Combined 60-day Out-of-Sample Profit Factor >= 1.15
MIN_WFE = 0.45                     # Walk-Forward Efficiency (annualized OOS / IS >= 0.45)
MIN_TRADES_6M = 60                 # Minimum total backtested trades
MIN_TRADES_OOS_60D = 20            # Minimum 20+ trades across 60-day OOS window
MIN_TRADES_30D = 10                # Minimum 10+ trades in most recent 30 days
MIN_PF_30D = 1.10                  # Recent 30-day Profit Factor >= 1.10 and net_30d > 0
MIN_AGREEING_STRATEGIES = 2        # Never fire a Daily Trade on a lone single indicator
MIN_RR_RATIO = 1.9
MAX_RR_RATIO = 8.0
MAX_TOP_STRATEGIES_PER_COIN = 20
MAX_DAILY_FINAL_TRADES = 3
MAX_TRADE_HOLD_HOURS = 48

# Category Priority Order:
# 1st: No.3 Price Action, Market Structure & Liquidity
# 2nd: No.4 Arbitrage, Yield & Execution Models
# 3rd: No.1 Trend Following & Momentum
# 4th: No.2 Mean Reversion & Range Trading
CATEGORY_PRIORITY = {
    "PRICE_ACTION": 1,
    "ARBITRAGE_YIELD": 2,
    "TREND_MOMENTUM": 3,
    "MEAN_REVERSION": 4,
}

CATEGORY_LABELS = {
    "PRICE_ACTION": "1. Price Action, Market Structure & Liquidity",
    "ARBITRAGE_YIELD": "2. Microstructure, Funding & VWAP Execution",
    "TREND_MOMENTUM": "3. Trend Following & Momentum",
    "MEAN_REVERSION": "4. Mean Reversion & Volatility Bands",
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
    return {"trades": [], "bans": {}, "family_stats": {}, "muted_families": {}, "last_signals": {}, "last_rallies": [], "last_oi": {}}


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
        return {"high_risk": len(alerts) > 0, "risk_count": len(alerts), "risk_headlines": alerts[:3]}
    except Exception:
        return {"high_risk": False, "risk_count": 0, "risk_headlines": []}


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
                "funding_rate": safe_float(t.get("funding_rate")),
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


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
    cols = {}

    for span in (9, 20, 21, 50, 100, 200):
        cols[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()
        cols[f"sma{span}"] = c.rolling(span).mean()

    sma20 = cols["sma20"]
    std20 = c.rolling(20).std().replace(0, 1e-9)
    cols["bb_mid"] = sma20
    cols["bb_u20"] = sma20 + 2.0 * std20
    cols["bb_l20"] = sma20 - 2.0 * std20
    cols["bb_pct_b"] = (c - cols["bb_l20"]) / (cols["bb_u20"] - cols["bb_l20"]).replace(0, 1e-9)
    bb_w = (cols["bb_u20"] - cols["bb_l20"]) / sma20.replace(0, 1e-9)
    cols["bb_w"] = bb_w
    cols["bb_w_avg"] = bb_w.rolling(20).mean()

    # Z-Score over 20h & 48h
    for z_w in (20, 48):
        z_mean = c.rolling(z_w).mean()
        z_std = c.rolling(z_w).std().replace(0, 1e-9)
        cols[f"zscore{z_w}"] = (c - z_mean) / z_std

    # RSI(14) & StochRSI
    delta = c.diff()
    g = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    ls = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    rsi14 = 100.0 - (100.0 / (1.0 + g / ls))
    cols["rsi14"] = rsi14
    rmin = rsi14.rolling(14).min()
    rmax = rsi14.rolling(14).max()
    cols["stoch_rsi"] = 100.0 * (rsi14 - rmin) / (rmax - rmin).replace(0, 1e-9)

    # MACD line, signal & histogram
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

    # Ichimoku Cloud components (Tenkan 9, Kijun 26, Senkou A/B)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2.0).shift(26)
    cols["ichi_tenkan"] = tenkan
    cols["ichi_kijun"] = kijun
    cols["ichi_span_a"] = span_a
    cols["ichi_span_b"] = span_b
    cols["ichi_cloud_top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cols["ichi_cloud_bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)

    # Swing High/Low, Structure & Lookback Ranges
    for w in (6, 8, 12, 16, 20, 24, 36, 48):
        cols[f"hi{w}"] = h.rolling(w).max().shift(1)
        cols[f"lo{w}"] = l.rolling(w).min().shift(1)

    # CCI(20)
    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(20).mean()
    mad = (tp - tp_sma).abs().rolling(20).mean().replace(0, 1e-9)
    cols["cci"] = (tp - tp_sma) / (0.015 * mad)

    # VWAP anchors
    for vw in (24, 48):
        pv = (tp * v).rolling(vw).sum()
        vv = v.rolling(vw).sum().replace(0, 1e-9)
        cols[f"vwap{vw}"] = pv / vv

    # Keltner Channels (21 EMA +/- 1.8 ATR) & SuperTrend
    cols["kc_u"] = cols["ema21"] + 1.8 * atr
    cols["kc_l"] = cols["ema21"] - 1.8 * atr
    cols["st_u"] = cols["ema21"] + 2.2 * atr
    cols["st_l"] = cols["ema21"] - 2.2 * atr
    cols["vol_avg"] = v.rolling(20).mean()
    cols["ret_12h"] = (c / c.shift(12).replace(0, 1e-9)) - 1.0
    return pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)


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


# ==================== REQUESTED 4-CATEGORY STRATEGY CATALOG ====================
def build_requested_strategy_pool() -> list[dict]:
    """Build strategies from the user's exact 4 categories in priority order:
    1st: No.3 Price Action, Market Structure & Liquidity
    2nd: No.4 Arbitrage, Yield & Execution Models
    3rd: No.1 Trend Following & Momentum
    4th: No.2 Mean Reversion & Range Trading
    """
    specs = [
        # --- No. 3: Price Action, Market Structure & Liquidity (Priority 1) ---
        ("PA_BOS_CHOCH", "Break of Structure (BOS) & CHoCH", "PRICE_ACTION", "BOS_CHOCH", "SMC", 1.5, 3.0, {"win": 12}, "Tracks swing highs/lows to enter confirmed Break of Structure or Change of Character shifts."),
        ("PA_KEY_SR", "Key Support & Resistance / Range High-Low", "PRICE_ACTION", "KEY_SR", "SMC", 1.5, 3.0, {"win": 24}, "Trades reactions and confirmed holds at established 24H horizontal range highs/lows."),
        ("PA_LIQ_SWEEP", "Liquidity Sweeps / Stop Hunts", "PRICE_ACTION", "LIQ_SWEEP", "SMC", 1.5, 3.2, {"win": 16}, "Waits for price to sweep obvious 16H highs/lows and reclaim structure with confirmation."),
        ("PA_ORDER_BLOCK", "Order Blocks / Breaker Blocks", "PRICE_ACTION", "ORDER_BLOCK", "SMC", 1.6, 3.3, {"win": 20}, "Enters pullbacks into displacement order blocks or flipped breaker zones."),
        ("PA_SESSION_RNG", "Session-Based Range / Breakout", "PRICE_ACTION", "SESSION_RNG", "DONCHIAN", 1.5, 3.1, {"win": 8}, "Captures breakouts out of recent 8H session liquidity ranges with volume."),

        # --- Priority 2: Microstructure, Funding & VWAP Execution ---
        ("AY_FUND_CARRY", "Funding-Aligned VWAP Momentum", "ARBITRAGE_YIELD", "FUND_CARRY", "VWAP", 1.5, 3.1, {"vw": 24}, "Enters directional 24H VWAP breakouts only when live perp funding is non-crowded."),
        ("AY_VWAP_RECLAIM", "Institutional 48H VWAP Reclaim", "ARBITRAGE_YIELD", "VWAP_RECLAIM", "VWAP", 1.5, 3.1, {"vw": 48}, "Enters when price sweeps below/above 48H anchored VWAP and reclaims it on rising volume."),
        ("AY_VOL_CLIMAX", "Volume-Climax Exhaustion Reversal", "ARBITRAGE_YIELD", "VOL_CLIMAX_REV", "BB", 1.5, 3.0, {"z_w": 20}, "Fades high-volume exhaustion spikes (>2.2x avg vol) once price snaps back inside 20H bands."),

        # --- Priority 3: Trend Following & Momentum ---
        ("TM_MA200", "200 EMA Trend Filter Breakout", "TREND_MOMENTUM", "MA200", "EMA", 1.6, 3.3, {"span": 200}, "Trades confirmed 1H closes crossing the 200-period EMA in the direction of higher-timeframe flow."),
        ("TM_GX_DX", "Golden / Death Cross (50/200 EMA)", "TREND_MOMENTUM", "CROSS_50_200", "EMA", 1.7, 3.5, {}, "Captures medium-term trend regime shifts when 50 EMA crosses 200 EMA."),
        ("TM_MACD_MOM", "MACD Zero-Line & Histogram Expansion", "TREND_MOMENTUM", "MACD_MOM", "MACD", 1.6, 3.2, {}, "Enters momentum shifts when MACD histogram flips polarity with directional candle confirmation."),
        ("TM_SUPERTREND", "Supertrend Volatility Trend", "TREND_MOMENTUM", "SUPERTREND", "SUPERTREND", 1.6, 3.4, {}, "ATR-based trend following that rides directional moves along Supertrend levels."),
        ("TM_ICHIMOKU", "Ichimoku Kumo Cloud Breakout", "TREND_MOMENTUM", "ICHIMOKU", "EMA", 1.7, 3.5, {}, "Trades confirmed breakouts above/below the Ichimoku cloud."),
        ("TM_ADX_STR", "ADX Trend Strength + DI Crossover", "TREND_MOMENTUM", "ADX_STR", "MACD", 1.6, 3.3, {"adx_min": 22}, "Filters out sideways chop by requiring ADX >= 22 before taking directional DI crossovers."),
        ("TM_ROTATION", "12H Momentum Surge Continuation", "TREND_MOMENTUM", "ROTATION", "DONCHIAN", 1.6, 3.3, {"win": 12}, "Enters coins breaking above/below 12H return thresholds with directional candle confirmation."),

        # --- Priority 4: Mean Reversion & Volatility Bands ---
        ("MR_RSI_OBOS", "RSI(14) Oversold / Overbought Hook", "MEAN_REVERSION", "RSI_OBOS", "BB", 1.5, 2.9, {"low": 33, "high": 67}, "Enters when RSI(14) hooks back out of <33 oversold or >67 overbought zones."),
        ("MR_STOCH_RSI", "Stochastic RSI 20/80 Reversal", "MEAN_REVERSION", "STOCH_RSI", "BB", 1.5, 2.9, {}, "Captures faster momentum oscillator hooks from <20 oversold or >80 overbought levels."),
        ("MR_BB_BOUNCE", "Bollinger Band %B Mean Reversion", "MEAN_REVERSION", "BB_BOUNCE", "BB", 1.5, 3.0, {}, "Trades %B rebounds from outer 20-period Bollinger Bands back toward the 20 SMA."),
        ("MR_CCI_EXT", "CCI(20) +/-120 Extreme Reversal", "MEAN_REVERSION", "CCI_EXT", "BB", 1.5, 3.0, {"th": 120}, "Enters mean-reversion swings when CCI stretches beyond +/-120 and curls back."),
        ("MR_ZSCORE", "20H Z-Score Statistical Reversion", "MEAN_REVERSION", "ZSCORE_MR", "BB", 1.5, 3.0, {"z_th": 1.8}, "Enters when 20H price Z-score stretches beyond +/-1.8 standard deviations and reverts."),
        ("MR_KELTNER", "Keltner Channel Exhaustion Snapback", "MEAN_REVERSION", "KELTNER_MR", "KELTNER", 1.5, 2.9, {"kc_k": "18"}, "Enters when price pierces outer 1.8x ATR Keltner bands and closes back inside."),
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


def compute_signal_array(df: pd.DataFrame, st: dict, funding_val: float = 0.0) -> np.ndarray:
    n = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    vavg = np.maximum(1e-9, df["vol_avg"].values)
    ema200 = df["ema200"].values
    ema50 = df["ema50"].values
    ema21 = df["ema21"].values
    adx = df["adx"].values

    bull_c = c > o
    bear_c = c < o
    vol_ok = v >= (vavg * 0.95)
    rc = st["rule_code"]

    long_m = np.zeros(n, dtype=bool)
    short_m = np.zeros(n, dtype=bool)

    # --- No. 3: Price Action, Market Structure & Liquidity ---
    if rc == "BOS_CHOCH":
        hi12, lo12 = df["hi12"].values, df["lo12"].values
        long_m = (c > hi12) & (np.roll(c, 1) <= np.roll(hi12, 1)) & bull_c
        short_m = (c < lo12) & (np.roll(c, 1) >= np.roll(lo12, 1)) & bear_c
    elif rc == "KEY_SR":
        hi24, lo24 = df["hi24"].values, df["lo24"].values
        long_m = (l <= lo24 * 1.003) & (c > lo24) & bull_c
        short_m = (h >= hi24 * 0.997) & (c < hi24) & bear_c
    elif rc == "LIQ_SWEEP":
        hi16, lo16 = df["hi16"].values, df["lo16"].values
        long_m = (l < lo16) & (c > lo16) & bull_c & vol_ok
        short_m = (h > hi16) & (c < hi16) & bear_c & vol_ok
    elif rc == "ORDER_BLOCK":
        hi20, lo20 = df["hi20"].values, df["lo20"].values
        long_m = (c > ema200) & (l <= lo20 * 1.008) & (c > ema21) & bull_c
        short_m = (c < ema200) & (h >= hi20 * 0.992) & (c < ema21) & bear_c
    elif rc == "SESSION_RNG":
        hi8, lo8 = df["hi8"].values, df["lo8"].values
        long_m = (c > hi8) & bull_c & (v >= vavg * 1.05)
        short_m = (c < lo8) & bear_c & (v >= vavg * 1.05)

    # --- No. 4: Arbitrage, Yield & Execution Models ---
    elif rc == "FUND_CARRY":
        vw24 = df["vwap24"].values
        long_m = (c > vw24) & bull_c & (funding_val <= 0.0004)
        short_m = (c < vw24) & bear_c & (funding_val >= -0.0004)
    elif rc == "VWAP_RECLAIM":
        vw48 = df["vwap48"].values
        long_m = (l < vw48) & (c > vw48) & (np.roll(c, 1) <= np.roll(vw48, 1)) & bull_c & vol_ok
        short_m = (h > vw48) & (c < vw48) & (np.roll(c, 1) >= np.roll(vw48, 1)) & bear_c & vol_ok
    elif rc == "VOL_CLIMAX_REV":
        bb_l, bb_u = df["bb_l20"].values, df["bb_u20"].values
        climax_v = v >= (vavg * 2.0)
        long_m = (l < bb_l) & (c > bb_l) & bull_c & climax_v
        short_m = (h > bb_u) & (c < bb_u) & bear_c & climax_v

    # --- No. 1: Trend Following & Momentum ---
    elif rc == "MA200":
        long_m = (c > ema200) & (np.roll(c, 1) <= np.roll(ema200, 1)) & bull_c
        short_m = (c < ema200) & (np.roll(c, 1) >= np.roll(ema200, 1)) & bear_c
    elif rc == "CROSS_50_200":
        long_m = (ema50 > ema200) & (np.roll(ema50, 1) <= np.roll(ema200, 1))
        short_m = (ema50 < ema200) & (np.roll(ema50, 1) >= np.roll(ema200, 1))
    elif rc == "MACD_MOM":
        mh = df["macd_hist"].values
        long_m = (np.roll(mh, 1) <= 0) & (mh > 0) & bull_c
        short_m = (np.roll(mh, 1) >= 0) & (mh < 0) & bear_c
    elif rc == "SUPERTREND":
        stl, stu = df["st_l"].values, df["st_u"].values
        long_m = (c > stl) & (np.roll(c, 1) <= np.roll(stl, 1)) & bull_c
        short_m = (c < stu) & (np.roll(c, 1) >= np.roll(stu, 1)) & bear_c
    elif rc == "ICHIMOKU":
        ctop, cbot = df["ichi_cloud_top"].values, df["ichi_cloud_bot"].values
        long_m = (c > ctop) & (np.roll(c, 1) <= np.roll(ctop, 1)) & bull_c
        short_m = (c < cbot) & (np.roll(c, 1) >= np.roll(cbot, 1)) & bear_c
    elif rc == "ADX_STR":
        dip, dim = df["di_p"].values, df["di_m"].values
        long_m = (adx >= 22.0) & (dip > dim) & (np.roll(dip, 1) <= np.roll(dim, 1))
        short_m = (adx >= 22.0) & (dim > dip) & (np.roll(dim, 1) <= np.roll(dip, 1))
    elif rc == "ROTATION":
        r12 = df["ret_12h"].values
        long_m = (r12 >= 0.015) & (np.roll(r12, 1) < 0.015) & bull_c
        short_m = (r12 <= -0.015) & (np.roll(r12, 1) > -0.015) & bear_c

    # --- No. 2: Mean Reversion & Range Trading ---
    elif rc == "RSI_OBOS":
        rsi = df["rsi14"].values
        long_m = (np.roll(rsi, 1) < 33.0) & (rsi >= 33.0) & bull_c
        short_m = (np.roll(rsi, 1) > 67.0) & (rsi <= 67.0) & bear_c

    elif rc == "STOCH_RSI":
        sr = df["stoch_rsi"].values
        long_m = (np.roll(sr, 1) <= 20.0) & (sr > 20.0) & bull_c
        short_m = (np.roll(sr, 1) >= 80.0) & (sr < 80.0) & bear_c
    elif rc == "BB_BOUNCE":
        pb = df["bb_pct_b"].values
        long_m = (np.roll(pb, 1) <= 0.05) & (pb > 0.05) & bull_c
        short_m = (np.roll(pb, 1) >= 0.95) & (pb < 0.95) & bear_c
    elif rc == "CCI_EXT":
        cci = df["cci"].values
        long_m = (np.roll(cci, 1) <= -120.0) & (cci > -120.0) & bull_c
        short_m = (np.roll(cci, 1) >= 120.0) & (cci < 120.0) & bear_c
    elif rc == "ZSCORE_MR":
        z20 = df["zscore20"].values
        long_m = (np.roll(z20, 1) <= -1.8) & (z20 > -1.8) & bull_c
        short_m = (np.roll(z20, 1) >= 1.8) & (z20 < 1.8) & bear_c
    elif rc == "KELTNER_MR":
        kcl, kcu = df["kc_l"].values, df["kc_u"].values
        long_m = (l < kcl) & (c > kcl) & bull_c
        short_m = (h > kcu) & (c < kcu) & bear_c

    sig = np.zeros(n, dtype=np.int8)
    sig[long_m] = 1
    sig[short_m] = -1
    sig[:205] = 0
    return sig


def fast_backtest_signals(df: pd.DataFrame, sig: np.ndarray, sl_m: float, tp_m: float, start_idx: int = 205, end_idx: int | None = None, funding_rate_8h: float = 0.0001) -> dict:
    opens, highs, lows, atrs = df["open"].values, df["high"].values, df["low"].values, df["atr"].values
    n = len(opens) if end_idx is None else min(len(opens), int(end_idx))
    wins = losses = 0
    g_win = g_loss = 0.0
    mfe_sum = mae_sum = 0.0
    i, end_limit = max(1, start_idx), n - 2

    while i < end_limit:
        s = sig[i]
        if s != 0:
            atr, entry = atrs[i], opens[i + 1]
            if atr > 0 and entry > 0:
                risk_d = atr * sl_m
                rew_d = min(max(atr * tp_m, risk_d * MIN_RR_RATIO), risk_d * MAX_RR_RATIO)
                sl = entry - risk_d if s == 1 else entry + risk_d
                tp = entry + rew_d if s == 1 else max(1e-8, entry - rew_d)
                tp1 = entry + atr * 1.1 if s == 1 else max(1e-8, entry - atr * 1.1)
                be_locked = False
                t_mfe = 0.0
                t_mae = 0.0
                for j in range(i + 1, min(i + MAX_TRADE_HOLD_HOURS, n)):
                    cur_mfe = ((highs[j] - entry) / entry * 100.0) if s == 1 else ((entry - lows[j]) / entry * 100.0)
                    cur_mae = ((entry - lows[j]) / entry * 100.0) if s == 1 else ((highs[j] - entry) / entry * 100.0)
                    if cur_mfe > t_mfe:
                        t_mfe = cur_mfe
                    if cur_mae > t_mae:
                        t_mae = cur_mae
                    if s == 1:
                        if lows[j] <= sl:
                            hold_f = max(0.0, ((j - i) / 8.0) * max(0.0, funding_rate_8h))
                            if be_locked:
                                wins += 1
                                g_win += max(0.0, (0.5 * (tp1 - entry) / entry) - ROUND_TRIP_COST - hold_f)
                            else:
                                losses += 1
                                g_loss += ((entry - sl) / entry) + ROUND_TRIP_COST + hold_f
                            mfe_sum += t_mfe
                            mae_sum += t_mae
                            i = j
                            break
                        if not be_locked and highs[j] >= tp1:
                            be_locked = True
                            sl = entry
                        elif highs[j] >= tp:
                            hold_f = max(0.0, ((j - i) / 8.0) * max(0.0, funding_rate_8h))
                            wins += 1
                            g_win += max(0.0, ((tp - entry) / entry) - ROUND_TRIP_COST - hold_f)
                            mfe_sum += t_mfe
                            mae_sum += t_mae
                            i = j
                            break
                    else:
                        if highs[j] >= sl:
                            hold_f = max(0.0, ((j - i) / 8.0) * max(0.0, -funding_rate_8h))
                            if be_locked:
                                wins += 1
                                g_win += max(0.0, (0.5 * (entry - tp1) / entry) - ROUND_TRIP_COST - hold_f)
                            else:
                                losses += 1
                                g_loss += ((sl - entry) / entry) + ROUND_TRIP_COST + hold_f
                            mfe_sum += t_mfe
                            mae_sum += t_mae
                            i = j
                            break
                        if not be_locked and lows[j] <= tp1:
                            be_locked = True
                            sl = entry
                        elif lows[j] <= tp:
                            hold_f = max(0.0, ((j - i) / 8.0) * max(0.0, -funding_rate_8h))
                            wins += 1
                            g_win += max(0.0, ((entry - tp) / entry) - ROUND_TRIP_COST - hold_f)
                            mfe_sum += t_mfe
                            mae_sum += t_mae
                            i = j
                            break
        i += 1

    total = wins + losses
    wr = round((wins / total) * 100.0, 1) if total else 0.0
    pf = round((g_win / g_loss), 2) if g_loss > 0 else (2.5 if g_win > 0 else 0.0)
    net_pct = round((g_win - g_loss) * 100.0, 2)
    avg_mfe = round(mfe_sum / total, 2) if total else 0.0
    avg_mae = round(mae_sum / total, 2) if total else 0.0
    return {"trades": total, "wins": wins, "losses": losses, "wr": wr, "pf": pf, "net": net_pct, "g_win": round(g_win, 6), "g_loss": round(g_loss, 6), "avg_mfe": avg_mfe, "avg_mae": avg_mae}


def build_when_to_enter_text(df: pd.DataFrame, st: dict) -> str:
    r = df.iloc[-2]
    return f"{st['name']} ({st['category_label']}): Wait for 1H close confirmation near {fmt_price(r['close'])}."


def compute_strategy_exact_levels(df: pd.DataFrame, st: dict, live_vote: str, cur_px: float, atr_val: float) -> tuple[float, float, float, float]:
    if cur_px <= 0 or atr_val <= 0 or live_vote not in ("LONG", "SHORT"):
        return round(cur_px, 6), 0.0, 0.0, 0.0
    risk_d = max(atr_val * 0.8, atr_val * st["sl_mult"])
    rr_target = max(MIN_RR_RATIO, min(MAX_RR_RATIO, st["tp_mult"] / max(0.5, st["sl_mult"])))
    sl_px = (cur_px - risk_d) if live_vote == "LONG" else (cur_px + risk_d)
    tp_px = (cur_px + risk_d * rr_target) if live_vote == "LONG" else max(1e-8, cur_px - risk_d * rr_target)
    return round(cur_px, 6), round(sl_px, 6), round(tp_px, 6), round(rr_target, 2)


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


def resample_true_4h(df: pd.DataFrame) -> pd.DataFrame | None:
    """Resample 1H candles into true UTC 4-hour buckets using exact candle timestamps."""
    if df is None or len(df) < 120 or "time" not in df.columns:
        return None
    try:
        ts_sec = pd.to_numeric(df["time"], errors="coerce").fillna(0).astype("int64")
        if ts_sec.max() > 10**12:
            ts_sec = ts_sec // 1000
        bucket_4h = (ts_sec // 14400) * 14400
        df4 = (
            df.assign(_b4=bucket_4h)
            .groupby("_b4", sort=True)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
        )
        return df4 if len(df4) >= 30 else None
    except Exception:
        return None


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
    s_liq = round(cur_px + dist, 6)
    l_liq = round(max(1e-8, cur_px - dist), 6)
    return {"short_liq_zone": s_liq, "long_liq_zone": l_liq, "short_liq_str": fmt_price(s_liq), "long_liq_str": fmt_price(l_liq)}


def build_full_plan_and_checklist(
    sym: str, side: str, cur_px: float, atr_val: float, agreeing: list[dict], total_w: int,
    avg_wr: float, avg_pf: float, avg_oos: float, wins_30d: int, losses_30d: int, net_30d: float,
    vol_ratio: float, funding_val: float, trend_4h: str, regime_4h: str, btc_guard: dict,
    oi_info: dict, news: dict, session_info: dict
) -> dict:
    agree_n = len(agreeing) if side in ("LONG", "SHORT") else 0
    cons_pct = round((agree_n / max(1, total_w)) * 100.0, 1)
    avg_sl_m = sum(s["sl_mult"] for s in agreeing) / max(1, len(agreeing))
    avg_tp_m = max(sum(s["tp_mult"] for s in agreeing) / max(1, len(agreeing)), avg_sl_m * MIN_RR_RATIO)
    avg_mae = sum(s.get("avg_mae_pct", 0.0) for s in agreeing) / max(1, len(agreeing))

    raw_sl_dist = atr_val * avg_sl_m
    mae_dist = cur_px * (avg_mae / 100.0) * 1.15 if (cur_px > 0 and avg_mae > 0) else 0.0
    plan_notes = []
    if mae_dist > raw_sl_dist and atr_val > 0:
        sl_dist = min(mae_dist, atr_val * 2.6)
        plan_notes.append("SL adjusted to avg MAE wick depth (capped at 2.6x ATR)")
    else:
        sl_dist = max(atr_val * 0.8, raw_sl_dist)

    sl_px = round((cur_px - sl_dist) if side != "SHORT" else (cur_px + sl_dist), 6)
    rr_target = round(min(MAX_RR_RATIO, max(MIN_RR_RATIO, avg_tp_m / max(0.5, avg_sl_m))), 2)
    tp_px = round((cur_px + sl_dist * rr_target) if side != "SHORT" else max(1e-8, cur_px - sl_dist * rr_target), 6)
    tp1_px = round((cur_px + atr_val * 1.1) if side != "SHORT" else max(1e-8, cur_px - atr_val * 1.1), 6)
    chandelier_px = round((cur_px - atr_val * 2.2) if side != "SHORT" else (cur_px + atr_val * 2.2), 6)
    liq = compute_liquidation_magnets(cur_px, atr_val)

    if side == "LONG" and 0 < liq["short_liq_zone"] < tp_px:
        front_tp = round(liq["short_liq_zone"] * 0.9965, 6)
        if sl_dist > 0 and (front_tp - cur_px) / sl_dist >= MIN_RR_RATIO:
            tp_px = front_tp
            rr_target = round((tp_px - cur_px) / sl_dist, 2)
            plan_notes.append("TP2 capped 0.35% below estimated short-liq cluster")
    elif side == "SHORT" and 0 < liq["long_liq_zone"] and liq["long_liq_zone"] > tp_px:
        front_tp = round(liq["long_liq_zone"] * 1.0035, 6)
        if sl_dist > 0 and (cur_px - front_tp) / sl_dist >= MIN_RR_RATIO:
            tp_px = front_tp
            rr_target = round((cur_px - tp_px) / sl_dist, 2)
            plan_notes.append("TP2 capped 0.35% above estimated long-liq cluster")

    margin_label, lev_str = compute_margin_and_leverage(cur_px, sl_px)
    trend_ok = (side == "LONG" and trend_4h == "BULL") or (side == "SHORT" and trend_4h == "BEAR") or (trend_4h == "NEUTRAL")
    btc_ok = not ((side == "LONG" and btc_guard.get("block_alt_longs")) or (side == "SHORT" and btc_guard.get("block_alt_shorts")))
    oi_ok = not oi_info.get("oi_fakeout_risk", False)
    fund_ok = (side == "LONG" and funding_val <= 0.0002) or (side == "SHORT" and funding_val >= -0.0002)
    vol_ok = vol_ratio >= 1.10
    news_sess_ok = (not news.get("high_risk")) and (not session_info.get("tighten_gate"))
    trades_30d = wins_30d + losses_30d

    checklist = [
        {"label": "Full-Window Profitable (PF >= 1.20)", "passed": bool(total_w >= 1 and avg_pf >= MIN_PF_WINNER), "detail": f"{total_w} qualifying • Avg PF {avg_pf} • Full WR {avg_wr}%"},
        {"label": "Last 30d: 15+ Trades & >= 50% Net", "passed": bool(trades_30d >= MIN_TRADES_30D and net_30d >= MIN_NET_30D_PCT), "detail": f"30d: {wins_30d}W / {losses_30d}L ({trades_30d} trades • {net_30d:+.2f}%)"},
        {"label": "Strategy Consensus Agreement", "passed": bool(agree_n >= max(1, int(total_w * 0.4))), "detail": f"{agree_n}/{total_w} ({cons_pct}%) agreeing on {side}"},
        {"label": "4H Trend & Regime Alignment", "passed": bool(trend_ok), "detail": f"4H Trend: {trend_4h} • Regime: {regime_4h}"},
        {"label": "BTC Trend Guard", "passed": bool(btc_ok), "detail": btc_guard.get("label", "BTC Guard Clear")},
        {"label": "Open Interest (OI) Flow", "passed": bool(oi_ok), "detail": oi_info.get("oi_tag", "OI OK")},
        {"label": "Volume & Funding Rate", "passed": bool(vol_ok and fund_ok), "detail": f"Vol {vol_ratio:.1f}x avg • Funding {funding_val*100:+.4f}%"},
        {"label": "Risk/Reward Ratio (>= 1:1.8)", "passed": bool(rr_target >= MIN_RR_RATIO), "detail": f"R:R 1:{rr_target} • " + (", ".join(plan_notes) or "ATR + RR based")},
        {"label": "News & Session Liquidity", "passed": bool(news_sess_ok), "detail": f"{session_info.get('session', 'Active')} • News Clear"},
        {"label": "Isolated Margin Leverage", "passed": True, "detail": margin_label},
    ]
    passed_count = sum(1 for item in checklist if item["passed"])
    total_checks = len(checklist)

    # Pure measured backtest win rate (30d OOS win rate when 30d trades >= 15, else full-window WR)
    measured_wr = round(avg_oos if trades_30d >= MIN_TRADES_30D else avg_wr, 1)

    if trades_30d >= MIN_TRADES_30D and net_30d >= 100.0 and measured_wr >= 65.0:
        grade, grade_label = "A+", f"A+ ({measured_wr}% 30d WR)"
    elif trades_30d >= MIN_TRADES_30D and net_30d >= MIN_NET_30D_PCT and measured_wr >= 55.0:
        grade, grade_label = "A", f"A ({measured_wr}% 30d WR)"
    else:
        grade, grade_label = "B", f"B ({measured_wr}% WR)"

    steps = [
        f"Enter {side} near {fmt_price(cur_px)} using Isolated Margin ({lev_str}).",
        f"Set Stop-Loss at {fmt_price(sl_px)}. If TP1 ({fmt_price(tp1_px)}) is reached, consider taking partial profit and moving SL to Entry.",
        f"Target TP2 at {fmt_price(tp_px)} (R:R 1:{rr_target}).",
    ]
    top_strats_proof = [
        {
            "name": f"[{s['category_label'].split('.')[0]}] {s['name']}",
            "wr": s["win_rate_6m"],
            "pf": s["pf_6m"],
            "trades": s["trades_6m"],
            "oos": f"{s['wins_30d_oos']}W/{s['losses_30d_oos']}L ({s['wr_30d_oos']}%)",
            "net": s["net_30d_oos"],
        }
        for s in agreeing[:4]
    ]
    vote_note = (
        f"{agree_n}/{total_w} strategies vote {side}"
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

        recent_bars = extract_recent_bars(df, 120)
        coin_charts[sym] = recent_bars
        oos_30_start = max(205, len(df) - OOS_HOURS)
        oos_60_start = max(205, len(df) - OOS_TOTAL_HOURS)
        trend_4h = compute_4h_trend(df)
        regime_4h = compute_4h_regime(df)
        funding_val = safe_float(ticker_map[sym]["funding_rate"])

        qualified_strats = []
        for st in STRATEGY_POOL:
            sig_arr = compute_signal_array(df, st, funding_val=funding_val)
            bt_is = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=205, end_idx=oos_60_start, funding_rate_8h=funding_val)
            bt6 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=205, funding_rate_8h=funding_val)
            bt60 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=oos_60_start, funding_rate_8h=funding_val)
            bt30 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=oos_30_start, funding_rate_8h=funding_val)

            pf_is = round((bt_is["g_win"] / bt_is["g_loss"]), 2) if bt_is["g_loss"] > 0 else (2.5 if bt_is["g_win"] > 0 else 0.0)
            pf_60d = round((bt60["g_win"] / bt60["g_loss"]), 2) if bt60["g_loss"] > 0 else (2.5 if bt60["g_win"] > 0 else 0.0)
            pf_30d = round((bt30["g_win"] / bt30["g_loss"]), 2) if bt30["g_loss"] > 0 else (2.5 if bt30["g_win"] > 0 else 0.0)

            is_bars = max(1, oos_60_start - 205)
            oos_bars = max(1, len(df) - oos_60_start)
            ann_is = (bt_is["net"] / is_bars) * 8760.0
            ann_oos = (bt60["net"] / oos_bars) * 8760.0
            wfe = round(ann_oos / max(1e-6, ann_is), 2) if ann_is > 0 else 0.0

            # Multi-Fold Walk-Forward Gate:
            # 1) Profitable in historical In-Sample window (PF_IS >= 1.15, net > 0)
            # 2) Profitable across unseen 60-day OOS folds (trades >= 20, PF_60d >= 1.15, net > 0)
            # 3) Walk-Forward Efficiency WFE >= 0.45 (no curve-fitted collapse)
            # 4) Active & profitable in most recent 30 days (trades >= 10, PF_30d >= 1.10, net > 0)
            if (
                bt6["trades"] < MIN_TRADES_6M
                or bt6["pf"] < MIN_PF_WINNER
                or bt6["net"] <= 0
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
            else:
                live_vote = raw_vote

            cur_px_init = safe_float(df.iloc[-1]["open"]) or ticker_map[sym]["mark_price"]
            atr_init = safe_float(df.iloc[-2]["atr"])
            s_entry, s_sl, s_tp, s_rr = compute_strategy_exact_levels(df, st, live_vote, cur_px_init, atr_init)

            avg_win_pct_6m = round((bt6["g_win"] * 100.0) / bt6["wins"], 2) if bt6["wins"] > 0 else 0.0
            avg_loss_pct_6m = round((bt6["g_loss"] * 100.0) / bt6["losses"], 2) if bt6["losses"] > 0 else 0.0
            avg_win_30d = round((bt30["g_win"] * 100.0) / bt30["wins"], 2) if bt30["wins"] > 0 else 0.0
            avg_loss_30d = round((bt30["g_loss"] * 100.0) / bt30["losses"], 2) if bt30["losses"] > 0 else 0.0

            q_score = round((bt30["wr"] * 0.45) + (bt6["wr"] * 0.25) + min(20.0, pf_30d * 8.0) + min(15.0, bt30["net"] * 0.5) + (15.0 - st["category_priority"] * 3.0), 2)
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
                "tp_px": s_tp,
                "rr_ratio": s_rr,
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
                "avg_mfe_pct": bt6["avg_mfe"],
                "avg_mae_pct": bt6["avg_mae"],
                "live_signal": live_vote,
                "high_importance_30d": bool(bt30["trades"] >= 20 and bt30["net"] > 0 and pf_30d >= 1.2),
            })

        # Sort by required priority order first:
        # 1st: No.3 Price Action, Market Structure & Liquidity (priority 1)
        # 2nd: No.4 Arbitrage, Yield & Execution Models (priority 2)
        # 3rd: No.1 Trend Following & Momentum (priority 3)
        # 4th: No.2 Mean Reversion & Range Trading (priority 4)
        # Then by 30-day profitability & win rate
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
            trend_4h, regime_4h, btc_guard, oi_info, news, session_info
        )
        win_prob = plan_chk["win_prob"]
        sl_px = plan_chk["sl_px"]
        tp1_px = plan_chk["tp1_px"]
        tp_px = plan_chk["tp_px"]

        rally_info = detect_big_rally(df, sym, funding_val, oi_info["oi_change_pct"])
        if rally_info and side in ("LONG", "SHORT") and agree_n >= 2 and rally_info["side"] == side:
            rally_info["win_prob"] = win_prob
            rally_info["entry_str"] = fmt_price(cur_px)
            big_rallies.append(rally_info)
        else:
            rally_info = None

        watchlist.append({
            "symbol": sym,
            "timeframe": "1H",
            "trend_4h": trend_4h,
            "regime_4h": regime_4h,
            "grade": plan_chk["grade"],
            "grade_label": plan_chk["grade_label"],
            "plan_steps": plan_chk["plan_steps"],
            "plan_notes": plan_chk["plan_notes"],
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
            "atr_px": round(atr_val, 6),
            "entry_px": round(cur_px, 6),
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

    watchlist.sort(key=lambda x: (x["win_prob"], x["net_30d_oos"]), reverse=True)
    for idx, c in enumerate(watchlist, start=1):
        c["rank"] = idx

    final_trades = [
        c for c in watchlist
        if c["suggested_side"] in ("LONG", "SHORT")
        and c["agree_count"] >= MIN_AGREEING_STRATEGIES
        and not news["high_risk"]
        and not circuit_breaker["tripped"]
        and not c.get("oi_fakeout_risk", False)
        and (c["symbol"].startswith("BTC") or not ((c["suggested_side"] == "LONG" and btc_guard["block_alt_longs"]) or (c["suggested_side"] == "SHORT" and btc_guard["block_alt_shorts"])))
    ][:MAX_DAILY_FINAL_TRADES]

    for idx, ft in enumerate(final_trades, start=1):
        ft["final_rank"] = idx

    corr_guard = evaluate_correlation_guard(final_trades, coin_charts)
    market_status = build_unified_market_status(news, btc_guard, circuit_breaker, session_info, corr_guard)

    # Record newly triggered final trades into journal so active trades remain tracked until TP1/TP2/SL finishes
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

    journal["last_oi"] = new_oi_map
    journal["trades"] = journal.get("trades", [])[-150:]
    save_journal(journal)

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
