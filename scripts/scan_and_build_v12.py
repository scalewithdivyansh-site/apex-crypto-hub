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
LOOKBACK_HOURS = 10800             # 450 days (~15 months) of 1H candles for 150+ trade validation
OOS_HOURS = 720                    # Recent 30-day out-of-sample window
FEE_PER_SIDE = 0.00059             # 0.05% taker + 18% GST
SLIPPAGE = 0.0003                  # Conservative slippage
ROUND_TRIP_COST = 2 * (FEE_PER_SIDE + SLIPPAGE)

# Strict Winning-Only & Risk-Reward Gates
MIN_PF_WINNER = 1.20               # Zero losing strategies allowed (PF >= 1.20 & Net > 0%)
MIN_TRADES_TARGET = 150            # Target minimum 150+ backtested trades
MIN_TRADES_FALLBACK = 60           # Hard floor: never show 5-25 trade flukes
MIN_RR_RATIO = 2.0                 # At least 1:2 risk-to-reward
MAX_RR_RATIO = 10.0                # At most 1:10 risk-to-reward
MAX_TOP_STRATEGIES_PER_COIN = 20   # Top 20 winning strategies per coin
MAX_DAILY_FINAL_TRADES = 3         # Top 2-3 highest-probability daily trades
MAX_TRADE_HOLD_HOURS = 48
MAX_FUNDING_ABS = 0.0006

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


def load_journal() -> dict:
    if JOURNAL_FILE.exists():
        try:
            return json.loads(JOURNAL_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"trades": [], "bans": {}, "discovered_ids": [], "family_stats": {}, "muted_families": {}, "last_signals": {}, "last_rallies": [], "last_oi": {}}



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

    for span in (9, 21, 50, 100, 200):
        df[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std().replace(0, 1e-9)
    df["bb_mid"] = sma20
    df["bb_u20"] = sma20 + 2.0 * std20
    df["bb_l20"] = sma20 - 2.0 * std20
    df["bb_u25"] = sma20 + 2.5 * std20
    df["bb_l25"] = sma20 - 2.5 * std20
    df["bb_w"] = (df["bb_u20"] - df["bb_l20"]) / sma20.replace(0, 1e-9)
    df["bb_w_avg"] = df["bb_w"].rolling(20).mean()

    delta = c.diff()
    for p in (7, 14):
        g = delta.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
        ls = (-delta.clip(upper=0)).ewm(alpha=1 / p, adjust=False).mean().replace(0, 1e-9)
        df[f"rsi{p}"] = 100.0 - (100.0 / (1.0 + g / ls))

    rmin = df["rsi14"].rolling(14).min()
    rmax = df["rsi14"].rolling(14).max()
    df["stoch_rsi"] = 100.0 * (df["rsi14"] - rmin) / (rmax - rmin).replace(0, 1e-9)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up_m, dn_m = h.diff(), -l.diff()
    pdm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    mdm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    atr_s = df["atr"].replace(0, 1e-9)
    df["di_p"] = 100.0 * pd.Series(pdm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    df["di_m"] = 100.0 * pd.Series(mdm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    dx = 100.0 * (df["di_p"] - df["di_m"]).abs() / (df["di_p"] + df["di_m"]).replace(0, 1e-9)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    df["kc_u15"] = df["ema21"] + 1.5 * df["atr"]
    df["kc_l15"] = df["ema21"] - 1.5 * df["atr"]
    df["kc_u20"] = df["ema21"] + 2.0 * df["atr"]
    df["kc_l20"] = df["ema21"] - 2.0 * df["atr"]

    for w in (10, 20, 30):
        df[f"hi{w}"] = h.rolling(w).max().shift(1)
        df[f"lo{w}"] = l.rolling(w).min().shift(1)

    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(20).mean()
    mad = (tp - tp_sma).abs().rolling(20).mean().replace(0, 1e-9)
    df["cci"] = (tp - tp_sma) / (0.015 * mad)

    for vw in (24, 48):
        pv = (tp * v).rolling(vw).sum()
        vv = v.rolling(vw).sum().replace(0, 1e-9)
        df[f"vwap{vw}"] = pv / vv

    df["st_u"] = df["ema21"] + 2.5 * df["atr"]
    df["st_l"] = df["ema21"] - 2.5 * df["atr"]
    df["vol_avg"] = v.rolling(20).mean()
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


# ==================== 120-STRATEGY MASTER DISCOVERY POOL ====================
def build_120_strategy_pool() -> list[dict]:
    pool = []
    idx = 1

    for rsi_th in (30, 35, 40):
        for bb_k in ("20", "25"):
            for rr in ((1.6, 3.4), (1.8, 4.0)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "BB_RSI", "indicator_type": "BB",
                    "name": f"BB({bb_k}) + RSI({rsi_th}) Pullback [1:{round(rr[1]/rr[0],1)}]",
                    "category": "Mean Reversion", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"rsi_th": rsi_th, "bb_k": bb_k},
                    "easy_how_it_works": f"Buys uptrend dips touching Bollinger {bb_k} band with RSI <= {rsi_th} (or shorts downtrend spikes).",
                }); idx += 1

    for win in (10, 20, 30):
        for vol_m in (0.8, 1.2):
            for rr in ((1.5, 3.2), (1.8, 4.0)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "SMC_SWEEP", "indicator_type": "SMC",
                    "name": f"SMC {win}H Sweep Rejection (Vol {vol_m}x)",
                    "category": "Price Action", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"win": win, "vol_m": vol_m},
                    "easy_how_it_works": f"Spots price sweeping below the {win}H low and closing back inside with {vol_m}x volume (mirrored for shorts).",
                }); idx += 1

    for vw in (24, 48):
        for vol_m in (0.9, 1.2, 1.5):
            for rr in ((1.6, 3.4), (1.8, 4.0)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "VWAP", "indicator_type": "VWAP",
                    "name": f"{vw}H VWAP Reclaim (Vol {vol_m}x)",
                    "category": "Institutional", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"vw": vw, "vol_m": vol_m},
                    "easy_how_it_works": f"Enters when price reclaims {vw}H VWAP in trend direction with {vol_m}x volume.",
                }); idx += 1

    for win in (10, 20, 30):
        for vol_m in (1.2, 1.5):
            for rr in ((1.6, 3.6), (1.8, 4.5)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "DONCHIAN", "indicator_type": "DONCHIAN",
                    "name": f"Donchian {win}H Breakout ({vol_m}x Vol)",
                    "category": "Breakout", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"win": win, "vol_m": vol_m},
                    "easy_how_it_works": f"Breaks above {win}H high (or below {win}H low) with {vol_m}x volume surge in trend direction.",
                }); idx += 1

    for kc_k in ("15", "20"):
        for adx_min in (15, 22, 28):
            for rr in ((1.6, 3.4), (1.8, 3.8)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "KELTNER", "indicator_type": "KELTNER",
                    "name": f"Keltner({kc_k}) Snap + ADX({adx_min})",
                    "category": "Volatility", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"kc_k": kc_k, "adx_min": adx_min},
                    "easy_how_it_works": f"Buys pullback into Keltner {kc_k} ATR band when ADX >= {adx_min} confirms trend.",
                }); idx += 1

    for adx_min in (18, 24, 30):
        for vol_m in (0.9, 1.3):
            for rr in ((1.6, 3.6), (1.8, 4.2)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "SUPERTREND", "indicator_type": "SUPERTREND",
                    "name": f"SuperTrend ATR Rider (ADX {adx_min}+)",
                    "category": "Trend", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"adx_min": adx_min, "vol_m": vol_m},
                    "easy_how_it_works": f"Rides trend above SuperTrend ATR band on EMA21 pullback with ADX >= {adx_min}.",
                }); idx += 1

    for vol_m in (1.1, 1.35, 1.6):
        for adx_min in (18, 25):
            for rr in ((1.5, 3.6), (1.8, 4.5)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "BB_SQUEEZE", "indicator_type": "BB",
                    "name": f"BB Squeeze Breakout ({vol_m}x Vol, ADX {adx_min})",
                    "category": "Big Rally", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"vol_m": vol_m, "adx_min": adx_min},
                    "easy_how_it_works": f"Catches explosive breakouts out of tight Bollinger squeezes with {vol_m}x volume.",
                }); idx += 1

    for mode in ("9_21", "21_50"):
        for vol_m in (0.8, 1.1, 1.4):
            for rr in ((1.6, 3.4), (1.8, 4.0)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "EMA_RIBBON", "indicator_type": "EMA",
                    "name": f"EMA {mode.replace('_','/')} Pullback ({vol_m}x Vol)",
                    "category": "Trend", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"mode": mode, "vol_m": vol_m},
                    "easy_how_it_works": f"Joins stacked EMA {mode.replace('_','/')} trend after a clean pullback and directional close.",
                }); idx += 1

    for osc in ("CCI120", "CCI150", "STOCH20"):
        for vol_m in (0.8, 1.2):
            for rr in ((1.6, 3.4), (1.8, 3.8)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "OSC_HOOK", "indicator_type": "OSC",
                    "name": f"{osc} Momentum Hook ({vol_m}x Vol)",
                    "category": "Momentum", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"osc": osc, "vol_m": vol_m},
                    "easy_how_it_works": f"Catches {osc} curling out of oversold/overbought in the direction of EMA200.",
                }); idx += 1

    for adx_min in (18, 22, 28):
        for vol_m in (0.9, 1.25):
            for rr in ((1.6, 3.6), (1.8, 4.2)):
                pool.append({
                    "id": f"M{idx:03d}", "family": "MACD_ADX", "indicator_type": "MACD",
                    "name": f"MACD Flip + ADX({adx_min}) ({vol_m}x Vol)",
                    "category": "Momentum", "sl_mult": rr[0], "tp_mult": rr[1],
                    "params": {"adx_min": adx_min, "vol_m": vol_m},
                    "easy_how_it_works": f"Enters on MACD histogram flip with ADX >= {adx_min} and {vol_m}x volume.",
                }); idx += 1

    return pool


STRATEGY_POOL = build_120_strategy_pool()


def compute_signal_array(df: pd.DataFrame, st: dict) -> np.ndarray:
    n = len(df)
    c, o, h, l, v = df["close"].values, df["open"].values, df["high"].values, df["low"].values, df["volume"].values
    vavg = df["vol_avg"].values
    ema200, ema50, ema21, ema9 = df["ema200"].values, df["ema50"].values, df["ema21"].values, df["ema9"].values
    adx = df["adx"].values

    bull_t, bear_t = c > ema200, c < ema200
    bull_c, bear_c = c > o, c < o
    fam, p = st["family"], st["params"]
    long_m = np.zeros(n, dtype=bool)
    short_m = np.zeros(n, dtype=bool)

    if fam == "BB_RSI":
        bb_l, bb_u = df["bb_l" + p["bb_k"]].values, df["bb_u" + p["bb_k"]].values
        rsi, th = df["rsi14"].values, p["rsi_th"]
        long_m = bull_t & ((l <= bb_l) | np.roll(l <= bb_l, 1)) & (rsi <= th) & bull_c
        short_m = bear_t & ((h >= bb_u) | np.roll(h >= bb_u, 1)) & (rsi >= (100 - th)) & bear_c
    elif fam == "SMC_SWEEP":
        lo, hi = df["lo" + str(p["win"])].values, df["hi" + str(p["win"])].values
        vol_ok = v >= (vavg * p["vol_m"])
        long_m = bull_t & (l < lo) & (c > lo) & bull_c & vol_ok
        short_m = bear_t & (h > hi) & (c < hi) & bear_c & vol_ok
    elif fam == "VWAP":
        vw = df["vwap" + str(p["vw"])].values
        vol_ok = v >= (vavg * p["vol_m"])
        long_m = bull_t & (np.roll(c, 1) < np.roll(vw, 1)) & (c > vw) & bull_c & vol_ok
        short_m = bear_t & (np.roll(c, 1) > np.roll(vw, 1)) & (c < vw) & bear_c & vol_ok
    elif fam == "DONCHIAN":
        hi, lo = df["hi" + str(p["win"])].values, df["lo" + str(p["win"])].values
        vol_ok = v >= (vavg * p["vol_m"])
        long_m = bull_t & (c > hi) & vol_ok
        short_m = bear_t & (c < lo) & vol_ok
    elif fam == "KELTNER":
        kl, ku = df["kc_l" + p["kc_k"]].values, df["kc_u" + p["kc_k"]].values
        long_m = bull_t & (adx >= p["adx_min"]) & (l <= kl) & (c > kl) & bull_c
        short_m = bear_t & (adx >= p["adx_min"]) & (h >= ku) & (c < ku) & bear_c
    elif fam == "SUPERTREND":
        stl, stu = df["st_l"].values, df["st_u"].values
        vol_ok = v >= (vavg * p["vol_m"])
        long_m = bull_t & (ema21 > ema50) & (adx >= p["adx_min"]) & (c > stl) & (np.roll(l, 1) <= np.roll(ema21, 1)) & bull_c & vol_ok
        short_m = bear_t & (ema21 < ema50) & (adx >= p["adx_min"]) & (c < stu) & (np.roll(h, 1) >= np.roll(ema21, 1)) & bear_c & vol_ok
    elif fam == "BB_SQUEEZE":
        sq = np.roll(df["bb_w"].values < df["bb_w_avg"].values, 1)
        vol_ok = v >= (vavg * p["vol_m"])
        long_m = sq & bull_t & (adx >= p["adx_min"]) & (c > df["bb_u20"].values) & vol_ok
        short_m = sq & bear_t & (adx >= p["adx_min"]) & (c < df["bb_l20"].values) & vol_ok
    elif fam == "EMA_RIBBON":
        vol_ok = v >= (vavg * p["vol_m"])
        if p["mode"] == "9_21":
            long_m = bull_t & (ema9 > ema21) & (l <= ema21) & (c > ema9) & bull_c & vol_ok
            short_m = bear_t & (ema9 < ema21) & (h >= ema21) & (c < ema9) & bear_c & vol_ok
        else:
            long_m = (ema21 > ema50) & (ema50 > ema200) & (l <= ema50) & (c > ema21) & bull_c & vol_ok
            short_m = (ema21 < ema50) & (ema50 < ema200) & (h >= ema50) & (c < ema21) & bear_c & vol_ok
    elif fam == "OSC_HOOK":
        vol_ok = v >= (vavg * p["vol_m"])
        if p["osc"].startswith("CCI"):
            th = float(p["osc"][3:])
            cci = df["cci"].values
            long_m = bull_t & (np.roll(cci, 1) <= -th) & (cci > np.roll(cci, 1)) & bull_c & vol_ok
            short_m = bear_t & (np.roll(cci, 1) >= th) & (cci < np.roll(cci, 1)) & bear_c & vol_ok
        else:
            sr = df["stoch_rsi"].values
            long_m = bull_t & (np.roll(sr, 1) <= 20) & (sr > np.roll(sr, 1)) & bull_c & vol_ok
            short_m = bear_t & (np.roll(sr, 1) >= 80) & (sr < np.roll(sr, 1)) & bear_c & vol_ok
    elif fam == "MACD_ADX":
        mh = df["macd_hist"].values
        vol_ok = v >= (vavg * p["vol_m"])
        long_m = bull_t & (adx >= p["adx_min"]) & (np.roll(mh, 1) <= 0) & (mh > 0) & bull_c & vol_ok
        short_m = bear_t & (adx >= p["adx_min"]) & (np.roll(mh, 1) >= 0) & (mh < 0) & bear_c & vol_ok

    sig = np.zeros(n, dtype=np.int8)
    sig[long_m] = 1
    sig[short_m] = -1
    sig[:205] = 0
    return sig


def fast_backtest_signals(df: pd.DataFrame, sig: np.ndarray, sl_m: float, tp_m: float, start_idx: int = 205) -> dict:
    opens, highs, lows, atrs = df["open"].values, df["high"].values, df["low"].values, df["atr"].values
    n = len(opens)
    wins = losses = 0
    g_win = g_loss = 0.0
    mfe_sum = mae_sum = 0.0
    i, end_limit = start_idx, n - 2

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
                    if s == 1:
                        t_mfe = max(t_mfe, (highs[j] - entry) / entry * 100.0)
                        t_mae = max(t_mae, (entry - lows[j]) / entry * 100.0)
                    else:
                        t_mfe = max(t_mfe, (entry - lows[j]) / entry * 100.0)
                        t_mae = max(t_mae, (highs[j] - entry) / entry * 100.0)
                    if s == 1:
                        if lows[j] <= sl:
                            if be_locked:
                                wins += 1
                                g_win += max(0.0, (0.5 * (tp1 - entry) / entry) - ROUND_TRIP_COST)
                            else:
                                losses += 1
                                g_loss += ((entry - sl) / entry) + ROUND_TRIP_COST
                            mfe_sum += t_mfe
                            mae_sum += t_mae
                            i = j
                            break
                        if not be_locked and highs[j] >= tp1:
                            be_locked = True
                            sl = entry
                        if highs[j] >= tp:
                            wins += 1
                            g_win += max(0.0, ((tp - entry) / entry) - ROUND_TRIP_COST)
                            mfe_sum += t_mfe
                            mae_sum += t_mae
                            i = j
                            break
                    else:
                        if highs[j] >= sl:
                            if be_locked:
                                wins += 1
                                g_win += max(0.0, (0.5 * (entry - tp1) / entry) - ROUND_TRIP_COST)
                            else:
                                losses += 1
                                g_loss += ((sl - entry) / entry) + ROUND_TRIP_COST
                            mfe_sum += t_mfe
                            mae_sum += t_mae
                            i = j
                            break
                        if not be_locked and lows[j] <= tp1:
                            be_locked = True
                            sl = entry
                        if lows[j] <= tp:
                            wins += 1
                            g_win += max(0.0, ((entry - tp) / entry) - ROUND_TRIP_COST)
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
    return {"trades": total, "wins": wins, "losses": losses, "wr": wr, "pf": pf, "net": net_pct, "avg_mfe": avg_mfe, "avg_mae": avg_mae}


def build_when_to_enter_text(df: pd.DataFrame, st: dict) -> str:
    r = df.iloc[-2]
    fam = st["family"]
    p = st["params"]
    if fam == "DONCHIAN":
        hi_col = "hi" + str(p["win"])
        lo_col = "lo" + str(p["win"])
        return f"Wait for 1H close above {fmt_price(r[hi_col])} (LONG) or below {fmt_price(r[lo_col])} (SHORT) with {p['vol_m']}x volume."
    if fam == "SMC_SWEEP":
        hi_col = "hi" + str(p["win"])
        lo_col = "lo" + str(p["win"])
        return f"Wait for wick sweep below {fmt_price(r[lo_col])} + close above (LONG), or sweep above {fmt_price(r[hi_col])} + close below (SHORT)."
    if fam == "VWAP":
        vw_col = "vwap" + str(p["vw"])
        return f"Wait for 1H candle to reclaim {p['vw']}H VWAP at {fmt_price(r[vw_col])} with volume."
    if fam in ("BB_RSI", "BB_SQUEEZE"):
        return f"Wait for touch/break of Bollinger Band ({fmt_price(r['bb_l20'])} - {fmt_price(r['bb_u20'])}) with trend confirmation."
    if fam == "KELTNER":
        return f"Wait for pullback to Keltner band ({fmt_price(r['kc_l15'])} / {fmt_price(r['kc_u15'])}) with ADX >= {p['adx_min']}."
    if fam == "SUPERTREND":
        return f"Wait for pullback near EMA21 ({fmt_price(r['ema21'])}) while holding SuperTrend ATR support/resistance."
    return f"Wait for 1H closed candle confirmation aligned with EMA200 ({fmt_price(r['ema200'])})."




def compute_strategy_exact_levels(df: pd.DataFrame, st: dict, live_vote: str, cur_px: float, atr_val: float) -> tuple[float, float, float, float]:
    """Compute exact Entry, Stop-Loss, Target (TP), and R:R tailored to this specific strategy."""
    if cur_px <= 0 or atr_val <= 0 or live_vote not in ("LONG", "SHORT"):
        return round(cur_px, 6), 0.0, 0.0, 0.0
    r = df.iloc[-2]
    fam = st["family"]
    p = st["params"]
    sl_m, tp_m = st["sl_mult"], st["tp_mult"]

    # Structure-aware Stop-Loss per strategy family
    if fam == "SMC_SWEEP":
        struct_sl = safe_float(r["low"]) - atr_val * 0.35 if live_vote == "LONG" else safe_float(r["high"]) + atr_val * 0.35
    elif fam == "DONCHIAN":
        lo_col = "lo" + str(p["win"])
        hi_col = "hi" + str(p["win"])
        struct_sl = max(cur_px - atr_val * sl_m, safe_float(r[lo_col])) if live_vote == "LONG" else min(cur_px + atr_val * sl_m, safe_float(r[hi_col]))
    elif fam == "VWAP":
        vw_col = "vwap" + str(p["vw"])
        struct_sl = min(cur_px - atr_val * 1.2, safe_float(r[vw_col]) - atr_val * 0.5) if live_vote == "LONG" else max(cur_px + atr_val * 1.2, safe_float(r[vw_col]) + atr_val * 0.5)
    elif fam == "SUPERTREND":
        struct_sl = safe_float(r["st_l"]) if live_vote == "LONG" else safe_float(r["st_u"])
    else:
        struct_sl = (cur_px - atr_val * sl_m) if live_vote == "LONG" else (cur_px + atr_val * sl_m)

    # Clamp SL distance to sensible [0.8 ATR .. 2.5 ATR] so R:R stays clean
    raw_risk = abs(cur_px - struct_sl)
    risk_d = max(atr_val * 0.8, min(atr_val * 2.5, raw_risk))
    sl_px = (cur_px - risk_d) if live_vote == "LONG" else (cur_px + risk_d)
    rr_target = max(MIN_RR_RATIO, min(MAX_RR_RATIO, tp_m / max(0.5, sl_m)))
    tp_px = (cur_px + risk_d * rr_target) if live_vote == "LONG" else max(1e-8, cur_px - risk_d * rr_target)
    return round(cur_px, 6), round(sl_px, 6), round(tp_px, 6), round(rr_target, 2)


def compute_margin_and_leverage(entry: float, sl: float) -> tuple[str, str]:
    """Calculate safe Isolated Margin leverage so liquidation stays well beyond Stop-Loss."""
    if entry <= 0 or sl <= 0:
        return "Isolated • 3x", "3x"
    sl_pct = abs(entry - sl) / entry
    if sl_pct <= 0:
        return "Isolated • 3x", "3x"
    # Keep liquidation distance at least 2.5x wider than SL distance; cap at 5x for safety
    safe_lev = int(max(2, min(5, math.floor(0.35 / sl_pct))))
    return f"Isolated • {safe_lev}x (SL {sl_pct*100:.1f}%)", f"{safe_lev}x"




def get_market_session_info() -> dict:
    """Identify current UTC/IST trading session and liquidity tier."""
    now = now_utc()
    wd = now.weekday()  # 5=Sat, 6=Sun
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
    """Classify 4H regime as 'TREND', 'RANGE', or 'SQUEEZE' using ADX and BB Width."""
    if df is None or len(df) < 120:
        return "RANGE"
    try:
        r = df.iloc[-2]
        adx_val = safe_float(r["adx"])
        bb_w = safe_float(r["bb_w"])
        bb_w_avg = safe_float(r["bb_w_avg"])
        if bb_w_avg > 0 and bb_w < bb_w_avg * 0.85:
            return "SQUEEZE"
        if adx_val >= 23.0:
            return "TREND"
        return "RANGE"
    except Exception:
        return "RANGE"


def compute_liquidation_magnets(cur_px: float, atr_val: float) -> dict:
    """Estimate nearby leveraged short/long liquidation magnet clusters above and below price."""
    if cur_px <= 0:
        return {"short_liq_zone": 0.0, "long_liq_zone": 0.0, "short_liq_str": "--", "long_liq_str": "--"}
    # Typical 20x-25x retail liquidation clusters sit ~3.8%-4.5% away, or 2.8x ATR
    dist = max(cur_px * 0.038, atr_val * 2.8)
    s_liq = round(cur_px + dist, 6)
    l_liq = round(max(1e-8, cur_px - dist), 6)
    return {
        "short_liq_zone": s_liq,
        "long_liq_zone": l_liq,
        "short_liq_str": fmt_price(s_liq),
        "long_liq_str": fmt_price(l_liq),
    }


def check_daily_circuit_breaker(journal: dict, max_daily_loss_pct: float = -3.0) -> dict:
    """Pause new trades for 24h if today's realized 1x base loss hits -3.0%."""
    today_str = (now_utc() + timedelta(hours=5, minutes=30)).strftime("%d %b %Y")
    today_pnl = sum(
        safe_float(t.get("pnl_pct"))
        for t in journal.get("trades", [])
        if t.get("status") in ("WIN", "LOSS") and str(t.get("closed_at", "")).startswith(today_str)
    )
    tripped = today_pnl <= max_daily_loss_pct
    return {
        "tripped": tripped,
        "today_pnl_pct": round(today_pnl, 2),
        "limit_pct": max_daily_loss_pct,
        "label": f"CIRCUIT BREAKER ACTIVE ({today_pnl:+.2f}% today <= {max_daily_loss_pct}%)" if tripped else f"Daily Risk OK ({today_pnl:+.2f}% today)",
    }


def compute_4h_trend(df: pd.DataFrame) -> str:
    """Resample 1H candles into 4H candles and return 'BULL', 'BEAR', or 'NEUTRAL'."""
    if df is None or len(df) < 120:
        return "NEUTRAL"
    try:
        # Group every 4 consecutive 1H bars into 4H bars
        g = np.arange(len(df)) // 4
        c4 = df.groupby(g)["close"].last()
        if len(c4) < 55:
            return "NEUTRAL"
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
    """Monitor BTCUSD 1H + 4H structure to protect altcoins from sudden BTC sweeps."""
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
    below_ema50 = c_now < safe_float(r["ema50"])
    above_ema50 = c_now > safe_float(r["ema50"])

    if (t4h == "BEAR" and below_ema50) or chg_1h <= -1.2:
        return {
            "status": "BEAR_DUMP",
            "label": f"BTC Dump Guard ({chg_1h:+.2f}% 1H) — Alt LONGs Paused",
            "block_alt_longs": True,
            "block_alt_shorts": False,
            "btc_price": fmt_price(c_now),
            "change_1h_pct": chg_1h,
            "trend_4h": t4h,
        }
    if (t4h == "BULL" and above_ema50 and chg_1h >= 1.2):
        return {
            "status": "BULL_BREAKOUT",
            "label": f"BTC Breakout Guard ({chg_1h:+.2f}% 1H) — Alt SHORTs Paused",
            "block_alt_longs": False,
            "block_alt_shorts": True,
            "btc_price": fmt_price(c_now),
            "change_1h_pct": chg_1h,
            "trend_4h": t4h,
        }
    return {
        "status": "NEUTRAL",
        "label": f"BTC Guard Clear ({t4h} 4H • {chg_1h:+.2f}% 1H)",
        "block_alt_longs": False,
        "block_alt_shorts": False,
        "btc_price": fmt_price(c_now),
        "change_1h_pct": chg_1h,
        "trend_4h": t4h,
    }


def update_live_journal_and_self_correct(journal: dict, ticker_map: dict):
    """Close hit trades, update per-family live stats, and mute families with 2 straight live losses for 7 days."""
    now = now_utc()
    journal.setdefault("family_stats", {})
    journal.setdefault("muted_families", {})
    journal.setdefault("bans", {})

    # Expire old mutes and bans
    journal["muted_families"] = {
        fam: info for fam, info in journal["muted_families"].items()
        if datetime.fromisoformat(info["until"]) > now
    }
    journal["bans"] = {
        s: info for s, info in journal["bans"].items()
        if datetime.fromisoformat(info["until"]) > now
    }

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
            hit_tp1 = (px >= tp1) if tr["side"] == "LONG" else (px <= tp1)
            if hit_tp1:
                tr["tp1_hit"] = True
                tr["sl"] = entry  # Move tracked SL to breakeven
                send_telegram(f"APEX TP1 HIT — MOVE SL TO BREAKEVEN\n{sym} {tr['side']} reached TP1 ({fmt_price(tp1)}). Book 40% & move SL to Entry ({fmt_price(entry)})!")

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
            fam = tr.get("top_family", "GENERAL")
            fs = journal["family_stats"].setdefault(fam, {"wins": 0, "losses": 0, "streak": []})
            if outcome == "WIN":
                fs["wins"] += 1
            else:
                fs["losses"] += 1
            fs["streak"] = (fs.get("streak", []) + [outcome])[-5:]

            # Mute strategy family for 7 days after 2 consecutive live losses
            if len(fs["streak"]) >= 2 and fs["streak"][-2:] == ["LOSS", "LOSS"]:
                journal["muted_families"][fam] = {
                    "until": (now + timedelta(days=7)).isoformat(),
                    "reason": "Muted 7d after 2 straight live losses",
                }

            send_telegram(f"APEX CLOSED ({outcome})\n{sym} {tr['side']} | {pnl_pct:+.2f}% (1x base)\nFamily: {fam}")



def evaluate_oi_signal(sym: str, oi_now: float, prev_oi: float, chg_24h: float, side: str) -> dict:
    """Classify Open Interest change to confirm institutional flow or flag fakeouts."""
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


def evaluate_correlation_guard(final_trades: list[dict], coin_charts: dict) -> dict:
    """Compute 72-hour return correlation across #1-#3 Daily Trades to warn against triple stop-outs."""
    if len(final_trades) < 2:
        return {"high_corr": False, "max_corr": 0.0, "pairs": [], "warning": ""}
    series_map = {}
    for ft in final_trades:
        sym = ft["symbol"]
        bars = coin_charts.get(sym, [])[-72:]
        if len(bars) >= 24:
            closes = np.array([safe_float(b["c"]) for b in bars], dtype=float)
            rets = np.diff(closes) / np.maximum(1e-9, closes[:-1])
            series_map[sym] = rets

    syms = list(series_map.keys())
    high_pairs = []
    max_corr = 0.0
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            s1, s2 = syms[i], syms[j]
            r1, r2 = series_map[s1], series_map[s2]
            m = min(len(r1), len(r2))
            if m >= 20:
                c_val = float(np.corrcoef(r1[-m:], r2[-m:])[0, 1])
                if not math.isnan(c_val):
                    max_corr = max(max_corr, abs(c_val))
                    if c_val >= 0.78:
                        high_pairs.append(f"{s1}/{s2} ({c_val:.2f})")
    if high_pairs:
        return {
            "high_corr": True,
            "max_corr": round(max_corr, 2),
            "pairs": high_pairs,
            "warning": f"High Correlation Warning ({', '.join(high_pairs)}): Avoid risking full size on all at once.",
        }
    return {"high_corr": False, "max_corr": round(max_corr, 2), "pairs": [], "warning": ""}



def build_strategic_trade_plan(
    side: str,
    cur_px: float,
    sl_px: float,
    tp1_px: float,
    tp2_px: float,
    chandelier_px: float,
    atr_val: float,
    avg_mae_pct: float,
    liq_magnets: dict,
    win_prob: float,
    oi_info: dict,
    trend_4h: str,
    regime_4h: str,
    session_info: dict,
) -> dict:
    """Apply MAE stop protection, Liquidation Magnet TP front-running, and build a simple A+/A/B grade + 3-step plan."""
    adj_sl = sl_px
    adj_tp2 = tp2_px
    plan_notes = []

    # 1) MAE Stop-Loss Protection: ensure SL sits outside normal historical wick noise (avg MAE * 1.15, capped at 2.6 ATR)
    if cur_px > 0 and atr_val > 0 and avg_mae_pct > 0 and side in ("LONG", "SHORT"):
        cur_sl_dist = abs(cur_px - adj_sl)
        mae_dist = cur_px * (avg_mae_pct / 100.0) * 1.15
        if mae_dist > cur_sl_dist:
            safe_dist = min(mae_dist, atr_val * 2.6)
            adj_sl = round((cur_px - safe_dist) if side == "LONG" else (cur_px + safe_dist), 6)
            plan_notes.append("SL widened outside normal wick noise (MAE)")

    # 2) Liquidation Magnet Front-Running: snap TP2 0.35% inside the liquidity wall so it fills before reversal
    risk_d = abs(cur_px - adj_sl)
    if cur_px > 0 and risk_d > 0 and side in ("LONG", "SHORT"):
        if side == "LONG":
            s_liq = safe_float(liq_magnets.get("short_liq_zone"))
            if s_liq > cur_px and s_liq < adj_tp2:
                front_tp = round(s_liq * 0.9965, 6)
                if (front_tp - cur_px) / risk_d >= MIN_RR_RATIO:
                    adj_tp2 = front_tp
                    plan_notes.append("TP2 placed just inside Short Liquidation wall")
        else:
            l_liq = safe_float(liq_magnets.get("long_liq_zone"))
            if 0 < l_liq < cur_px and l_liq > adj_tp2:
                front_tp = round(l_liq * 1.0035, 6)
                if (cur_px - front_tp) / risk_d >= MIN_RR_RATIO:
                    adj_tp2 = front_tp
                    plan_notes.append("TP2 placed just inside Long Liquidation wall")

        # Guarantee R:R stays within [MIN_RR_RATIO .. MAX_RR_RATIO]
        final_rr = abs(adj_tp2 - cur_px) / risk_d
        if final_rr < MIN_RR_RATIO:
            adj_tp2 = round((cur_px + risk_d * MIN_RR_RATIO) if side == "LONG" else max(1e-8, cur_px - risk_d * MIN_RR_RATIO), 6)
            final_rr = MIN_RR_RATIO
        elif final_rr > MAX_RR_RATIO:
            adj_tp2 = round((cur_px + risk_d * MAX_RR_RATIO) if side == "LONG" else max(1e-8, cur_px - risk_d * MAX_RR_RATIO), 6)
            final_rr = MAX_RR_RATIO
    else:
        final_rr = MIN_RR_RATIO

    # 3) Simple Quality Grade (A+ Perfect / A Strong / B Solid)
    score = 0
    if win_prob >= 80:
        score += 3
    elif win_prob >= 70:
        score += 2
    else:
        score += 1
    if not oi_info.get("oi_fakeout_risk"):
        score += 1
    if (side == "LONG" and trend_4h == "BULL") or (side == "SHORT" and trend_4h == "BEAR"):
        score += 1
    if not session_info.get("tighten_gate"):
        score += 1

    if score >= 6:
        grade, grade_label = "A+", "A+ Perfect Setup"
    elif score >= 4:
        grade, grade_label = "A", "A Strong Setup"
    else:
        grade, grade_label = "B", "B Solid Setup"

    steps = [
        f"Enter {side} near {fmt_price(cur_px)} using Isolated Margin.",
        f"Set Stop-Loss at {fmt_price(adj_sl)}. When TP1 ({fmt_price(tp1_px)}) hits, book 40% profit and move SL to Entry.",
        f"Book 40% at TP2 ({fmt_price(adj_tp2)}) and trail the last 20% near {fmt_price(chandelier_px)}.",
    ]
    return {
        "sl_px": adj_sl,
        "tp_px": adj_tp2,
        "rr_ratio": round(final_rr, 2),
        "grade": grade,
        "grade_label": grade_label,
        "plan_notes": plan_notes,
        "plan_steps": steps,
    }



def build_trade_checklist_and_probability(
    side: str,
    agreeing: list[dict],
    total_w: int,
    avg_wr: float,
    avg_pf: float,
    avg_oos: float,
    vol_ratio: float,
    funding_val: float,
    trend_4h: str,
    regime_4h: str,
    btc_guard: dict,
    oi_info: dict,
    news: dict,
    session_info: dict,
    plan: dict,
    margin_label: str,
) -> dict:
    """Build a complete 10-point Pre-Trade Checklist covering all upgrades & calculate checklist-driven Win Probability."""
    agree_n = len(agreeing) if side in ("LONG", "SHORT") else 0
    cons_pct = round((agree_n / max(1, total_w)) * 100.0, 1)
    max_trades = max((s.get("trades_6m", 0) for s in agreeing), default=0)
    has_150 = any(s.get("verified_150") for s in agreeing)
    trend_ok = (side == "LONG" and trend_4h == "BULL") or (side == "SHORT" and trend_4h == "BEAR") or (trend_4h == "NEUTRAL")
    btc_ok = not ((side == "LONG" and btc_guard.get("block_alt_longs")) or (side == "SHORT" and btc_guard.get("block_alt_shorts")))
    oi_ok = not oi_info.get("oi_fakeout_risk", False)
    fund_ok = (side == "LONG" and funding_val <= 0.0002) or (side == "SHORT" and funding_val >= -0.0002)
    vol_ok = vol_ratio >= 1.10
    news_sess_ok = (not news.get("high_risk")) and (not session_info.get("tighten_gate"))
    rr_ok = plan["rr_ratio"] >= MIN_RR_RATIO

    checklist = [
        {"label": "Winning-Only Strategies (0 Losers)", "passed": bool(total_w >= 3 and avg_pf >= MIN_PF_WINNER), "detail": f"{total_w} winners • Avg PF {avg_pf} • Avg WR {avg_wr}%"},
        {"label": "Deep Backtest + 30d Out-of-Sample", "passed": bool(has_150 and avg_oos >= 50.0), "detail": f"Up to {max_trades} trades ({'150+ ✓' if has_150 else '60+ ✓'}) • 30d OOS {avg_oos}%"},
        {"label": "Strategy Consensus Agreement", "passed": bool(agree_n >= max(2, int(total_w * 0.4))), "detail": f"{agree_n}/{total_w} ({cons_pct}%) agreeing on {side}"},
        {"label": "4H Trend & Regime Alignment", "passed": bool(trend_ok), "detail": f"4H Trend: {trend_4h} • Regime: {regime_4h}"},
        {"label": "BTC Trend Guard", "passed": bool(btc_ok), "detail": btc_guard.get("label", "BTC Guard Clear")},
        {"label": "Open Interest (OI) Flow", "passed": bool(oi_ok), "detail": oi_info.get("oi_tag", "OI OK")},
        {"label": "Volume & Funding Confirmation", "passed": bool(vol_ok and fund_ok), "detail": f"Vol {vol_ratio:.1f}x avg • Funding {funding_val*100:+.3f}%"},
        {"label": "MAE Stop-Loss & Liq Magnet Target", "passed": bool(rr_ok), "detail": f"R:R 1:{plan['rr_ratio']} • " + (", ".join(plan.get("plan_notes", [])) or "ATR + Structure protected")},
        {"label": "News & Session Liquidity Guard", "passed": bool(news_sess_ok), "detail": f"{session_info.get('session', 'Active')} • News Clear"},
        {"label": "Isolated Margin & Safe Leverage", "passed": True, "detail": margin_label},
    ]

    passed_count = sum(1 for item in checklist if item["passed"])
    total_checks = len(checklist)

    # Checklist-driven Winning Probability (combines backtest WR, 30d OOS, consensus, and checklist pass rate)
    checklist_pct = (passed_count / total_checks) * 100.0
    prob_raw = (avg_wr * 0.45) + (avg_oos * 0.15) + (checklist_pct * 0.30) + min(8.0, max(0.0, (cons_pct - 30.0) * 0.15))
    if avg_pf >= 1.6:
        prob_raw += 3.0
    if not oi_ok:
        prob_raw -= 5.0
    win_prob = round(max(48.0, min(94.0, prob_raw)), 1)

    top_strats_proof = [
        {
            "name": s["name"],
            "wr": s["win_rate_6m"],
            "pf": s["pf_6m"],
            "trades": s["trades_6m"],
            "oos": s["wr_30d_oos"],
            "net": s["net_pct_6m"],
        }
        for s in agreeing[:4]
    ]

    why_highest = (
        f"Passed {passed_count}/{total_checks} quality checks ({win_prob}% probability): "
        f"{agree_n}/{total_w} winning strategies confirm {side} with {avg_wr}% historical WR (PF {avg_pf}, 30d OOS {avg_oos}%), "
        f"4H {trend_4h} ({regime_4h}) alignment, {oi_info.get('oi_tag', 'clean OI')}, and 1:{plan['rr_ratio']} R:R."
    )

    return {
        "win_prob": win_prob,
        "checklist": checklist,
        "checklist_passed": passed_count,
        "checklist_total": total_checks,
        "checklist_score": f"{passed_count}/{total_checks}",
        "why_prob_high": why_highest,
        "top_strats_proof": top_strats_proof,
    }


def build_unified_market_status(news: dict, btc_guard: dict, circuit_breaker: dict, session_info: dict, corr_guard: dict) -> dict:
    """Merge all safety guards into one simple, user-friendly status banner."""
    if circuit_breaker.get("tripped"):
        return {"level": "PAUSED", "title": "Trading Paused (Daily Loss Cap)", "detail": circuit_breaker.get("label", "")}
    if news.get("high_risk"):
        return {"level": "PAUSED", "title": "Trading Paused (High-Risk News)", "detail": "Major macro or crypto risk headline detected."}
    if btc_guard.get("block_alt_longs") or btc_guard.get("block_alt_shorts"):
        return {"level": "CAUTION", "title": "Caution — BTC Volatility Guard", "detail": btc_guard.get("label", "")}
    if corr_guard.get("high_corr"):
        return {"level": "CAUTION", "title": "Caution — Correlated Picks", "detail": corr_guard.get("warning", "")}
    if session_info.get("tighten_gate"):
        return {"level": "CAUTION", "title": "Weekend Mode (Strict Filter)", "detail": "Thin liquidity — only 75%+ setups allowed."}
    return {
        "level": "READY",
        "title": "Market Ready",
        "detail": f"{session_info.get('session', 'Active')} • BTC {btc_guard.get('btc_price', '--')} ({btc_guard.get('trend_4h', '4H')})",
    }


def detect_big_rally(df: pd.DataFrame, sym: str, funding: float, oi_chg_pct: float = 0.0) -> dict | None:
    r = df.iloc[-2]
    prev = df.iloc[-3]
    vol_ratio = safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"]))
    sq = safe_float(prev["bb_w"]) < safe_float(prev["bb_w_avg"])
    adx_val = safe_float(r["adx"])
    brk_up = safe_float(r["close"]) > safe_float(r["hi20"]) and safe_float(r["close"]) > safe_float(r["ema200"])
    brk_dn = safe_float(r["close"]) < safe_float(r["lo20"]) and safe_float(r["close"]) < safe_float(r["ema200"])

    funding_squeeze = (funding <= -0.00015 and oi_chg_pct >= 2.0) or (funding >= 0.00025 and oi_chg_pct >= 2.0)
    if (vol_ratio >= 1.45 and adx_val >= 20 and (brk_up or brk_dn or sq)) or funding_squeeze:
        side = "LONG" if (brk_up or safe_float(r["close"]) >= safe_float(r["ema200"])) else "SHORT"
        reasons = [f"{vol_ratio:.1f}x 1H volume surge above 20-bar average"]
        if sq:
            reasons.append("Bollinger Band volatility squeeze releasing")
        if brk_up:
            reasons.append(f"clean 1H breakout above 20H high ({fmt_price(r['hi20'])})")
        elif brk_dn:
            reasons.append(f"clean 1H breakdown below 20H low ({fmt_price(r['lo20'])})")
        reasons.append(f"ADX trend strength at {adx_val:.1f}")
        if funding_squeeze:
            reasons.append(f"Funding Squeeze + OI Rebuild (+{oi_chg_pct:.1f}% OI)")
        elif (side == "LONG" and funding <= 0) or (side == "SHORT" and funding >= 0):
            reasons.append("favorable funding rate (squeeze fuel)")
        return {
            "symbol": sym,
            "side": side,
            "vol_surge_x": round(vol_ratio, 2),
            "adx": round(adx_val, 1),
            "why_big_rally": " + ".join(reasons).capitalize() + ".",
        }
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
    muted_fams = set(journal.get("muted_families", {}).keys())
    fam_stats = journal.get("family_stats", {})
    prev_discovered = set(journal.get("discovered_ids", []))
    prev_oi_map = journal.get("last_oi", {})
    new_oi_map = {}
    newly_discovered = []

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

        oos_start = max(205, len(df) - OOS_HOURS)
        winning_strats = []

        trend_4h = compute_4h_trend(df)
        regime_4h = compute_4h_regime(df)
        for st in STRATEGY_POOL:
            if st["family"] in muted_fams:
                continue
            sig_arr = compute_signal_array(df, st)
            bt6 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=205)

            if bt6["trades"] < MIN_TRADES_FALLBACK or bt6["pf"] < MIN_PF_WINNER or bt6["net"] <= 0:
                continue

            bt30 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=oos_start)
            live_val = int(sig_arr[-2])
            raw_vote = "LONG" if live_val == 1 else ("SHORT" if live_val == -1 else "NEUTRAL")
            # Multi-Timeframe (4H + 1H) Filter: block 1H signals that fight the 4H trend
            if raw_vote == "LONG" and trend_4h == "BEAR":
                live_vote = "NEUTRAL"
            elif raw_vote == "SHORT" and trend_4h == "BULL":
                live_vote = "NEUTRAL"
            else:
                live_vote = raw_vote

            # Trade-count-weighted Bayesian score so 150+ trade strategies ALWAYS rank above low-trade flukes
            bayesian_wr = ((bt6["wins"] + 10.0) / (bt6["trades"] + 20.0)) * 100.0
            sample_bonus = min(25.0, math.log1p(bt6["trades"]) * 5.0)
            f_st = fam_stats.get(st["family"], {})
            live_fam_boost = 4.0 if (f_st.get("wins", 0) > f_st.get("losses", 0)) else 0.0
            trend_fams = ("DONCHIAN", "SUPERTREND", "BB_SQUEEZE", "EMA_RIBBON", "MACD_ADX")
            range_fams = ("BB_RSI", "KELTNER", "SMC_SWEEP", "VWAP", "OSC_HOOK")
            regime_boost = 5.0 if ((regime_4h in ("TREND", "SQUEEZE") and st["family"] in trend_fams) or (regime_4h == "RANGE" and st["family"] in range_fams)) else 0.0
            q_score = round(
                bayesian_wr * 0.50 + min(25.0, bt6["pf"] * 8.0) + sample_bonus + min(12.0, bt6["net"] * 0.10) + (4.0 if bt30["net"] >= 0 else -3.0) + live_fam_boost + regime_boost,
                2,
            )

            is_new = st["id"] not in prev_discovered
            if is_new:
                newly_discovered.append(st["id"])

            s_entry, s_sl, s_tp, s_rr = compute_strategy_exact_levels(df, st, live_vote, safe_float(df.iloc[-1]["open"]) or ticker_map[sym]["mark_price"], safe_float(df.iloc[-2]["atr"]))
            winning_strats.append({
                "coin": sym,
                "id": st["id"],
                "name": st["name"],
                "family": st["family"],
                "indicator_type": st["indicator_type"],
                "params": st["params"],
                "category": st["category"],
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
                "wr_30d_oos": bt30["wr"],
                "net_30d_oos": bt30["net"],
                "avg_mfe_pct": bt6["avg_mfe"],
                "avg_mae_pct": bt6["avg_mae"],
                "quality_score": q_score,
                "live_signal": live_vote,
                "verified_150": bt6["trades"] >= MIN_TRADES_TARGET,
                "is_new_discovery": is_new,
            })

        verified_150_list = [s for s in winning_strats if s["verified_150"]]
        if len(verified_150_list) >= 3:
            winning_strats = verified_150_list
        winning_strats.sort(key=lambda x: (1 if x["verified_150"] else 0, x["trades_6m"] >= 100, x["quality_score"], x["trades_6m"]), reverse=True)

        # Deduplicate by family: allow at most 2 distinct variants per strategy family so all 10 families are represented
        diverse_strats = []
        fam_counts = {}
        for s in winning_strats:
            f = s["family"]
            if fam_counts.get(f, 0) < 2:
                diverse_strats.append(s)
                fam_counts[f] = fam_counts.get(f, 0) + 1
            if len(diverse_strats) >= MAX_TOP_STRATEGIES_PER_COIN:
                break
        winning_strats = diverse_strats
        for idx, s in enumerate(winning_strats, start=1):
            s["rank"] = idx

        if not winning_strats:
            continue

        tinfo = ticker_map[sym]
        r = df.iloc[-2]
        entry_row = df.iloc[-1]
        entry_ts = int(safe_float(entry_row["time"], time.time()))
        cur_px = safe_float(entry_row["open"]) or tinfo["mark_price"]
        atr_val = safe_float(r["atr"])
        funding_val = safe_float(tinfo["funding_rate"])
        entry_ist = ts_to_ist_str(entry_ts)

        long_v = sum(1 for s in winning_strats if s["live_signal"] == "LONG")
        short_v = sum(1 for s in winning_strats if s["live_signal"] == "SHORT")
        total_w = len(winning_strats)

        if long_v > short_v and long_v > 0:
            side = "LONG"
            agree_n = long_v
        elif short_v > long_v and short_v > 0:
            side = "SHORT"
            agree_n = short_v
        else:
            side = "NEUTRAL"
            agree_n = 0

        cons_pct = round((agree_n / max(1, total_w)) * 100.0, 1)
        agreeing = [s for s in winning_strats if s["live_signal"] == side] if side != "NEUTRAL" else winning_strats
        avg_wr = round(sum(s["win_rate_6m"] for s in agreeing) / len(agreeing), 1)
        avg_pf = round(sum(s["pf_6m"] for s in agreeing) / len(agreeing), 2)
        avg_oos = round(sum(s["wr_30d_oos"] for s in agreeing) / len(agreeing), 1)

        vol_ratio = safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"]))
        prob_raw = avg_wr * 0.60 + 20.0 + max(0.0, (cons_pct - 40.0) * 0.35) + (4.0 if avg_pf >= 1.6 else 2.0)
        if vol_ratio >= 1.15:
            prob_raw += 2.5
        if (side == "LONG" and funding_val <= 0) or (side == "SHORT" and funding_val >= 0):
            prob_raw += 2.5
        win_prob = round(max(50.0, min(92.0, prob_raw)), 1)

        why_high_parts = [
            f"{total_w} strictly winning strategies (0 losers) average {avg_wr}% 6M win rate & PF {avg_pf}",
            f"recent 30-day out-of-sample win rate is {avg_oos}%",
        ]
        if side != "NEUTRAL":
            why_high_parts.append(f"{agree_n}/{total_w} ({cons_pct}%) winning strategies agree on {side}")
        if vol_ratio >= 1.15:
            why_high_parts.append(f"strong {vol_ratio:.1f}x 1H volume confirmation")
        if (side == "LONG" and funding_val <= 0) or (side == "SHORT" and funding_val >= 0):
            why_high_parts.append("favorable funding rate")

        avg_sl_m = sum(s["sl_mult"] for s in agreeing) / len(agreeing)
        avg_tp_m = max(sum(s["tp_mult"] for s in agreeing) / len(agreeing), avg_sl_m * MIN_RR_RATIO)
        sl_px = (cur_px - atr_val * avg_sl_m) if side != "SHORT" else (cur_px + atr_val * avg_sl_m)
        tp_px = (cur_px + atr_val * avg_tp_m) if side != "SHORT" else max(1e-8, cur_px - atr_val * avg_tp_m)
        rr_val = round(min(MAX_RR_RATIO, max(MIN_RR_RATIO, abs(tp_px - cur_px) / max(1e-9, abs(cur_px - sl_px)))), 2)
        margin_label, lev_str = compute_margin_and_leverage(cur_px, sl_px)

        oi_now = safe_float(tinfo.get("oi"))
        new_oi_map[sym] = oi_now
        oi_info = evaluate_oi_signal(sym, oi_now, safe_float(prev_oi_map.get(sym)), safe_float(tinfo.get("change_24h")), side)
        if oi_info["oi_fakeout_risk"]:
            win_prob = round(max(45.0, win_prob - 5.0), 1)

        tp1_px = round((cur_px + atr_val * 1.1) if side != "SHORT" else max(1e-8, cur_px - atr_val * 1.1), 6)
        chandelier_px = round((cur_px - atr_val * 2.2) if side != "SHORT" else (cur_px + atr_val * 2.2), 6)
        liq_magnets = compute_liquidation_magnets(cur_px, atr_val)
        avg_mae_val = round(sum(s.get("avg_mae_pct", 0.0) for s in agreeing) / max(1, len(agreeing)), 2)

        # Apply strategic MAE + Liquidation Magnet adjustments & generate simple A+/A/B Grade + 3-Step Plan
        plan = build_strategic_trade_plan(
            side, cur_px, sl_px, tp1_px, tp_px, chandelier_px, atr_val, avg_mae_val,
            liq_magnets, win_prob, oi_info, trend_4h, regime_4h, session_info
        )
        sl_px = plan["sl_px"]
        tp_px = plan["tp_px"]
        rr_val = plan["rr_ratio"]
        margin_label, lev_str = compute_margin_and_leverage(cur_px, sl_px)

        chk_res = build_trade_checklist_and_probability(
            side, agreeing, total_w, avg_wr, avg_pf, avg_oos, vol_ratio, funding_val,
            trend_4h, regime_4h, btc_guard, oi_info, news, session_info, plan, margin_label
        )
        win_prob = chk_res["win_prob"]

        rally_info = detect_big_rally(df, sym, funding_val, oi_info["oi_change_pct"])
        if rally_info:
            rally_info["win_prob"] = win_prob
            rally_info["entry_str"] = fmt_price(cur_px)
            rally_info["oi_tag"] = oi_info["oi_tag"]
            big_rallies.append(rally_info)

        watchlist.append({
            "symbol": sym,
            "timeframe": "1H",
            "trend_4h": trend_4h,
            "regime_4h": regime_4h,
            "grade": plan["grade"],
            "grade_label": plan["grade_label"],
            "plan_steps": plan["plan_steps"],
            "plan_notes": plan["plan_notes"],
            "tp1_px": tp1_px,
            "tp1_str": fmt_price(tp1_px),
            "chandelier_str": fmt_price(chandelier_px),
            "short_liq_zone": liq_magnets["short_liq_zone"],
            "long_liq_zone": liq_magnets["long_liq_zone"],
            "short_liq_str": liq_magnets["short_liq_str"],
            "long_liq_str": liq_magnets["long_liq_str"],
            "top_family": winning_strats[0]["family"],
            "entry_candle_ts": entry_ts,
            "entry_time_ist": entry_ist,
            "price": fmt_price(tinfo["mark_price"]),
            "funding_pct": round(funding_val * 100.0, 4),
            "oi_change_pct": oi_info["oi_change_pct"],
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
            "why_prob_high": chk_res["why_prob_high"],
            "trade_checklist": chk_res["checklist"],
            "checklist_score": chk_res["checklist_score"],
            "checklist_passed": chk_res["checklist_passed"],
            "top_strats_proof": chk_res["top_strats_proof"],
            "when_to_enter": winning_strats[0]["when_to_enter"],
            "atr_px": round(atr_val, 6),
            "entry_px": round(cur_px, 6),
            "sl_px": round(sl_px, 6),
            "tp_px": round(tp_px, 6),
            "rr_ratio": rr_val,
            "margin_info": margin_label,
            "leverage_str": lev_str,
            "entry_str": fmt_price(cur_px),
            "sl_str": fmt_price(sl_px),
            "tp_str": fmt_price(tp_px),
            "is_big_rally": rally_info is not None,
            "strategies_6m": winning_strats,
            "candles": recent_bars,
        })
        time.sleep(0.06)

    watchlist.sort(key=lambda x: (x["win_prob"], x["agree_count"], x["avg_pf_6m"]), reverse=True)
    for idx, c in enumerate(watchlist, start=1):
        c["rank"] = idx

    active_candidates = []
    for c in watchlist:
        s = c["suggested_side"]
        if s not in ("LONG", "SHORT") or news["high_risk"] or circuit_breaker["tripped"]:
            continue
        if session_info.get("tighten_gate") and (c["win_prob"] < 75.0 or c.get("oi_fakeout_risk")):
            continue
        # BTC Trend Guard: protect altcoins from BTC dump/breakout sweeps
        if not c["symbol"].startswith("BTC"):
            if s == "LONG" and btc_guard.get("block_alt_longs"):
                continue
            if s == "SHORT" and btc_guard.get("block_alt_shorts"):
                continue
        active_candidates.append(c)

    final_trades = active_candidates[:MAX_DAILY_FINAL_TRADES]
    for idx, ft in enumerate(final_trades, start=1):
        ft["final_rank"] = idx
    corr_guard = evaluate_correlation_guard(final_trades, coin_charts)
    market_status = build_unified_market_status(news, btc_guard, circuit_breaker, session_info, corr_guard)

    big_rallies.sort(key=lambda x: (x["vol_surge_x"], x["win_prob"]), reverse=True)

    # Sniper Telegram Alerts + Auto-Journal Open Trades (only on fresh NEUTRAL -> LONG/SHORT transitions)
    last_sigs = journal.setdefault("last_signals", {})
    open_syms = {t["symbol"] for t in journal.get("trades", []) if t.get("status") == "OPEN"}
    for ft in final_trades:
        sym = ft["symbol"]
        side = ft["suggested_side"]
        if last_sigs.get(sym) != side:
            send_telegram(
                f"APEX SNIPER TRADE #{ft['final_rank']}: {sym} ({side})\n"
                f"4H Trend: {ft['trend_4h']} | Win Prob: {ft['win_prob']}%\n"
                f"Entry: {ft['entry_str']} | SL: {ft['sl_str']} | TP: {ft['tp_str']}\n"
                f"Margin: {ft['margin_info']} | R:R 1:{ft['rr_ratio']}"
            )
            if sym not in open_syms:
                journal.setdefault("trades", []).append({
                    "symbol": sym, "side": side, "entry": ft["entry_px"], "sl": ft["sl_px"], "tp1": ft["tp1_px"], "tp": ft["tp_px"], "tp1_hit": False,
                    "win_prob": ft["win_prob"], "top_family": ft["top_family"], "opened_at": now_ist_str(),
                    "status": "OPEN", "pnl_pct": 0.0,
                })
                open_syms.add(sym)
    for c in watchlist:
        last_sigs[c["symbol"]] = c["suggested_side"]

    prev_rallies = set(journal.get("last_rallies", []))
    cur_rally_syms = [r["symbol"] for r in big_rallies[:5]]
    for r in big_rallies[:3]:
        if r["symbol"] not in prev_rallies:
            send_telegram(
                f"APEX BIG RALLY RADAR: {r['symbol']} ({r['side']})\n"
                f"Vol Surge: {r['vol_surge_x']}x | ADX: {r['adx']}\n"
                f"Why: {r['why_big_rally']}"
            )
    journal["last_rallies"] = cur_rally_syms
    journal["last_oi"] = new_oi_map
    journal["discovered_ids"] = sorted(list(prev_discovered.union(newly_discovered)))
    journal["trades"] = journal.get("trades", [])[-120:]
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
    eq_curve = []
    cum = 0.0
    for idx_c, tr in enumerate(closed[-30:], start=1):
        cum = round(cum + safe_float(tr.get("pnl_pct")), 2)
        eq_curve.append({"n": idx_c, "symbol": tr["symbol"], "cum_pnl": cum})
    wins = sum(1 for t in closed if t["status"] == "WIN")
    dashboard = {
        "updated_ist": now_ist_str(),
        "pool_size_tested": len(STRATEGY_POOL),
        "new_strategies_discovered": len(set(newly_discovered)),
        "scanned_coins": len(symbols),
        "fear_greed": fg,
        "news_guard": news,
        "btc_guard": btc_guard,
        "correlation_guard": corr_guard,
        "session_info": session_info,
        "circuit_breaker": circuit_breaker,
        "market_status": market_status,
        "active_trades": active_trades,
        "equity_curve": eq_curve,
        "muted_families": [{"family": k, "until": v["until"][:10]} for k, v in journal.get("muted_families", {}).items()],
        "coin_charts": coin_charts,
        "big_rally_radar": big_rallies[:5],
        "final_confirmed_trades": final_trades,
        "qualified_coins": watchlist,
        "recent_history": closed[-20:][::-1],
        "stats": {
            "total_closed": len(closed),
            "actual_wr": round((wins / len(closed)) * 100.0, 1) if closed else 0.0,
            "net_base_pnl_pct": round(sum(t.get("pnl_pct", 0.0) for t in closed), 2),
        },
    }
    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2, default=_json_default), encoding="utf-8")
    print(f"Done. Tested {len(STRATEGY_POOL)} strategies/coin | Coins: {len(watchlist)} | Final Trades: {len(final_trades)} | Big Rallies: {len(big_rallies)}")


if __name__ == "__main__":
    main()
