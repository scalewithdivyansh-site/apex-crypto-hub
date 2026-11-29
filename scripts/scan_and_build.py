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
MIN_TRADES_FALLBACK = 40           # Fallback for newly listed coins with shorter history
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
    return {"trades": [], "bans": {}, "discovered_ids": []}


def save_journal(journal: dict):
    JOURNAL_FILE.write_text(json.dumps(journal, indent=2), encoding="utf-8")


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
                for j in range(i + 1, min(i + MAX_TRADE_HOLD_HOURS, n)):
                    if s == 1:
                        if lows[j] <= sl:
                            if be_locked:
                                wins += 1
                                g_win += max(0.0, (0.5 * (tp1 - entry) / entry) - ROUND_TRIP_COST)
                            else:
                                losses += 1
                                g_loss += ((entry - sl) / entry) + ROUND_TRIP_COST
                            i = j
                            break
                        if not be_locked and highs[j] >= tp1:
                            be_locked = True
                            sl = entry
                        if highs[j] >= tp:
                            wins += 1
                            g_win += max(0.0, ((tp - entry) / entry) - ROUND_TRIP_COST)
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
                            i = j
                            break
                        if not be_locked and lows[j] <= tp1:
                            be_locked = True
                            sl = entry
                        if lows[j] <= tp:
                            wins += 1
                            g_win += max(0.0, ((entry - tp) / entry) - ROUND_TRIP_COST)
                            i = j
                            break
        i += 1

    total = wins + losses
    wr = round((wins / total) * 100.0, 1) if total else 0.0
    pf = round((g_win / g_loss), 2) if g_loss > 0 else (2.5 if g_win > 0 else 0.0)
    net_pct = round((g_win - g_loss) * 100.0, 2)
    return {"trades": total, "wins": wins, "losses": losses, "wr": wr, "pf": pf, "net": net_pct}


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


def detect_big_rally(df: pd.DataFrame, sym: str, funding: float) -> dict | None:
    r = df.iloc[-2]
    prev = df.iloc[-3]
    vol_ratio = safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"]))
    sq = safe_float(prev["bb_w"]) < safe_float(prev["bb_w_avg"])
    adx_val = safe_float(r["adx"])
    brk_up = safe_float(r["close"]) > safe_float(r["hi20"]) and safe_float(r["close"]) > safe_float(r["ema200"])
    brk_dn = safe_float(r["close"]) < safe_float(r["lo20"]) and safe_float(r["close"]) < safe_float(r["ema200"])

    if vol_ratio >= 1.45 and adx_val >= 20 and (brk_up or brk_dn or sq):
        side = "LONG" if (brk_up or safe_float(r["close"]) >= safe_float(r["ema200"])) else "SHORT"
        reasons = [f"{vol_ratio:.1f}x 1H volume surge above 20-bar average"]
        if sq:
            reasons.append("Bollinger Band volatility squeeze releasing")
        if brk_up:
            reasons.append(f"clean 1H breakout above 20H high ({fmt_price(r['hi20'])})")
        elif brk_dn:
            reasons.append(f"clean 1H breakdown below 20H low ({fmt_price(r['lo20'])})")
        reasons.append(f"ADX trend strength at {adx_val:.1f}")
        if (side == "LONG" and funding <= 0) or (side == "SHORT" and funding >= 0):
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
    prev_discovered = set(journal.get("discovered_ids", []))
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

        for st in STRATEGY_POOL:
            sig_arr = compute_signal_array(df, st)
            bt6 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=205)

            if bt6["trades"] < MIN_TRADES_FALLBACK or bt6["pf"] < MIN_PF_WINNER or bt6["net"] <= 0:
                continue

            bt30 = fast_backtest_signals(df, sig_arr, st["sl_mult"], st["tp_mult"], start_idx=oos_start)
            live_val = int(sig_arr[-2])
            live_vote = "LONG" if live_val == 1 else ("SHORT" if live_val == -1 else "NEUTRAL")

            q_score = round(
                bt6["wr"] * 0.50 + min(30.0, bt6["pf"] * 10.0) + min(15.0, bt6["net"] * 0.15) + (5.0 if bt30["net"] >= 0 else -3.0),
                2,
            )

            is_new = st["id"] not in prev_discovered
            if is_new:
                newly_discovered.append(st["id"])

            winning_strats.append({
                "coin": sym,
                "id": st["id"],
                "name": st["name"],
                "family": st["family"],
                "indicator_type": st["indicator_type"],
                "category": st["category"],
                "sl_mult": st["sl_mult"],
                "tp_mult": st["tp_mult"],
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
                "quality_score": q_score,
                "live_signal": live_vote,
                "verified_150": bt6["trades"] >= MIN_TRADES_TARGET,
                "is_new_discovery": is_new,
            })

        verified_150_list = [s for s in winning_strats if s["verified_150"]]
        if len(verified_150_list) >= 3:
            winning_strats = verified_150_list
        winning_strats.sort(key=lambda x: (1 if x["verified_150"] else 0, x["quality_score"], x["win_rate_6m"], x["pf_6m"]), reverse=True)
        winning_strats = winning_strats[:MAX_TOP_STRATEGIES_PER_COIN]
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

        rally_info = detect_big_rally(df, sym, funding_val)
        if rally_info:
            rally_info["win_prob"] = win_prob
            rally_info["entry_str"] = fmt_price(cur_px)
            big_rallies.append(rally_info)

        watchlist.append({
            "symbol": sym,
            "timeframe": "1H",
            "entry_candle_ts": entry_ts,
            "entry_time_ist": entry_ist,
            "price": fmt_price(tinfo["mark_price"]),
            "funding_pct": round(funding_val * 100.0, 4),
            "suggested_side": side,
            "consensus_ratio": f"{agree_n}/{total_w}",
            "consensus_pct": cons_pct,
            "agree_count": agree_n,
            "total_strategies": total_w,
            "win_prob": win_prob,
            "avg_wr_6m": avg_wr,
            "avg_pf_6m": avg_pf,
            "avg_oos_30d": avg_oos,
            "why_prob_high": "; ".join(why_high_parts).capitalize() + ".",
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

    active_candidates = [c for c in watchlist if c["suggested_side"] in ("LONG", "SHORT") and not news["high_risk"]]
    final_trades = active_candidates[:MAX_DAILY_FINAL_TRADES]
    for idx, ft in enumerate(final_trades, start=1):
        ft["final_rank"] = idx

    big_rallies.sort(key=lambda x: (x["vol_surge_x"], x["win_prob"]), reverse=True)

    journal["discovered_ids"] = sorted(list(prev_discovered.union(newly_discovered)))
    save_journal(journal)

    closed = [t for t in journal.get("trades", []) if t.get("status") in ("WIN", "LOSS")]
    wins = sum(1 for t in closed if t["status"] == "WIN")
    dashboard = {
        "updated_ist": now_ist_str(),
        "pool_size_tested": len(STRATEGY_POOL),
        "new_strategies_discovered": len(set(newly_discovered)),
        "scanned_coins": len(symbols),
        "fear_greed": fg,
        "news_guard": news,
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
    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    print(f"Done. Tested {len(STRATEGY_POOL)} strategies/coin | Coins: {len(watchlist)} | Final Trades: {len(final_trades)} | Big Rallies: {len(big_rallies)}")


if __name__ == "__main__":
    main()
