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
LOOKBACK_HOURS = 720               # 30 days of 1h candles
FEE_PER_SIDE = 0.00059             # 0.05% taker + 18% GST
SLIPPAGE = 0.0003                  # Conservative slippage
ROUND_TRIP_COST = 2 * (FEE_PER_SIDE + SLIPPAGE)

# High-Probability + Strict 1:2 to 1:10 Risk-Reward Gates
SNIPER_MIN_WR = 70.0               # High win-rate gate
SNIPER_MIN_PF = 1.50
TREND_MIN_PF = 1.60                # Strict runner profit factor gate
MIN_TRADES = 5
MIN_WIN_PROB = 65.0                # Higher minimum win probability filter
MIN_RR_RATIO = 2.0                 # At least 1:2 risk-to-reward
MAX_RR_RATIO = 10.0                # At most 1:10 risk-to-reward
MAX_TOP_SIGNALS = 3                # Cap active signals to top #1-#3 highest probability
MAX_FUNDING_ABS = 0.0006           # Skip overcrowded 8h funding (>0.06%)

# Pure Crypto Filter (excludes tokenized equities/ETFs, gold/metals, and index pairs)
EXCLUDE_PREFIXES = (
    "SOXL", "SNDK", "XAUT", "PAXG", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN",
    "GOOGL", "META", "MSTR", "COIN", "SPY", "QQQ", "IWM", "GLD", "SLV", "SPX", "NDX"
)
EXCLUDE_KEYWORDS = ("ETF", "STOCK", "EQUITY", "GOLD", "SILVER", "INDEX", "COMMODITY")

# Optional iPhone Telegram alerts (store in GitHub Repo Secrets, never hardcode)
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

NEWS_RISK_KEYWORDS = [
    "hack", "exploit", "sec ", "lawsuit", "cpi", "fomc",
    "rate hike", "bankrupt", "insolvent", "delist", "war", "tariff"
]


# ==================== HELPERS ====================
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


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
    end_ts = int(time.time())
    start_ts = end_ts - (hours * 3600)
    try:
        r = requests.get(
            f"{DELTA_BASE}/v2/history/candles",
            params={"symbol": symbol, "resolution": "1h", "start": start_ts, "end": end_ts},
            timeout=15,
        ).json()
        rows = r.get("result", [])
        if len(rows) < 240:
            return None
        df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = df[c].astype(float)
        return add_indicators(df)
    except Exception:
        return None


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    df["bb_mid"] = df["close"].rolling(20).mean()
    std20 = df["close"].rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2.0 * std20
    df["bb_lower"] = df["bb_mid"] - 2.0 * std20

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    df["rsi"] = 100.0 - (100.0 / (1.0 + gain / loss))

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = df["atr"].replace(0, 1e-9)
    df["di_plus"] = 100.0 * pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    df["di_minus"] = 100.0 * pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = 100.0 * (df["di_plus"] - df["di_minus"]).abs() / (df["di_plus"] + df["di_minus"]).replace(0, 1e-9)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    df["hi20"] = df["high"].rolling(20).max().shift(1)
    df["lo20"] = df["low"].rolling(20).min().shift(1)
    df["vol_avg"] = df["volume"].rolling(20).mean()
    return df


# ==================== PROVEN 2-ENGINE BACKTESTER ====================
def backtest_sniper(df: pd.DataFrame) -> dict:
    wins = losses = 0
    g_win = g_loss = 0.0
    i, n = 205, len(df) - 2
    while i < n:
        r, prev = df.iloc[i], df.iloc[i - 1]
        side = None
        if r["close"] > r["ema200"] and (r["low"] <= r["bb_lower"] or prev["low"] <= prev["bb_lower"]) and (r["rsi"] <= 33 or prev["rsi"] <= 33) and r["close"] > r["open"]:
            side = "LONG"
        elif r["close"] < r["ema200"] and (r["high"] >= r["bb_upper"] or prev["high"] >= prev["bb_upper"]) and (r["rsi"] >= 67 or prev["rsi"] >= 67) and r["close"] < r["open"]:
            side = "SHORT"

        if side and r["atr"] > 0:
            entry = df.iloc[i + 1]["open"]
            sl_d, tp_d = r["atr"] * 1.8, r["atr"] * 1.2
            sl = entry - sl_d if side == "LONG" else entry + sl_d
            tp = entry + tp_d if side == "LONG" else entry - tp_d
            for j in range(i + 1, min(i + 36, len(df))):
                c = df.iloc[j]
                if side == "LONG":
                    if c["low"] <= sl:
                        losses += 1
                        g_loss += (sl_d / entry) + ROUND_TRIP_COST
                        i = j
                        break
                    if c["high"] >= tp:
                        wins += 1
                        g_win += max(0.0, (tp_d / entry) - ROUND_TRIP_COST)
                        i = j
                        break
                else:
                    if c["high"] >= sl:
                        losses += 1
                        g_loss += (sl_d / entry) + ROUND_TRIP_COST
                        i = j
                        break
                    if c["low"] <= tp:
                        wins += 1
                        g_win += max(0.0, (tp_d / entry) - ROUND_TRIP_COST)
                        i = j
                        break
        i += 1
    total = wins + losses
    wr = (wins / total * 100.0) if total else 0.0
    pf = (g_win / g_loss) if g_loss > 0 else (2.0 if g_win > 0 else 0.0)
    return {"engine": "SNIPER_DIP_1H", "trades": total, "wins": wins, "losses": losses, "win_rate": round(wr, 1), "pf": round(pf, 2), "net_pct": round((g_win - g_loss) * 100.0, 2)}



def backtest_big_rally(df: pd.DataFrame) -> dict:
    wins = losses = 0
    g_win = g_loss = 0.0
    i, n = 205, len(df) - 2
    while i < n:
        r = df.iloc[i]
        side = None
        vol_surge = safe_float(r["volume"]) >= safe_float(r["vol_avg"]) * 1.45
        if vol_surge and safe_float(r["adx"]) >= 22 and r["close"] > r["ema200"] and r["ema50"] > r["ema200"] and r["close"] > r["hi20"]:
            side = "LONG"
        elif vol_surge and safe_float(r["adx"]) >= 22 and r["close"] < r["ema200"] and r["ema50"] < r["ema200"] and r["close"] < r["lo20"]:
            side = "SHORT"

        if side and safe_float(r["atr"]) > 0:
            entry = float(df.iloc[i + 1]["open"])
            atr_d = float(r["atr"])
            sl = entry - atr_d * 1.6 if side == "LONG" else entry + atr_d * 1.6
            tp = entry + atr_d * 3.2 if side == "LONG" else entry - atr_d * 3.2
            peak = entry
            for j in range(i + 1, min(i + 72, len(df))):
                c = df.iloc[j]
                if side == "LONG":
                    if c["low"] <= sl:
                        losses += 1
                        g_loss += ((entry - sl) / entry) + ROUND_TRIP_COST
                        i = j
                        break
                    peak = max(peak, c["high"])
                    if peak - entry >= atr_d * 1.5 and sl < entry:
                        sl = entry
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
                    peak = min(peak, c["low"])
                    if entry - peak >= atr_d * 1.5 and sl > entry:
                        sl = entry
                    if c["low"] <= tp:
                        wins += 1
                        g_win += max(0.0, ((entry - tp) / entry) - ROUND_TRIP_COST)
                        i = j
                        break
        i += 1
    total = wins + losses
    wr = (wins / total * 100.0) if total else 0.0
    pf = (g_win / g_loss) if g_loss > 0 else (2.2 if g_win > 0 else 0.0)
    return {
        "engine": "BIG_RALLY_1H",
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wr, 1),
        "pf": round(pf, 2),
        "net_pct": round((g_win - g_loss) * 100.0, 2),
    }


def backtest_trend(df: pd.DataFrame) -> dict:
    wins = losses = 0
    g_win = g_loss = 0.0
    i, n = 205, len(df) - 2
    while i < n:
        r = df.iloc[i]
        side = None
        if r["adx"] >= 22 and r["close"] > r["ema200"] and r["ema50"] > r["ema200"] and r["di_plus"] > r["di_minus"] and r["close"] > r["hi20"] and r["volume"] >= r["vol_avg"]:
            side = "LONG"
        elif r["adx"] >= 22 and r["close"] < r["ema200"] and r["ema50"] < r["ema200"] and r["di_minus"] > r["di_plus"] and r["close"] < r["lo20"] and r["volume"] >= r["vol_avg"]:
            side = "SHORT"

        if side and r["atr"] > 0:
            entry = df.iloc[i + 1]["open"]
            sl = entry - r["atr"] * 1.8 if side == "LONG" else entry + r["atr"] * 1.8
            peak = entry
            for j in range(i + 1, min(i + 72, len(df))):
                c = df.iloc[j]
                if side == "LONG":
                    peak = max(peak, c["high"])
                    if peak - entry >= c["atr"] * 1.5 and sl < entry:
                        sl = entry
                    sl = max(sl, peak - c["atr"] * 2.4)
                    if c["low"] <= sl:
                        pnl = ((sl - entry) / entry) - ROUND_TRIP_COST
                        if pnl >= 0:
                            wins += 1
                            g_win += pnl
                        else:
                            losses += 1
                            g_loss += abs(pnl)
                        i = j
                        break
                else:
                    peak = min(peak, c["low"])
                    if entry - peak >= c["atr"] * 1.5 and sl > entry:
                        sl = entry
                    sl = min(sl, peak + c["atr"] * 2.4)
                    if c["high"] >= sl:
                        pnl = ((entry - sl) / entry) - ROUND_TRIP_COST
                        if pnl >= 0:
                            wins += 1
                            g_win += pnl
                        else:
                            losses += 1
                            g_loss += abs(pnl)
                        i = j
                        break
        i += 1
    total = wins + losses
    wr = (wins / total * 100.0) if total else 0.0
    pf = (g_win / g_loss) if g_loss > 0 else (2.0 if g_win > 0 else 0.0)
    return {"engine": "TREND_RUNNER_1H", "trades": total, "wins": wins, "losses": losses, "win_rate": round(wr, 1), "pf": round(pf, 2), "net_pct": round((g_win - g_loss) * 100.0, 2)}


# ==================== LIVE SIGNAL & WIN PROBABILITY ====================
def check_live_signal(df: pd.DataFrame, engine: str, funding: float) -> tuple[str | None, float, float, float]:
    r = df.iloc[-2]       # Last fully closed 1h candle
    prev = df.iloc[-3]
    entry = float(df.iloc[-1]["open"])
    atr = float(r["atr"])
    if atr <= 0:
        return None, 0.0, 0.0, 0.0

    side = None
    if engine == "SNIPER_DIP_1H":
        if r["close"] > r["ema200"] and (r["low"] <= r["bb_lower"] or prev["low"] <= prev["bb_lower"]) and (r["rsi"] <= 33 or prev["rsi"] <= 33) and r["close"] > r["open"]:
            side = "LONG"
        elif r["close"] < r["ema200"] and (r["high"] >= r["bb_upper"] or prev["high"] >= prev["bb_upper"]) and (r["rsi"] >= 67 or prev["rsi"] >= 67) and r["close"] < r["open"]:
            side = "SHORT"
        sl_m, tp_m = 1.8, 1.2
    else:
        if r["adx"] >= 22 and r["close"] > r["ema200"] and r["ema50"] > r["ema200"] and r["di_plus"] > r["di_minus"] and r["close"] > r["hi20"] and r["volume"] >= r["vol_avg"]:
            side = "LONG"
        elif r["adx"] >= 22 and r["close"] < r["ema200"] and r["ema50"] < r["ema200"] and r["di_minus"] > r["di_plus"] and r["close"] < r["lo20"] and r["volume"] >= r["vol_avg"]:
            side = "SHORT"
        sl_m, tp_m = 1.8, 3.6  # Initial 2R reference target; trail after +1.5x ATR

    # Institutional Funding Crowding Filter: don't chase extreme crowded leverage
    if side == "LONG" and funding > MAX_FUNDING_ABS:
        return None, 0.0, 0.0, 0.0
    if side == "SHORT" and funding < -MAX_FUNDING_ABS:
        return None, 0.0, 0.0, 0.0

    if not side:
        return None, 0.0, 0.0, 0.0

    sl = entry - atr * sl_m if side == "LONG" else entry + atr * sl_m
    tp = entry + atr * tp_m if side == "LONG" else entry - atr * tp_m
    return side, entry, sl, tp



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


def estimate_win_probability(sym: str, side: str, df: pd.DataFrame, stats: dict, funding: float, journal: dict) -> float:
    live_hist = [t for t in journal["trades"] if t["symbol"] == sym and t["status"] in ("WIN", "LOSS")]
    live_w = sum(1 for t in live_hist if t["status"] == "WIN")
    # Bayesian smoothing so small samples cannot inflate probability to 100%
    base = ((stats["wins"] + live_w * 2 + 5.0) / (stats["trades"] + len(live_hist) * 2 + 10.0)) * 100.0

    r = df.iloc[-2]
    bonus = 0.0
    if r["volume"] >= r["vol_avg"] * 1.2:
        bonus += 3.0
    if (side == "LONG" and funding <= 0) or (side == "SHORT" and funding >= 0):
        bonus += 2.5  # Favorable funding squeeze edge
    if stats["pf"] >= 1.8:
        bonus += 2.5

    rr_bonus = 4.0 if stats.get("engine") == "BIG_RALLY_1H" else 2.0
    return round(max(52.0, min(88.0, base + bonus + rr_bonus)), 1)


# ==================== JOURNAL & SELF-IMPROVEMENT ====================
def update_journal_trades(journal: dict, ticker_map: dict):
    now = now_utc()
    # Expire old 7-day bans
    journal["bans"] = {
        s: info for s, info in journal.get("bans", {}).items()
        if datetime.fromisoformat(info["until"]) > now
    }

    for tr in journal["trades"]:
        if tr["status"] != "OPEN":
            continue
        sym = tr["symbol"]
        if sym not in ticker_map:
            continue
        px = ticker_map[sym]["mark_price"]
        if px <= 0:
            continue

        outcome = None
        pnl_pct = 0.0
        entry, sl, tp = tr["entry"], tr["sl"], tr["tp"]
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
            send_telegram(f"APEX CLOSED ({outcome})\n{sym} {tr['side']} | {pnl_pct:+.2f}% (1x base)")

            # Auto-ban coin for 7 days after 2 consecutive live losses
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
    update_journal_trades(journal, ticker_map)

    qualified = []
    live_signals = []
    open_syms = {t["symbol"] for t in journal["trades"] if t["status"] == "OPEN"}

    for sym in symbols:
        if sym in journal["bans"]:
            continue
        df = fetch_candles(sym, LOOKBACK_HOURS)
        if df is None:
            continue

        sniper = backtest_sniper(df)
        trend = backtest_trend(df)
        rally = backtest_big_rally(df)

        chosen = None
        if rally["trades"] >= 3 and rally["pf"] >= 1.45 and rally["net_pct"] > 0:
            chosen = rally
        elif sniper["trades"] >= MIN_TRADES and sniper["win_rate"] >= SNIPER_MIN_WR and sniper["pf"] >= SNIPER_MIN_PF:
            chosen = sniper
        elif trend["trades"] >= MIN_TRADES and trend["pf"] >= TREND_MIN_PF and trend["net_pct"] > 0:
            chosen = trend

        if chosen:
            tinfo = ticker_map[sym]
            r = df.iloc[-2]
            cur_px = safe_float(df.iloc[-1]["open"]) or tinfo["mark_price"]
            atr_val = safe_float(r["atr"])
            funding_val = safe_float(tinfo["funding_rate"])
            funding_val = safe_float(tinfo["funding_rate"])

            if chosen["engine"] == "BIG_RALLY_1H":
                sug_side = "SHORT" if (r["close"] < r["ema200"] and r["ema50"] < r["ema200"]) else "LONG"
                sl_m, tp_m = 1.6, 3.2
            elif chosen["engine"] == "SNIPER_DIP_1H":
                sug_side = "SHORT" if (r["close"] < r["ema200"] and r["rsi"] >= 55) else "LONG"
                sl_m, tp_m = 1.8, 1.2
            else:
                sug_side = "SHORT" if (r["close"] < r["ema200"] and r["ema50"] < r["ema200"]) else "LONG"
                sl_m, tp_m = 1.8, 3.6

            if atr_val > 0 and cur_px > 0:
                raw_sl = cur_px - atr_val * sl_m if sug_side == "LONG" else cur_px + atr_val * sl_m
                raw_tp = cur_px + atr_val * max(tp_m, sl_m * MIN_RR_RATIO) if sug_side == "LONG" else cur_px - atr_val * max(tp_m, sl_m * MIN_RR_RATIO)
                sug_sl, sug_tp, rr_ok, rr_val = enforce_rr_bounds(cur_px, raw_sl, raw_tp, sug_side)
            else:
                sug_sl, sug_tp, rr_ok, rr_val = cur_px, cur_px, False, 0.0

            if not rr_ok:
                continue

            est_prob = estimate_win_probability(sym, sug_side, df, chosen, funding_val, journal)

            est_prob = estimate_win_probability(sym, sug_side, df, chosen, funding_val, journal)

            reasons = []
            vol_ratio = safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"]))
            if chosen["engine"] == "BIG_RALLY_1H":
                reasons.append(f"BIG RALLY setup: 1H range breakout + {vol_ratio:.1f}x volume surge + ADX/EMA momentum + 2R target")
            elif chosen["engine"] == "SNIPER_DIP_1H":
                reasons.append("1H pullback into Bollinger/RSI extreme with ATR stop & target")
            else:
                reasons.append("1H ADX trend breakout with EMA50/200 alignment & trailing runner")
            if chosen["win_rate"] >= 68.0:
                reasons.append(f"strong {chosen['win_rate']}% 30d win rate")
            if chosen["pf"] >= 1.5:
                reasons.append(f"solid {chosen['pf']} profit factor")
            if (sug_side == "LONG" and funding_val <= 0) or (sug_side == "SHORT" and funding_val >= 0):
                reasons.append("supportive funding rate")
            if safe_float(r["volume"]) >= safe_float(r["vol_avg"]):
                reasons.append("above-average 1H volume")

            recent_bars = [
                {
                    "t": int(safe_float(row["time"])),
                    "o": round(safe_float(row["open"]), 6),
                    "h": round(safe_float(row["high"]), 6),
                    "l": round(safe_float(row["low"]), 6),
                    "c": round(safe_float(row["close"]), 6),
                }
                for _, row in df.tail(48).iterrows()
            ]

            is_rally = chosen["engine"] == "BIG_RALLY_1H"
            vol_mult = round(safe_float(r["volume"]) / max(1e-9, safe_float(r["vol_avg"])), 2)
            rally_score = round(min(92.0, est_prob + (8.0 if is_rally else 0.0)), 1)

            qualified.append({
                "entry_px": round(cur_px, 6),
                "sl_px": round(sug_sl, 6),
                "tp_px": round(sug_tp, 6),
                "rr_ratio": rr_val,
                "candles": recent_bars,
                "is_big_rally": is_rally,
                "vol_surge_x": vol_mult,
                "rally_rank_score": rally_score,
                "symbol": sym,
                "price": fmt_price(tinfo["mark_price"]),
                "change_24h": round(tinfo["change_24h"], 2),
                "funding_pct": round(funding_val * 100.0, 4),
                "suggested_side": sug_side,
                "win_prob": est_prob,
                "entry_str": fmt_price(cur_px),
                "sl_str": fmt_price(sug_sl),
                "tp_str": fmt_price(sug_tp),
                "why_works": "; ".join(reasons).capitalize(),
                **chosen,
            })

            if not news["high_risk"] and sym not in open_syms:
                side, entry, sl, tp = check_live_signal(df, chosen["engine"], tinfo["funding_rate"])
                if side:
                    prob = estimate_win_probability(sym, side, df, chosen, tinfo["funding_rate"], journal)
                    sig = {
                        "id": f"{sym}_{int(time.time())}",
                        "opened_at": now_ist_str(),
                        "closed_at": None,
                        "symbol": sym,
                        "side": side,
                        "engine": chosen["engine"],
                        "entry": entry,
                        "sl": sl,
                        "tp": tp,
                        "entry_str": fmt_price(entry),
                        "sl_str": fmt_price(sl),
                        "tp_str": fmt_price(tp),
                        "win_prob": prob,
                        "bt_wr": chosen["win_rate"],
                        "bt_pf": chosen["pf"],
                        "funding_pct": round(tinfo["funding_rate"] * 100.0, 4),
                        "status": "OPEN",
                        "pnl_pct": 0.0,
                    }
                    journal["trades"].append(sig)
                    live_signals.append(sig)
                    send_telegram(
                        f"APEX LIVE SIGNAL: {sym} ({side})\n"
                        f"Engine: {chosen['engine']}\n"
                        f"Win Probability: {prob}% (30d WR {chosen['win_rate']}% | PF {chosen['pf']})\n"
                        f"Entry: {sig['entry_str']}\nSL: {sig['sl_str']}\nTP: {sig['tp_str']}\n"
                        f"Use 3x-5x Isolated + Limit Order."
                    )
        time.sleep(0.12)

    qualified = [q for q in qualified if q.get("win_prob", 0.0) >= MIN_WIN_PROB and MIN_RR_RATIO <= q.get("rr_ratio", 0.0) <= MAX_RR_RATIO]
    qualified.sort(
        key=lambda x: (
            1 if x.get("is_big_rally") else 0,
            x.get("rally_rank_score", x["win_prob"]),
            x["pf"],
            x["win_rate"],
        ),
        reverse=True,
    )
    for idx, item in enumerate(qualified, start=1):
        item["rank"] = idx

    live_signals.sort(key=lambda x: x["win_prob"], reverse=True)
    if len(live_signals) > MAX_TOP_SIGNALS:
        drop_ids = {s["id"] for s in live_signals[MAX_TOP_SIGNALS:]}
        journal["trades"] = [t for t in journal["trades"] if t.get("id") not in drop_ids]
        live_signals = live_signals[:MAX_TOP_SIGNALS]
    closed = [t for t in journal["trades"] if t["status"] in ("WIN", "LOSS")]
    wins = sum(1 for t in closed if t["status"] == "WIN")
    actual_wr = round((wins / len(closed)) * 100.0, 1) if closed else 0.0
    net_base_pnl = round(sum(t["pnl_pct"] for t in closed), 2)

    # Keep latest 100 journal rows so file stays light
    journal["trades"] = journal["trades"][-100:]
    save_journal(journal)

    coin_charts = {q["symbol"]: q["candles"] for q in qualified if q.get("candles")}

    dashboard = {
        "coin_charts": coin_charts,
        "updated_ist": now_ist_str(),
        "scanned_coins": len(symbols),
        "fear_greed": fg,
        "news_guard": news,
        "stats": {
            "total_closed": len(closed),
            "wins": wins,
            "losses": len(closed) - wins,
            "actual_wr": actual_wr,
            "net_base_pnl_pct": net_base_pnl,
            "open_count": sum(1 for t in journal["trades"] if t["status"] == "OPEN"),
            "banned_count": len(journal["bans"]),
        },
        "active_trades": [t for t in journal["trades"] if t["status"] == "OPEN"][::-1],
        "qualified_coins": qualified,
        "recent_history": closed[-15:][::-1],
        "banned_coins": [
            {"symbol": k, "reason": v["reason"], "until": v["until"][:10]}
            for k, v in journal["bans"].items()
        ],
    }
    DASHBOARD_FILE.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    print(f"Done. Qualified: {len(qualified)} | New Signals: {len(live_signals)}")


if __name__ == "__main__":
    main()
