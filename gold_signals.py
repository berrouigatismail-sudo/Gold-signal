"""
Gold (XAU/USD) signal bot - no execution, only alerts.
Runs every 5 min on GitHub Actions, sends a push notification (ntfy) with
entry / SL / TP / lot size. You place the trade yourself.

Logic (same idea as the MT5 EA):
  H1  : close vs EMA100          (bias)
  M15 : EMA50 vs EMA200 + RSI    (trend)
  M5  : liquidity sweep + RSI, FVG or Order Block retest,
        premium/discount filter (price vs mid of last ~1 day range)
  SL  : sweep extreme -/+ 0.2*ATR ; TP = RR * risk
"""
import os, json, math
import numpy as np
import pandas as pd
import requests

CFG = dict(
    account=float(os.getenv("ACCOUNT_SIZE", "10000")),
    risk_pct=float(os.getenv("RISK_PCT", "0.25")),
    rr=float(os.getenv("RR", "2.0")),
    start_h=int(os.getenv("START_HOUR_UTC", "7")),
    end_h=int(os.getenv("END_HOUR_UTC", "19")),
    max_per_day=int(os.getenv("MAX_SIGNALS_DAY", "3")),
    max_age_min=int(os.getenv("MAX_AGE_MIN", "20")),
    sweep_lb=20, sl_buf=0.2, zone_lb=30, zone_tol=0.2, imp_atr=1.0,
    use_zone=os.getenv("USE_ZONE", "1") == "1",
    use_pd=os.getenv("USE_PREMIUM_DISCOUNT", "1") == "1",
    pd_bars=288, contract=100.0,   # 1 lot XAUUSD = 100 oz
)
STATE_FILE = "state.json"


# ---------- indicators ----------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False).mean()
    rd = dn.ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + ru / rd.replace(0, np.nan))).fillna(50)

def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()

def resample(df, rule, end):
    r = df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return r[r.index + pd.Timedelta(rule) <= end]          # completed bars only


# ---------- zones (offset k=0 is the last closed M5 bar) ----------
def fvg(a, buy, price, tol, lb):
    h, l, c = a["high"], a["low"], a["close"]; n = len(c)
    at = lambda arr, k: arr[n - 1 - k]
    for k in range(2, lb):
        if buy and at(h, k + 1) < at(l, k - 1):
            lo, hi = at(h, k + 1), at(l, k - 1)
            if not any(at(c, j) < lo for j in range(0, k - 1)) and lo - tol <= price <= hi + tol:
                return True
        if (not buy) and at(l, k + 1) > at(h, k - 1):
            hi, lo = at(l, k + 1), at(h, k - 1)
            if not any(at(c, j) > hi for j in range(0, k - 1)) and lo - tol <= price <= hi + tol:
                return True
    return False

def order_block(a, buy, price, tol, imp, lb):
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]; n = len(c)
    at = lambda arr, k: arr[n - 1 - k]
    for k in range(2, lb + 1):
        if buy and at(c, k) < at(o, k) and at(c, k - 1) > at(h, k) and (at(c, k - 1) - at(o, k - 1)) >= imp:
            lo, hi = at(l, k), at(h, k)
            if not any(at(c, j) < lo for j in range(0, k - 1)) and lo - tol <= price <= hi + tol:
                return True
        if (not buy) and at(c, k) > at(o, k) and at(c, k - 1) < at(l, k) and (at(o, k - 1) - at(c, k - 1)) >= imp:
            lo, hi = at(l, k), at(h, k)
            if not any(at(c, j) > hi for j in range(0, k - 1)) and lo - tol <= price <= hi + tol:
                return True
    return False


# ---------- signal ----------
def analyze(df5, cfg=CFG):
    """df5: completed M5 bars, ascending, naive UTC index. Returns (signal|None, reason)."""
    need = max(cfg["pd_bars"], cfg["zone_lb"] + 3, cfg["sweep_lb"] + 2)
    if len(df5) < 400:
        return None, "not enough M5 data"
    end = df5.index[-1] + pd.Timedelta("5min")
    m15, h1 = resample(df5, "15min", end), resample(df5, "60min", end)
    if len(m15) < 210 or len(h1) < 110:
        return None, "not enough M15/H1 data"
    if not (cfg["start_h"] <= end.hour < cfg["end_h"]):
        return None, "outside session"

    ef, es = ema(m15["close"], 50).iloc[-1], ema(m15["close"], 200).iloc[-1]
    r15, c15 = rsi(m15["close"]).iloc[-1], m15["close"].iloc[-1]
    eh, ch = ema(h1["close"], 100).iloc[-1], h1["close"].iloc[-1]
    up = ef > es and c15 > ef and r15 > 50 and ch > eh
    down = ef < es and c15 < ef and r15 < 50 and ch < eh
    if not (up or down):
        return None, "no trend alignment"

    last = df5.iloc[-1]
    prev = df5.iloc[-1 - cfg["sweep_lb"]:-1]
    a5, r5 = atr(df5).iloc[-1], rsi(df5["close"]).iloc[-1]
    entry = float(last["close"])
    buy = up and last["low"] < prev["low"].min() and entry > prev["low"].min() and r5 < 70
    sell = down and last["high"] > prev["high"].max() and entry < prev["high"].max() and r5 > 30
    if not (buy or sell):
        return None, "no liquidity sweep"
    is_buy = bool(buy)

    if cfg["use_pd"]:
        w = df5.iloc[-cfg["pd_bars"]:]
        mid = (w["high"].max() + w["low"].min()) / 2
        if (is_buy and entry > mid) or ((not is_buy) and entry < mid):
            return None, "wrong side of premium/discount"

    if cfg["use_zone"]:
        arr = {k: df5[k].to_numpy() for k in ("open", "high", "low", "close")}
        tol, imp = a5 * cfg["zone_tol"], a5 * cfg["imp_atr"]
        if not (fvg(arr, is_buy, entry, tol, cfg["zone_lb"]) or order_block(arr, is_buy, entry, tol, imp, cfg["zone_lb"])):
            return None, "no FVG/OB retest"

    sl = last["low"] - a5 * cfg["sl_buf"] if is_buy else last["high"] + a5 * cfg["sl_buf"]
    dist = abs(entry - sl)
    if dist <= 0:
        return None, "bad SL"
    tp = entry + dist * cfg["rr"] if is_buy else entry - dist * cfg["rr"]
    risk_usd = cfg["account"] * cfg["risk_pct"] / 100.0
    lot = math.floor(risk_usd / (dist * cfg["contract"]) * 100) / 100   # round DOWN to 0.01
    if lot < 0.01:
        return None, f"lot < 0.01 (SL too wide: ${dist:.2f})"
    return dict(side="BUY" if is_buy else "SELL", entry=entry, sl=float(sl), tp=float(tp),
                dist=float(dist), lot=lot, risk_usd=risk_usd, bar_end=end), "signal"


# ---------- io ----------
def fetch_m5(key):
    r = requests.get("https://api.twelvedata.com/time_series", timeout=30, params=dict(
        symbol="XAU/USD", interval="5min", outputsize=5000, timezone="UTC", order="asc", apikey=key))
    j = r.json()
    if j.get("status") == "error" or "values" not in j:
        raise RuntimeError(f"Twelve Data error: {j.get('message', j)}")
    df = pd.DataFrame(j["values"])
    df.index = pd.to_datetime(df.pop("datetime"))
    df = df[["open", "high", "low", "close"]].astype(float).sort_index()
    return df

def load_state():
    try:
        return json.load(open(STATE_FILE))
    except Exception:
        return {}

def notify(topic, s):
    t = s["bar_end"].strftime("%H:%M")
    body = (f"XAUUSD {s['side']}  (signal {t} UTC)\n"
            f"Entry ~ {s['entry']:.2f}\n"
            f"SL  {s['sl']:.2f}  (${s['dist']:.2f})\n"
            f"TP  {s['tp']:.2f}  (${s['dist'] * CFG['rr']:.2f})\n"
            f"LOT {s['lot']:.2f}  (risk ${s['risk_usd']:.0f})\n"
            f"Skip if price moved > ${s['dist'] * 0.3:.2f} from entry.\n"
            f"At +${s['dist']:.2f} close half & move SL to entry.")
    print(body)
    if not topic:
        print("(NTFY_TOPIC not set - not sent)"); return
    requests.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), timeout=20, headers={
        "Title": f"XAUUSD {s['side']} LOT {s['lot']:.2f}", "Priority": "high",
        "Tags": "chart_with_upwards_trend" if s["side"] == "BUY" else "chart_with_downwards_trend"})

def main():
    key, topic = os.getenv("TWELVEDATA_KEY"), os.getenv("NTFY_TOPIC")
    if not key:
        raise SystemExit("TWELVEDATA_KEY missing")
    df = fetch_m5(key)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if df.index[-1] + pd.Timedelta("5min") > now:       # drop the forming bar
        df = df.iloc[:-1]
    sig, why = analyze(df)
    if not sig:
        print("no signal:", why); return
    age = (now - sig["bar_end"]).total_seconds() / 60
    if age > CFG["max_age_min"]:
        print(f"signal too old ({age:.0f} min)"); return
    st = load_state()
    day = now.strftime("%Y-%m-%d")
    if st.get("day") != day:
        st = {"day": day, "count": 0}
    key_bar = sig["bar_end"].isoformat()
    if st.get("last_bar") == key_bar:
        print("already sent"); return
    if st["count"] >= CFG["max_per_day"]:
        print("daily signal cap reached"); return
    notify(topic, sig)
    st.update(last_bar=key_bar, count=st["count"] + 1)
    json.dump(st, open(STATE_FILE, "w"))

if __name__ == "__main__":
    main()
