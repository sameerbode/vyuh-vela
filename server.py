"""Local data server: serves parquet bars to the Vela chart. Swap for Schwab later."""
import json, os, re, sys
from functools import lru_cache
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FUT = Path(os.environ.get("FUTURES_DATA_DIR", ROOT / "futures-data-cache"))
FUTS = ["ES", "NQ", "CL", "GC"]
TMS = Path(os.environ.get("TMS_DATA_DIR", Path(__file__).resolve().parent / "tms"))
FUT_RULE = {"1": "1min", "1m": "1min", "5": "5min", "5m": "5min", "15": "15min", "15m": "15min",
            "30": "30min", "30m": "30min", "60": "60min", "1h": "60min", "240": "240min", "4h": "240min",
            "D": "1D", "1d": "1D", "W": "W-MON", "1w": "W-MON"}
INTRA = {"15": 15, "15m": 15, "30": 30, "30m": 30, "60": 60, "1h": 60, "240": 240, "4h": 240}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}

@lru_cache(maxsize=1)
def tms_index():
    """ticker -> {daily20, dailyu, m15} file paths."""
    idx = {}
    for f in (TMS / "daily-600-stocks-20y").glob("*.csv"): idx.setdefault(f.stem, {})["daily20"] = f
    for f in (TMS / "daily-universe").glob("*.csv"): idx.setdefault(f.stem.split("_", 1)[-1], {})["dailyu"] = f
    for f in (TMS / "15min").glob("*.csv"): idx.setdefault(f.stem.split("_", 1)[-1], {})["m15"] = f
    return idx

@lru_cache(maxsize=64)
def daily(t):
    p = tms_index().get(t)
    if not p: return None
    df = None
    if "daily20" in p:
        df = pd.read_csv(p["daily20"], parse_dates=["date"]).set_index("date"); df["volume"] = float("nan")
    if "dailyu" in p:
        u = pd.read_csv(p["dailyu"], parse_dates=["date"]).set_index("date")
        if df is None: df = u
        else: df["volume"] = u["volume"].reindex(df.index)  # volume only where universe file has it
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    df.index = df.index.tz_localize("UTC")
    return df[~df.index.duplicated()]

@lru_cache(maxsize=64)
def m15(t):
    p = tms_index().get(t)
    if not p or "m15" not in p: return None
    df = pd.read_csv(p["m15"], parse_dates=["datetime_ct"]).set_index("datetime_ct").sort_index()
    return df[["open", "high", "low", "close", "volume"]]  # naive US/Central

@lru_cache(maxsize=256)
def stock_bars(t, tf):
    if tf in ("D", "1d"): return daily(t)
    if tf in ("W", "1w", "M"):
        d = daily(t)
        if d is None: return None
        return d.resample("W-MON" if tf != "M" else "MS", label="left", closed="left").agg(AGG).dropna(subset=["open"])
    if tf in INTRA:
        d = m15(t)
        if d is None: return None
        n = INTRA[tf]
        if n != 15:
            d = d.resample(f"{n}min", offset="30min").agg(AGG).dropna(subset=["open"])
        d = d.copy()
        d.index = d.index.tz_localize("America/Chicago", ambiguous="NaT", nonexistent="NaT")
        d = d[d.index.notna()]
        d.index = d.index.tz_convert("UTC")
        return d
    return None

def norm(df):
    df = df.rename(columns={c: str(c).lower() for c in df.columns})
    return df[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "close"])

@lru_cache(maxsize=16)
def fut_1m(sym):
    return norm(pd.read_parquet(FUT / f"{sym}_1m.parquet")).sort_index()

@lru_cache(maxsize=64)
def fut_bars(sym, rule):
    d = fut_1m(sym)
    if rule == "1min": return d
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    kw = {"label": "left", "closed": "left"}
    r = d.resample(rule, **kw).agg(agg).dropna(subset=["open"])
    if rule in ("1D", "W-MON"):
        r.index = r.index.tz_localize(None).tz_localize("UTC")
    return r

def get_bars(ticker, tf, frm, to, limit):
    t = ticker.upper()
    df = None
    if t in FUTS and tf in FUT_RULE: df = fut_bars(t, FUT_RULE[tf])
    else: df = stock_bars(t, tf)
    if df is None: return []
    ms = df.index.astype("int64") // 1_000_000 if str(df.index.dtype).endswith("[ns, UTC]") else df.index.map(lambda x: int(x.timestamp()*1000))
    ms = pd.Series(ms, index=df.index)
    m = pd.Series(True, index=df.index)
    if frm: m &= ms >= frm
    if to: m &= ms <= to
    sel = df[m.values]; selms = ms[m.values]
    if limit: sel, selms = sel.iloc[-limit:], selms.iloc[-limit:]
    return [{"time": int(a), "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v) if v == v else 0.0}
            for a, o, h, l, c, v in zip(selms, sel.open, sel.high, sel.low, sel.close, sel.volume)]

def symbols():
    out = [{"ticker": s, "description": f"{s} futures (continuous, 1m)", "type": "futures"} for s in FUTS]
    for t, p in tms_index().items():
        if t not in FUTS: out.append({"ticker": t, "description": t, "type": "stock", "prefix": "NASDAQ"})
    return sorted(out, key=lambda x: x["ticker"])

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/symbols": body = symbols()
            elif u.path == "/bars":
                body = get_bars(q["ticker"], q.get("tf", "D"), int(q["from"]) if q.get("from") else None,
                                int(q["to"]) if q.get("to") else None, int(q["limit"]) if q.get("limit") else None)
            else: self.send_error(404); return
            data = json.dumps(body).encode(); code = 200
        except Exception as e:
            data = json.dumps({"error": str(e)}).encode(); code = 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers(); self.wfile.write(data)

if __name__ == "__main__":
    print("data server on :8787", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8787), H).serve_forever()
