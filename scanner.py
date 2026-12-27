import json, time, datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, FinanceDataReader as fdr

BASE_DIR = Path(__file__).resolve().parent
CACHE_FILE = BASE_DIR / "logs" / "scan_cache.json"
OUT_FILE = BASE_DIR / "data.json"

def calc_rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/p, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/p, adjust=False).mean()
    return 100 - (100 / (1 + g / l.replace(0, np.nan)))

def fetch_df(code, start, retries=3):
    for attempt in range(1, retries + 1):
        try:
            df = fdr.DataReader(code, start)
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
        time.sleep(0.8 * attempt)
    return None

def analyze_stock(code, name, market, df):
    if df is None or len(df) < 260:
        return None
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in df.columns for c in cols):
        return None
    d = df.sort_index().copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=cols)
    if len(d) < 260:
        return None
    c, o, l, v = d["Close"], d["Open"], d["Low"], d["Volume"]
    if v.iloc[-1] <= 0 or c.iloc[-2] <= 0:
        return None
    close, open_p, prev_close = float(c.iloc[-1]), float(o.iloc[-1]), float(c.iloc[-2])
    chg_pct = (close / prev_close - 1) * 100
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()
    ma120 = c.rolling(120).mean()
    vol_ma20 = v.rolling(20).mean()
    pv = float(vol_ma20.iloc[-2]) if not pd.isna(vol_ma20.iloc[-2]) else 0.0
    vol_ratio = float(v.iloc[-1]) / pv if pv > 0 else 0.0
    rsi_val = float(calc_rsi(c, 14).iloc[-1])
    if np.isnan(rsi_val):
        rsi_val = 50.0
    low_1y = float(l.iloc[-250:].min())
    rise_from_bottom = (close / low_1y - 1) * 100 if low_1y > 0 else 0.0
    above_120 = (not pd.isna(ma120.iloc[-1])) and (close > float(ma120.iloc[-1]))
    is_bullish = (close > open_p) and (chg_pct >= 3.0)
    price_ok = (close >= 10000) or (chg_pct >= 10.0)
    tags = []
    if price_ok and vol_ratio >= 3.0 and is_bullish and above_120:
        tags.append("여름초입")
    if price_ok and vol_ratio >= 2.0 and is_bullish and (not pd.isna(ma60.iloc[-1])) and close > float(ma60.iloc[-1]):
        tags.append("주봉돌파")
    if price_ok and vol_ratio >= 2.5 and is_bullish and (c.iloc[-2] <= ma120.iloc[-2] * 1.02) and above_120:
        tags.append("120선돌파")
    if rise_from_bottom >= 100.0 or rsi_val >= 70.0:
        tags.append("매도주의")
    if not tags:
        return None
    return {
        "code": code,
        "name": name,
        "market": market,
        "grade": "A 완전통과" if ("여름초입" in tags and vol_ratio >= 5.0) else "B 중간이상",
        "close": int(round(close)),
        "open": int(round(open_p)),
        "chg_pct": round(chg_pct, 2),
        "vol_ratio": round(vol_ratio, 1),
        "rsi": round(rsi_val, 1),
        "rise_from_bottom": round(rise_from_bottom, 1),
        "ma20": int(round(float(ma20.iloc[-1]))) if not pd.isna(ma20.iloc[-1]) else 0,
        "ma60": int(round(float(ma60.iloc[-1]))) if not pd.isna(ma60.iloc[-1]) else 0,
        "ma120": int(round(float(ma120.iloc[-1]))) if not pd.isna(ma120.iloc[-1]) else 0,
        "tags": tags,
    }

def main():
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(ZoneInfo("Asia/Seoul"))
    start = (now - datetime.timedelta(days=650)).strftime("%Y-%m-%d")
    krx = fdr.StockListing("KRX")
    krx = krx[krx["Market"].isin(["KOSPI", "KOSDAQ"])]
    krx = krx[~krx["Name"].str.contains("스팩|ETN|ETF|리츠", na=False)]
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    items, total = [], len(krx)
    for i, (_, r) in enumerate(krx.iterrows(), 1):
        code = str(r["Code"]).zfill(6)
        name = str(r["Name"])
        market = "코스피" if r["Market"] == "KOSPI" else "코스닥"
        if code in cache:
            it = cache[code]
        else:
            df = fetch_df(code, start)
            it = analyze_stock(code, name, market, df)
            cache[code] = it
            time.sleep(0.15)
        if it:
            items.append(it)
        if i % 100 == 0 or i == total:
            CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"{i}/{total} 처리중 (적중 {len(items)})", flush=True)
    items.sort(key=lambda x: (1 if "여름초입" in x["tags"] else 0, x["vol_ratio"]), reverse=True)
    payload = {
        "base_date": now.strftime("%Y-%m-%d"),
        "updated_at": now.strftime("%Y-%m-%d %H:%M 갱신"),
        "scanned_count": total,
        "items": items,
    }
    OUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료: {len(items)}종목 저장", flush=True)

if __name__ == "__main__":
    main()