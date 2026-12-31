import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ACCOUNT_USD = float(os.getenv("ACCOUNT_USD", "10000"))
STOP_PCT = 0.07
RISK_PCT = 0.01
MAX_POS_USD = ACCOUNT_USD * RISK_PCT / STOP_PCT
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MinerviniBot/1.0)"}

CORE_INFRA_US = [
    "VRT", "ETN", "GEV", "CEG", "VST", "PWR",
    "EQIX", "DLR", "ANET", "SMCI",
    "NVDA", "AVGO", "MU", "MRVL", "OKLO",
]
CYBER_US = ["FTNT", "ZS", "OKTA", "S", "CHKP", "AKAM"]
EXTRA_TICKERS = list(dict.fromkeys(CORE_INFRA_US + CYBER_US))


def normalize_ticker(t):
    return str(t).strip().upper().replace(".", "-")


def fetch_wikipedia_tickers(url, table_idx_candidates, col_candidates):
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        tables = pd.read_html(io.StringIO(r.text))
        for idx in table_idx_candidates:
            if idx < len(tables):
                df = tables[idx]
                for col in col_candidates:
                    if col in df.columns:
                        return [normalize_ticker(x) for x in df[col].dropna().tolist()]
        for df in tables:
            for col in col_candidates:
                if col in df.columns and len(df) >= 90:
                    return [normalize_ticker(x) for x in df[col].dropna().tolist()]
    except Exception as e:
        print("[WARN] Wikipedia fetch failed:", url, e)
    return []


def get_universe():
    sp500 = fetch_wikipedia_tickers(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        [0],
        ["Symbol", "Ticker"],
    )
    ndx100 = fetch_wikipedia_tickers(
        "https://en.wikipedia.org/wiki/Nasdaq-100",
        [4, 3, 5],
        ["Ticker", "Symbol"],
    )
    merged = list(dict.fromkeys(sp500 + ndx100 + [normalize_ticker(x) for x in EXTRA_TICKERS]))
    print("Universe: S&P500=%d, NDX100=%d, Total=%d" % (len(sp500), len(ndx100), len(merged)))
    return merged


def get_last_spy_trade_date():
    spy = yf.download("SPY", period="10d", interval="1d", auto_adjust=True, progress=False)
    if spy is None or spy.empty:
        return None
    return pd.to_datetime(spy.index[-1]).strftime("%Y-%m-%d")


def is_us_holiday_duplicate(last_trade_date):
    if not last_trade_date:
        return False
    us_today = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
    last_dt = datetime.strptime(last_trade_date, "%Y-%m-%d")
    today_dt = datetime.strptime(us_today, "%Y-%m-%d")
    return today_dt.weekday() < 5 and (today_dt - last_dt).days >= 2


def extract_ohlcv(batch_df, ticker, single):
    if single:
        df = batch_df.copy()
    else:
        if not isinstance(batch_df.columns, pd.MultiIndex):
            return None
        if ticker in batch_df.columns.get_level_values(0):
            df = batch_df[ticker].copy()
        elif ticker in batch_df.columns.get_level_values(-1):
            df = batch_df.xs(ticker, axis=1, level=-1).copy()
        else:
            return None
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in df.columns for c in needed):
        return None
    return df[needed].dropna()


def calc_rsi(close_series, period=14):
    delta = close_series.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    val = rsi.iloc[-1]
    return float(val) if pd.notna(val) else 50.0


def analyze_ticker(ticker, df):
    if df is None or len(df) < 220:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    price = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) >= 2 else price
    if price <= 0:
        return None
    chg_pct = (price / prev - 1.0) * 100.0 if prev > 0 else 0.0

    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma150 = float(close.rolling(150).mean().iloc[-1])
    ma200_series = close.rolling(200).mean()
    ma200 = float(ma200_series.iloc[-1])
    ma200_prev = float(ma200_series.iloc[-21])

    high_52w = float(high.iloc[-252:].max())
    low_52w = float(low.iloc[-252:].min())
    from_high = (price / high_52w - 1.0) * 100.0

    vol_20_avg = float(vol.iloc[-21:-1].mean())
    vol_ratio = float(vol.iloc[-1]) / vol_20_avg if vol_20_avg > 0 else 0.0
    prev_20_high = float(high.iloc[-21:-1].max())
    rsi = calc_rsi(close, 14)

    trend_ok = (
        price > ma50 > ma150 > ma200
        and ma200 > ma200_prev
        and price >= low_52w * 1.25
        and price >= high_52w * 0.75
    )

    rng10 = float((high.iloc[-10:].max() - low.iloc[-10:].min()) / price)
    rng30 = float((high.iloc[-30:].max() - low.iloc[-30:].min()) / price)
    vcp_ok = rng10 < 0.12 and (rng10 <= rng30 * 0.75 or rng10 < 0.08)
    breakout_ok = trend_ok and (price > prev_20_high) and (vol_ratio >= 1.3)

    if breakout_ok:
        tag = "돌파"
        dash_status = "BREAKOUT"
        reason = "거래량 %.1f배를 싣고 20일 고점을 돌파한 자리" % vol_ratio
    elif trend_ok and vcp_ok:
        tag = "수축중"
        dash_status = "WATCH"
        reason = "상승추세 유지 중, 변동성이 줄어 돌파 대기"
    elif trend_ok:
        tag = "추세통과"
        dash_status = "WATCH"
        reason = "정배열 상승추세 통과, 진입 자리 관찰 중"
    else:
        tag = "제외"
        dash_status = "WEAK"
        reason = "추세 기준 미달 구간, 관망 권장"

    stop_price = price * (1.0 - STOP_PCT)
    shares = int(MAX_POS_USD // price) if price > 0 else 0
    pos_usd = shares * price

    hist_df = close.iloc[-60:]
    history = [
        {"date": pd.to_datetime(idx).strftime("%Y-%m-%d"), "close": round(float(val), 2)}
        for idx, val in hist_df.items()
    ]

    return {
        "ticker": ticker,
        "price": price,
        "chgPct": round(chg_pct, 2),
        "from_high": from_high,
        "vol_ratio": vol_ratio,
        "rsi": round(rsi, 1),
        "stop_price": stop_price,
        "shares": shares,
        "pos_usd": pos_usd,
        "tag": tag,
        "dash_item": {
            "ticker": ticker,
            "name": ticker,
            "market": "US",
            "status": dash_status,
            "price": round(price, 2),
            "chgPct": round(chg_pct, 2),
            "rsi": round(rsi, 1),
            "volRatio": round(vol_ratio, 2),
            "stopPct": 7,
            "targetPct": 15,
            "reason": reason,
            "history": history,
        },
    }


def save_dashboard_us(us_items, path="data/latest.json"):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    kst_now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")
    data["updatedAt"] = kst_now
    data["usInfra"] = us_items
    data.setdefault("krInfra", [])
    data.setdefault("etfStatus", [])
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def send_telegram(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram secrets missing. Printing output:")
        print(text)
        return

    url = "https://api.telegram.org/bot" + TELEGRAM_TOKEN + "/sendMessage"
    max_len = 3800
    chunks = []
    cur = ""
    for line in text.splitlines(True):
        if len(cur) + len(line) > max_len:
            chunks.append(cur)
            cur = line
        else:
            cur += line
    if cur:
        chunks.append(cur)

    for idx, chunk in enumerate(chunks, 1):
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "disable_web_page_preview": True},
            timeout=20,
        )
        if not resp.ok:
            raise RuntimeError("Telegram failed chunk %d: %s %s" % (idx, resp.status_code, resp.text))
        time.sleep(0.3)


def format_item(r):
    return (
        "• %s  $%.2f (고점대비 %+.1f%%)\n"
        "  거래량 %.2f배 | 손절 $%.2f (-%d%%)\n"
        "  권장 %d주 (약 $%s)"
        % (
            r["ticker"],
            r["price"],
            r["from_high"],
            r["vol_ratio"],
            r["stop_price"],
            int(STOP_PCT * 100),
            r["shares"],
            "{:,.0f}".format(r["pos_usd"]),
        )
    )


def main():
    last_trade_date = get_last_spy_trade_date()
    if os.getenv("FORCE_RUN", "0") != "1" and is_us_holiday_duplicate(last_trade_date):
        print("Skipping duplicate US holiday scan (last SPY date: %s)" % last_trade_date)
        return

    tickers = get_universe()
    results = []
    failed = 0
    batch_size = 60

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        single = len(batch) == 1
        try:
            data = yf.download(
                batch,
                period="15mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print("[WARN] Batch download error:", e)
            failed += len(batch)
            continue

        if data is None or data.empty:
            failed += len(batch)
            continue

        for t in batch:
            try:
                ohlcv = extract_ohlcv(data, t, single=single)
                res = analyze_ticker(t, ohlcv)
                if res is None:
                    failed += 1
                else:
                    results.append(res)
            except Exception:
                failed += 1

    breakouts = sorted([r for r in results if r["tag"] == "돌파"], key=lambda x: x["vol_ratio"], reverse=True)
    vcps = sorted([r for r in results if r["tag"] == "수축중"], key=lambda x: x["vol_ratio"], reverse=True)
    trends = [r for r in results if r["tag"] == "추세통과"]
    excluded = [r for r in results if r["tag"] == "제외"]

    infra_map = {r["ticker"]: r for r in results if r["ticker"] in CORE_INFRA_US}
    infra_res = [infra_map[t] for t in CORE_INFRA_US if t in infra_map]

    # 대시보드 JSON 병합 저장 (고정 인프라 15 + 돌파 전체 + 상위 수축중, 최대 40개)
    seen = set()
    us_dash_items = []
    for r in infra_res + breakouts + vcps:
        if r["ticker"] in seen:
            continue
        seen.add(r["ticker"])
        us_dash_items.append(r["dash_item"])
        if len(us_dash_items) >= 40:
            break
    save_dashboard_us(us_dash_items)

    date_str = last_trade_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [
        "[미너비니 S&P500+나스닥100] %s 마감 기준" % date_str,
        "스캔: %d종목 | 운용금 $%s / 손절 -%d%%" % (len(tickers), "{:,.0f}".format(ACCOUNT_USD), int(STOP_PCT * 100)),
    ]

    if infra_res:
        lines.extend(["", "[US AI 인프라·데이터·전력 상시 체크]"])
        for r in infra_res:
            lines.append("• %s $%.2f (%+.1f%%) | %s" % (r["ticker"], r["price"], r["from_high"], r["tag"]))

    lines.extend(["", "1) 매수후보 · 돌파 (%d개)" % len(breakouts), "(상승추세 + 20일 고점 돌파 + 거래량 1.3배↑)"])
    if breakouts:
        for r in breakouts:
            lines.append(format_item(r))
    else:
        lines.append("• 오늘은 없음")

    lines.extend(["", "2) 관심 · 수축중 VCP (%d개)" % len(vcps), "(상승추세 + 흔들림 축소, 돌파 대기)"])
    for r in vcps[:20]:
        lines.append(format_item(r))
    if len(vcps) > 20:
        rest = ", ".join(r["ticker"] for r in vcps[20:])
        lines.append("  외 %d개: %s" % (len(vcps) - 20, rest))

    lines.extend([
        "",
        "요약: 돌파 %d | 수축중 %d | 추세통과 %d | 제외 %d | 실패 %d"
        % (len(breakouts), len(vcps), len(trends), len(excluded), failed),
    ])

    message = "\n".join(lines)
    print(message)
    send_telegram(message)


if __name__ == "__main__":
    main()
