import io
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import yfinance as yf

# ===== 설정 =====
ACCOUNT_USD = float(os.getenv("ACCOUNT_USD", "10000"))
STOP_PCT = 0.07          # 손절 -7%
RISK_PCT = 0.01          # 1회 매매 최대 계좌 리스크 1%
MAX_POS_USD = ACCOUNT_USD * RISK_PCT / STOP_PCT  # $10,000 기준 약 $1,428
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MinerviniBot/1.0)"}

# 미국 AI 인프라 · 데이터센터 · 전력 핵심 (신호 없어도 매일 상시 표시)
CORE_INFRA_US = [
    "VRT", "ETN", "GEV", "CEG", "VST", "PWR",   # 전력·냉각·인프라
    "EQIX", "DLR", "ANET", "SMCI",              # 데이터센터·네트워크
    "NVDA", "AVGO", "MU", "MRVL", "OKLO",       # AI 칩·원전
]
CYBER_US = ["FTNT", "ZS", "OKTA", "S", "CHKP", "AKAM"]
EXTRA_TICKERS = list(dict.fromkeys(CORE_INFRA_US + CYBER_US))


def normalize_ticker(t: str) -> str:
    return str(t).strip().upper().replace(".", "-")


def fetch_wikipedia_tickers(url: str, table_idx_candidates, col_candidates):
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
        print(f"[WARN] Wikipedia fetch failed ({url}): {e}")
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
    print(f"Universe: S&P500={len(sp500)}, NDX100={len(ndx100)}, Total={len(merged)}")
    return merged


def get_last_spy_trade_date():
    spy = yf.download("SPY", period="10d", interval="1d", auto_adjust=True, progress=False)
    if spy is None or spy.empty:
        return None
    return pd.to_datetime(spy.index[-1]).strftime("%Y-%m-%d")


def is_us_holiday_duplicate(last_trade_date: str) -> bool:
    if not last_trade_date:
        return False
    # 미국 동부시간(UTC-5) 기준 날짜와 SPY 최종 거래일 비교
    us_today = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
    last_dt = datetime.strptime(last_trade_date, "%Y-%m-%d")
    today_dt = datetime.strptime(us_today, "%Y-%m-%d")
    gap_days = (today_dt - last_dt).days
    # 평일(월~금)인데 SPY 마지막 거래일이 2일 이상 전이면 휴장일 중복 스킵
    return today_dt.weekday() < 5 and gap_days >= 2


def extract_ohlcv(batch_df: pd.DataFrame, ticker: str, single: bool):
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


def analyze_ticker(ticker: str, df: pd.DataFrame):
    if df is None or len(df) < 220:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    price = float(close.iloc[-1])
    if price <= 0:
        return None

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

    # 미너비니 추세 템플릿
    trend_ok = (
        price > ma50 > ma150 > ma200
        and ma200 > ma200_prev
        and price >= low_52w * 1.25
        and price >= high_52w * 0.75
    )

    # 변동성 수축(VCP) 간이 판별
    rng10 = float((high.iloc[-10:].max() - low.iloc[-10:].min()) / price)
    rng30 = float((high.iloc[-30:].max() - low.iloc[-30:].min()) / price)
    vcp_ok = rng10 < 0.12 and (rng10 <= rng30 * 0.75 or rng10 < 0.08)

    breakout_ok = trend_ok and (price > prev_20_high) and (vol_ratio >= 1.3)

    if breakout_ok:
        tag = "돌파"
    elif trend_ok and vcp_ok:
        tag = "수축중"
    elif trend_ok:
        tag = "추세통과"
    else:
        tag = "제외"

    stop_price = price * (1.0 - STOP_PCT)
    shares = int(MAX_POS_USD // price) if price > 0 else 0
    pos_usd = shares * price

    return {
        "ticker": ticker,
        "price": price,
        "from_high": from_high,
        "vol_ratio": vol_ratio,
        "stop_price": stop_price,
        "shares": shares,
        "pos_usd": pos_usd,
        "tag": tag,
    }


def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing. Printing output:\n")
        print(text)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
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

    for i, chunk in enumerate(chunks, 1):
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "disable_web_page_preview": True},
            timeout=20,
        )
        if not resp.ok:
            raise RuntimeError(f"Telegram send failed (chunk {i}/{len(chunks)}): {resp.status_code} {resp.text}")
        time.sleep(0.3)


def format_item(r: dict) -> str:
    return (
        f"• {r['ticker']}  ${r['price']:.2f} (고점대비 {r['from_high']:+.1f}%)\n"
        f"  거래량 {r['vol_ratio']:.2f}배 | 손절 ${r['stop_price']:.2f} (-{int(STOP_PCT*100)}%)\n"
        f"  권장 {r['shares']}주 (약 ${r['pos_usd']:,.0f})"
    )


def main():
    last_trade_date = get_last_spy_trade_date()
    if os.getenv("FORCE_RUN", "0") != "1" and is_us_holiday_duplicate(last_trade_date):
        print(f"Skipping duplicate US holiday scan (last SPY date: {last_trade_date})")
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
            print(f"[WARN] Batch {i} download error: {e}")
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

    date_str = last_trade_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [
        f"[미너비니 S&P500+나스닥100] {date_str} 마감 기준",
        f"스캔: {len(tickers)}종목 | 운용금 ${ACCOUNT_USD:,.0f} / 손절 -{int(STOP_PCT*100)}%",
    ]

    if infra_res:
        lines.extend(["", "[US AI 인프라·데이터·전력 상시 체크]"])
        for r in infra_res:
            lines.append(f"• {r['ticker']} ${r['price']:.2f} ({r['from_high']:+.1f}%) | {r['tag']}")

    lines.extend(["", f"1) 매수후보 · 돌파 ({len(breakouts)}개)", "(상승추세 + 20일 고점 돌파 + 거래량 1.3배↑)"])
    if breakouts:
        for r in breakouts:
            lines.append(format_item(r))
    else:
        lines.append("• 오늘은 없음")

    lines.extend(["", f"2) 관심 · 수축중 VCP ({len(vcps)}개)", "(상승추세 + 흔들림 축소, 돌파 대기)"])
    for r in vcps[:20]:
        lines.append(format_item(r))
    if len(vcps) > 20:
        rest = ", ".join(r["ticker"] for r in vcps[20:])
        lines.append(f"  외 {len(vcps) - 20}개: {rest}")

    lines.extend([
        "",
        f"요약: 돌파 {len(breakouts)} | 수축중 {len(vcps)} | 추세통과 {len(trends)} | 제외 {len(excluded)} | 실패 {failed}",
    ])

    message = "\n".join(lines)
    print(message)
    send_telegram(message)


if __name__ == "__main__":
    main()
