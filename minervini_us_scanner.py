import io
import os
import time
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import yfinance as yf

ACCOUNT_USD = 10000   # 본인 운용금($)으로 수정
RISK_PCT = 0.01       # 1회 손절 시 최대 손실 비율 (계좌의 1%)
STOP_PCT = 0.07       # 기본 손절선 (-7%)
CORE_INFRA_US = [
    "VRT", "ETN", "GEV", "CEG", "VST", "PWR",   # 전력·냉각·인프라
    "EQIX", "DLR", "ANET", "SMCI",              # 데이터센터·네트워크
    "NVDA", "AVGO", "MU", "MRVL", "OKLO",       # AI 칩·원전
]
EXTRA_TICKERS = list(set(CORE_INFRA_US + ["FTNT", "ZS", "OKTA", "S", "CHKP", "AKAM"]))

def get_index_tickers() -> list[str]:
    headers = {"User-Agent": "Mozilla/5.0"}
    tickers = set(EXTRA_TICKERS)
    try:
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=15)
        sp500 = pd.read_html(io.StringIO(r.text))[0]["Symbol"].tolist()
        tickers.update(str(t).strip().replace(".", "-") for t in sp500)
    except Exception as e:
        print("S&P500 목록 조회 실패:", e)
    try:
        r = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=15)
        tables = pd.read_html(io.StringIO(r.text))
        for tbl in tables:
            for col in ("Ticker", "Symbol"):
                if col in tbl.columns and len(tbl) >= 90:
                    tickers.update(str(t).strip().replace(".", "-") for t in tbl[col].tolist())
                    break
    except Exception as e:
        print("Nasdaq100 목록 조회 실패:", e)
    return sorted(t for t in tickers if t and t != "nan")

def is_us_market_closed_today() -> tuple[bool, str]:
    spy = yf.download("SPY", period="10d", auto_adjust=True, progress=False)
    if spy.empty:
        return False, ""
    last_trade_date = spy.index[-1].strftime("%Y-%m-%d")
    expected_us_date = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
    return last_trade_date < expected_us_date, last_trade_date

def analyze_df(ticker: str, df: pd.DataFrame):
    if df is None or df.empty:
        return None
    df = df.dropna(subset=["Close"])
    if len(df) < 220:
        return None
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    vol = df["Volume"].squeeze()

    ma50 = close.rolling(50).mean()
    ma150 = close.rolling(150).mean()
    ma200 = close.rolling(200).mean()
    price = float(close.iloc[-1])
    high_52w = float(close.max())
    low_52w = float(close.min())

    trend_ok = all([
        price > float(ma150.iloc[-1]) and price > float(ma200.iloc[-1]),
        float(ma150.iloc[-1]) > float(ma200.iloc[-1]),
        float(ma200.iloc[-1]) > float(ma200.iloc[-21]),
        float(ma50.iloc[-1]) > float(ma150.iloc[-1]) and float(ma50.iloc[-1]) > float(ma200.iloc[-1]),
        price > float(ma50.iloc[-1]),
        price >= low_52w * 1.30,
        price >= high_52w * 0.75,
    ])
    amp_10 = (high.iloc[-11:-1].max() - low.iloc[-11:-1].min()) / close.iloc[-2]
    amp_40 = (high.iloc[-51:-11].max() - low.iloc[-51:-11].min()) / close.iloc[-12]
    vcp_tight = float(amp_10) < float(amp_40) * 0.75

    pivot_20 = float(high.iloc[-21:-1].max())
    avg_vol_20 = float(vol.iloc[-21:-1].mean())
    vol_ratio = float(vol.iloc[-1]) / avg_vol_20 if avg_vol_20 > 0 else 0
    breakout = (price > pivot_20) and (vol_ratio >= 1.3)

    from_high = (price / high_52w - 1) * 100
    stop_price = price * (1 - STOP_PCT)
    qty = int((ACCOUNT_USD * RISK_PCT) // (price - stop_price))
    buy_amt = price * qty

    if trend_ok and breakout:
        tag, rank = "매수후보(돌파)", 1
    elif trend_ok and vcp_tight:
        tag, rank = "관심(수축중)", 2
    elif trend_ok:
        tag, rank = "추세통과", 3
    else:
        tag, rank = "제외", 4

    return {
        "ticker": ticker, "price": price, "from_high": from_high,
        "vol_ratio": vol_ratio, "stop": stop_price, "qty": qty,
        "buy_amt": buy_amt, "tag": tag, "rank": rank,
    }

def fmt_item(r):
    return (
        f"• {r['ticker']}  ${r['price']:.2f} (고점대비 {r['from_high']:+.1f}%)\n"
        f"  거래량 {r['vol_ratio']:.2f}배 | 손절 ${r['stop']:.2f} (-7%)\n"
        f"  권장 {r['qty']}주 (약 ${r['buy_amt']:,.0f})"
    )

def send_telegram(text: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(text)
        return
    for i in range(0, len(text), 3800):
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text[i:i+3800]},
            timeout=15,
        )

def main():
    closed, last_date = is_us_market_closed_today()
    if os.getenv("GITHUB_EVENT_NAME") == "schedule" and closed:
        print(f"미국장 휴장일 감지 ({last_date}) -> 알림 건너뜀")
        return

    tickers = get_index_tickers()
    print(f"대상 종목 수: {len(tickers)}개")

    results, failed = [], []
    batch_size = 80
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i+batch_size]
        try:
            data = yf.download(batch, period="1y", auto_adjust=True, group_by="ticker", threads=True, progress=False)
        except Exception:
            failed.extend(batch)
            continue
        for t in batch:
            try:
                sub = data[t] if len(batch) > 1 else data
                r = analyze_df(t, sub)
                if r:
                    results.append(r)
                else:
                    failed.append(t)
            except Exception:
                failed.append(t)
        time.sleep(1.0)

    results.sort(key=lambda x: (x["rank"], -x["vol_ratio"]))
    b_list = [r for r in results if r["rank"] == 1]
    w_list = [r for r in results if r["rank"] == 2]
    t_count = sum(1 for r in results if r["rank"] == 3)
    e_count = sum(1 for r in results if r["rank"] == 4)

    date_label = last_date or datetime.now().strftime("%Y-%m-%d")
    lines = [
        f"[미너비니 S&P500+나스닥100] {date_label} 마감 기준",
        f"스캔: {len(tickers)}종목 | 운용금 ${ACCOUNT_USD:,} / 손절 -{STOP_PCT*100:.0f}%",
        "",
        f"1) 매수후보 · 돌파 ({len(b_list)}개)",
        "(상승추세 + 20일 고점 돌파 + 거래량 1.3배↑)",
    ]
    lines.extend(fmt_item(r) for r in b_list) if b_list else lines.append("• 오늘은 없음")

    lines.extend([
        "",
        f"2) 관심 · 수축중 VCP ({len(w_list)}개)",
        "(상승추세 + 흔들림 축소, 돌파 대기)",
    ])
    if w_list:
        lines.extend(fmt_item(r) for r in w_list[:20])
        if len(w_list) > 20:
            lines.append(f"  외 {len(w_list)-20}개: " + ", ".join(r["ticker"] for r in w_list[20:]))
    else:
        lines.append("• 오늘은 없음")

    lines.extend([
        "",
        f"요약: 돌파 {len(b_list)} | 수축중 {len(w_list)} | 추세통과 {t_count} | 제외 {e_count} | 실패 {len(failed)}",
    ])
    send_telegram("\n".join(lines))

if __name__ == "__main__":
    main()

    infra_res = [r for r in results if r["ticker"] in CORE_INFRA_US]
    if infra_res:
        lines.extend(["", "[US AI 인프라·데이터·전력 상시 체크]"])
        for r in infra_res:
            lines.append(f"• {r['ticker']} ${r['price']:.2f} ({r['from_high']:+.1f}%) | {r['tag']}")
