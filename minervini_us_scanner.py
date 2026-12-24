import os
import time
from datetime import datetime
import requests
import yfinance as yf

TICKERS = [
    # AI · 반도체 · 빅테크
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "QCOM",
    "MU", "MRVL", "KLAC", "LRCX", "AMAT", "ASML", "TSM", "ARM", "ANET", "SMCI",
    # 소프트웨어 · 클라우드 · 보안 (6개 추가 반영)
    "PLTR", "CRM", "NOW", "ADBE", "ORCL", "INTU", "CRWD", "PANW", "SNOW", "NET",
    "DDOG", "SHOP", "APP", "AXON", "MELI",
    "FTNT", "ZS", "OKTA", "S", "CHKP", "AKAM",
    # 소비재 · 플랫폼 · 모빌리티
    "NFLX", "UBER", "ABNB", "COST", "WMT", "HD", "LULU", "CMG", "NKE", "BKNG",
    # 헬스케어 · 바이오
    "LLY", "NVO", "UNH", "ISRG", "VRTX", "REGN",
    # 금융 · 결제 · 산업 · 에너지
    "JPM", "V", "MA", "GS", "COIN", "HOOD", "GE", "CAT", "ETN", "CEG",
]

ACCOUNT_USD = 10000
RISK_PCT = 0.01
STOP_PCT = 0.07

def fetch_data(ticker: str):
    for _ in range(2):
        try:
            df = yf.download(ticker, period="1y", auto_adjust=True, progress=False)
            if not df.empty and len(df) >= 220:
                return df
        except Exception:
            pass
        time.sleep(0.8)
    return None

def analyze(ticker: str):
    df = fetch_data(ticker)
    if df is None:
        return None
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    vol = df["Volume"].squeeze()

    ma50 = close.rolling(50).mean()
    ma150 = close.rolling(150).mean()
    ma200 = close.rolling(200).mean()
    price = float(close.iloc[-1])

    trend_ok = all([
        price > float(ma150.iloc[-1]) and price > float(ma200.iloc[-1]),
        float(ma150.iloc[-1]) > float(ma200.iloc[-1]),
        float(ma200.iloc[-1]) > float(ma200.iloc[-21]),
        float(ma50.iloc[-1]) > float(ma150.iloc[-1]) and float(ma50.iloc[-1]) > float(ma200.iloc[-1]),
        price > float(ma50.iloc[-1]),
        price >= float(close.min()) * 1.30,
        price >= float(close.max()) * 0.75,
    ])
    amp_10 = (high.iloc[-11:-1].max() - low.iloc[-11:-1].min()) / close.iloc[-2]
    amp_40 = (high.iloc[-51:-11].max() - low.iloc[-51:-11].min()) / close.iloc[-12]
    vcp_tight = float(amp_10) < float(amp_40) * 0.75

    pivot_20 = float(high.iloc[-21:-1].max())
    avg_vol_20 = float(vol.iloc[-21:-1].mean())
    vol_ratio = float(vol.iloc[-1]) / avg_vol_20 if avg_vol_20 > 0 else 0
    breakout = (price > pivot_20) and (vol_ratio >= 1.3)

    stop_price = price * (1 - STOP_PCT)
    qty = int((ACCOUNT_USD * RISK_PCT) // (price - stop_price))

    if trend_ok and breakout:
        tag, rank = "매수후보(돌파)", 1
    elif trend_ok and vcp_tight:
        tag, rank = "관심(수축중)", 2
    elif trend_ok:
        tag, rank = "추세통과", 3
    else:
        tag, rank = "제외", 4

    return {"ticker": ticker, "price": price, "vol_ratio": vol_ratio,
            "stop": stop_price, "qty": qty, "tag": tag, "rank": rank}

def send_telegram(text: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(text)
        return
    requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": text},
        timeout=15,
    )

results = []
for t in TICKERS:
    r = analyze(t)
    if r:
        results.append(r)
    time.sleep(0.3)

results.sort(key=lambda x: (x["rank"], -x["vol_ratio"]))
b_list = [r for r in results if r["rank"] == 1]
w_list = [r for r in results if r["rank"] == 2]

lines = [f"[미너비니 미국주식] {datetime.now().strftime('%m/%d')} 스캔 ({len(TICKERS)}종목)"]
lines.append("\n[매수후보 · 돌파]")
if b_list:
    for r in b_list:
        lines.append(f"- {r['ticker']} ${r['price']:.2f} | 거래량 {r['vol_ratio']:.2f}x | 손절 ${r['stop']:.2f} | 권장 {r['qty']}주")
else:
    lines.append("- 없음")

lines.append("\n[관심 · 수축중(VCP)]")
if w_list[:10]:
    for r in w_list[:10]:
        lines.append(f"- {r['ticker']} ${r['price']:.2f} | 손절 ${r['stop']:.2f}")
else:
    lines.append("- 없음")

send_telegram("\n".join(lines))
