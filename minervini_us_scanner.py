import os
import time
from datetime import datetime
import requests
import yfinance as yf

TICKERS = [
    # AI · 반도체 · 빅테크
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "QCOM",
    "MU", "MRVL", "KLAC", "LRCX", "AMAT", "ASML", "TSM", "ARM", "ANET", "SMCI",
    # 소프트웨어 · 클라우드 · 보안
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

ACCOUNT_USD = 10000   # 예시 운용금 ($10,000) - 본인 기준으로 수정
RISK_PCT = 0.01       # 1회 손절 시 최대 손실 비율 (계좌의 1%)
STOP_PCT = 0.07       # 기본 손절선 (-7%)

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
    requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": text[:4000]},
        timeout=15,
    )

results, failed = [], []
for t in TICKERS:
    r = analyze(t)
    if r:
        results.append(r)
    else:
        failed.append(t)
    time.sleep(0.3)

results.sort(key=lambda x: (x["rank"], -x["vol_ratio"]))
b_list = [r for r in results if r["rank"] == 1]
w_list = [r for r in results if r["rank"] == 2]
t_list = [r for r in results if r["rank"] == 3]
e_count = sum(1 for r in results if r["rank"] == 4)

today_str = datetime.now().strftime("%Y-%m-%d")
lines = [
    f"[미너비니 미국주식 리포트] {today_str}",
    f"기준: 운용금 ${ACCOUNT_USD:,} / 1회 리스크 {RISK_PCT*100:.0f}% / 손절 -{STOP_PCT*100:.0f}%",
    "",
    f"1) 매수후보 · 돌파 ({len(b_list)}개)",
    "(상승추세 + 20일 고점 돌파 + 거래량 1.3배↑)",
]
if b_list:
    lines.extend(fmt_item(r) for r in b_list)
else:
    lines.append("• 오늘은 없음")

lines.extend([
    "",
    f"2) 관심 · 수축중 VCP ({len(w_list)}개)",
    "(상승추세 + 흔들림 축소, 돌파 대기)",
])
if w_list:
    lines.extend(fmt_item(r) for r in w_list[:8])
    if len(w_list) > 8:
        lines.append(f"  외 {len(w_list)-8}개 더 있음")
else:
    lines.append("• 오늘은 없음")

lines.extend([
    "",
    f"3) 추세통과 참고 ({len(t_list)}개)",
])
if t_list:
    lines.append("• " + ", ".join(r["ticker"] for r in t_list[:15]))
    if len(t_list) > 15:
        lines.append(f"  외 {len(t_list)-15}개")
else:
    lines.append("• 없음")

lines.extend([
    "",
    f"요약: 돌파 {len(b_list)} | 수축중 {len(w_list)} | 추세통과 {len(t_list)} | 제외 {e_count} | 실패 {len(failed)}",
])
if failed:
    lines.append("조회 실패: " + ", ".join(failed))

send_telegram("\n".join(lines))
