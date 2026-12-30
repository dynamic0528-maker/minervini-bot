import os
import time
from datetime import datetime
import FinanceDataReader as fdr
import requests
import yfinance as yf

# 연금저축 · IRP 코어 ETF
PENSION_ETFS = [
    ("TIGER 미국S&P500", "360750.KS", "40%"),
    ("TIGER 미국나스닥100", "133690.KS", "20%"),
    ("TIGER 미국배당다우존스", "458730.KS", "25%"),
    ("ACE KRX금현물", "411060.KS", "15%"),
]
IRP_SAFE_ETFS = [
    ("ACE 미국30년국채액티브(H)", "453850.KS", "30% 안전자산"),
]

# 국내 AI 인프라 · 데이터센터 · 전력 핵심 (무조건 상시 표시)
CORE_INFRA_KR = [
    ("HD현대일렉트릭", "267260.KS"),
    ("효성중공업", "298040.KS"),
    ("LS ELECTRIC", "010120.KS"),
    ("일진전기", "103590.KS"),
    ("제룡전기", "033100.KQ"),
    ("LS", "006260.KS"),
    ("대한전선", "001440.KS"),
    ("가온전선", "000500.KS"),
    ("두산에너빌리티", "034020.KS"),
    ("한전KPS", "051600.KS"),
    ("삼성전자", "005930.KS"),
    ("SK하이닉스", "000660.KS"),
    ("한미반도체", "042700.KS"),
    ("이수페타시스", "007660.KS"),
]

def get_kr_universe():
    seen = {code: name for name, code in CORE_INFRA_KR}
    try:
        kospi = fdr.StockListing("KOSPI").sort_values("Marcap", ascending=False).head(120)
        for _, row in kospi.iterrows():
            code = f"{str(row['Code']).zfill(6)}.KS"
            seen.setdefault(code, str(row["Name"]))
    except Exception as e:
        print("KOSPI 조회 실패:", e)
    try:
        kosdaq = fdr.StockListing("KOSDAQ").sort_values("Marcap", ascending=False).head(50)
        for _, row in kosdaq.iterrows():
            code = f"{str(row['Code']).zfill(6)}.KQ"
            seen.setdefault(code, str(row["Name"]))
    except Exception as e:
        print("KOSDAQ 조회 실패:", e)
    return [(name, code) for code, name in seen.items()]

def calc_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))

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
    lines = [f"[연금·IRP·ISA + 국내 전종목 리포트] {datetime.now().strftime('%Y-%m-%d')}"]

    # 1) 연금저축 · IRP 200일선 점검
    lines.append("\n1) 연금저축 · IRP 적립 점검 (200일선)")
    for name, code, target in PENSION_ETFS + IRP_SAFE_ETFS:
        df = yf.download(code, period="1y", auto_adjust=True, progress=False)
        if df.empty or len(df) < 120:
            lines.append(f"• {name}: 조회 실패")
            continue
        close = df["Close"].squeeze()
        price = float(close.iloc[-1])
        ma200 = float(close.rolling(min(200, len(close))).mean().iloc[-1])
        gap = (price / ma200 - 1) * 100
        guide = "추가적립 기회" if price < ma200 else "정액 적립"
        lines.append(f"• {name} ({target}) {price:,.0f}원 ({gap:+.1f}%) → {guide}")

    # 2) 국내 대형주 전체 + 핵심 인프라 스캔
    universe = get_kr_universe()
    core_codes = {code for _, code in CORE_INFRA_KR}
    infra_lines, hits, watch = [], [], []

    for i in range(0, len(universe), 50):
        batch = universe[i:i+50]
        codes = [c for _, c in batch]
        try:
            data = yf.download(codes, period="1y", auto_adjust=True, group_by="ticker", threads=True, progress=False)
        except Exception:
            continue
        for name, code in batch:
            try:
                sub = data[code] if len(batch) > 1 else data
                sub = sub.dropna(subset=["Close"])
                if len(sub) < 80:
                    continue
                close = sub["Close"].squeeze()
                price = float(close.iloc[-1])
                ma20 = float(close.rolling(20).mean().iloc[-1])
                ma60 = float(close.rolling(60).mean().iloc[-1])
                rsi = float(calc_rsi(close).iloc[-1])

                trend_up = price > ma60
                near_ma20 = abs(price / ma20 - 1) <= 0.02
                oversold = rsi <= 38

                if trend_up and (oversold or near_ma20):
                    state = "눌림목 진입"
                    hits.append(f"• {name} | {price:,.0f}원 | RSI {rsi:.1f} | 손절 {price*0.95:,.0f} / 익절 {price*1.10:,.0f}")
                elif rsi >= 70:
                    state = "과열(익절참고)"
                    watch.append(f"• {name} | {price:,.0f}원 | RSI {rsi:.1f}")
                else:
                    state = "상승유지" if trend_up else "관망"

                if code in core_codes:
                    infra_lines.append(f"• {name} {price:,.0f}원 | RSI {rsi:.1f} | {state}")
            except Exception:
                continue
        time.sleep(0.8)

    lines.append("\n2) 국내 AI 인프라·데이터·전력 상시 체크")
    lines.extend(infra_lines if infra_lines else ["• 조회 실패"])

    lines.append(f"\n3) ISA 눌림목 스윙 신호 ({len(hits)}개)")
    lines.append("(현재가>60일선 + RSI 38↓ 또는 20일선 ±2%)")
    if hits:
        lines.extend(hits[:20])
        if len(hits) > 20:
            lines.append(f"  외 {len(hits)-20}개 더 있음")
    else:
        lines.append("• 오늘은 없음")

    if watch:
        lines.append(f"\n4) 과열·분할익절 참고 ({len(watch)}개)")
        lines.extend(watch[:10])

    lines.append(f"\n※ 스캔 대상: 총 {len(universe)}종목 | 알림 전용")
    send_telegram("\n".join(lines))

if __name__ == "__main__":
    main()
