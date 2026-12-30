import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import yfinance as yf

try:
    import FinanceDataReader as fdr
except Exception:
    fdr = None

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# 연금저축 · IRP 핵심 ETF (200일선 이탈 시 추가적립 체크)
PENSION_ETFS = {
    "360750.KS": "TIGER 미국S&P500",
    "133690.KS": "TIGER 미국나스닥100",
    "458730.KS": "TIGER 미국배당다우존스",
    "411060.KS": "ACE KRX금현물",
    "102110.KS": "TIGER 200",
}

# 국내 AI 인프라 · 전력 · 반도체 핵심 14종목 (신호 없어도 매일 상시 표시)
CORE_INFRA_KR = {
    "267260.KS": "HD현대일렉트릭",
    "298040.KS": "효성중공업",
    "010120.KS": "LS ELECTRIC",
    "103590.KS": "일진전기",
    "033100.KQ": "제룡전기",
    "006260.KS": "LS",
    "001440.KS": "대한전선",
    "000500.KS": "가온전선",
    "034020.KS": "두산에너빌리티",
    "051600.KS": "한전KPS",
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "042700.KS": "한미반도체",
    "007660.KS": "이수페타시스",
}


def get_kr_top_stocks():
    name_map = dict(CORE_INFRA_KR)
    if fdr is None:
        return list(name_map.keys()), name_map

    try:
        kospi = fdr.StockListing("KOSPI")
        if "Marcap" in kospi.columns:
            kospi = kospi.sort_values("Marcap", ascending=False)
        for _, row in kospi.head(120).iterrows():
            code = str(row.get("Code", "")).strip()
            name = str(row.get("Name", "")).strip()
            if len(code) == 6 and code.isdigit():
                sym = code + ".KS"
                if sym not in name_map:
                    name_map[sym] = name
    except Exception as e:
        print("[WARN] KOSPI listing failed:", e)

    try:
        kosdaq = fdr.StockListing("KOSDAQ")
        if "Marcap" in kosdaq.columns:
            kosdaq = kosdaq.sort_values("Marcap", ascending=False)
        for _, row in kosdaq.head(50).iterrows():
            code = str(row.get("Code", "")).strip()
            name = str(row.get("Name", "")).strip()
            if len(code) == 6 and code.isdigit():
                sym = code + ".KQ"
                if sym not in name_map:
                    name_map[sym] = name
    except Exception as e:
        print("[WARN] KOSDAQ listing failed:", e)

    return list(name_map.keys()), name_map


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


def download_all(tickers):
    out = {}
    batch_size = 40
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
            print("[WARN] download batch error:", e)
            continue
        if data is None or data.empty:
            continue
        for t in batch:
            df = extract_ohlcv(data, t, single)
            if df is not None and len(df) >= 70:
                out[t] = df
    return out


def send_telegram(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram secrets missing. Printing message:")
        print(text)
        return

    url = "[https://api.telegram.org/bot](https://api.telegram.org/bot)" + TELEGRAM_TOKEN + "/sendMessage"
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
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk,
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        if not resp.ok:
            raise RuntimeError("Telegram failed chunk %d: %s %s" % (idx, resp.status_code, resp.text))
        time.sleep(0.3)


def main():
    kst_now = datetime.now(timezone.utc) + timedelta(hours=9)
    date_str = kst_now.strftime("%Y-%m-%d")

    kr_tickers, name_map = get_kr_top_stocks()
    all_tickers = list(dict.fromkeys(list(PENSION_ETFS.keys()) + kr_tickers))
    print("Downloading %d tickers..." % len(all_tickers))
    ohlcv_map = download_all(all_tickers)

    lines = ["[연금·IRP·ISA + 국내 전종목 리포트] %s" % date_str]

    # 1) 연금저축 · IRP 200일선 체크
    lines.append("")
    lines.append("1) 연금저축 · IRP ETF (200일선 체크)")
    for sym, label in PENSION_ETFS.items():
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 200:
            lines.append("• %s: 데이터 부족" % label)
            continue
        price = float(df["Close"].iloc[-1])
        ma200 = float(df["Close"].rolling(200).mean().iloc[-1])
        diff = (price / ma200 - 1.0) * 100.0
        status = "200일선 하회(추가적립 관심)" if price < ma200 else "정상(정액적립)"
        lines.append("• %s: %s원 (200일선 대비 %+.1f%%) | %s" % (label, "{:,.0f}".format(price), diff, status))

    # 2) 국내 AI 인프라 · 전력 · 반도체 상시 체크
    lines.append("")
    lines.append("2) 국내 AI 인프라·전력·반도체 상시 체크 (14종목)")
    for sym, label in CORE_INFRA_KR.items():
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 60:
            lines.append("• %s: 데이터 부족" % label)
            continue
        close = df["Close"]
        price = float(close.iloc[-1])
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        rsi = calc_rsi(close, 14)
        high_52w = float(df["High"].iloc[-252:].max())
        from_high = (price / high_52w - 1.0) * 100.0
        if price > ma60 and (rsi <= 38 or abs(price / ma20 - 1.0) <= 0.02):
            tag = "ISA 눌림목"
        elif price > ma60:
            tag = "상승추세"
        else:
            tag = "조정·관망"
        lines.append(
            "• %s: %s원 (고점대비 %+.1f%%, RSI %.0f) | %s"
            % (label, "{:,.0f}".format(price), from_high, rsi, tag)
        )

    # 3) 중개형 ISA 눌림목 반등 스윙 후보
    isa_hits = []
    for sym in kr_tickers:
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 65:
            continue
        close = df["Close"]
        price = float(close.iloc[-1])
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        rsi = calc_rsi(close, 14)
        near_ma20 = (price >= ma20 * 0.98) and (price <= ma20 * 1.02)
        if price > ma60 and (rsi <= 38 or near_ma20):
            stop_p = price * 0.95
            tp_p = price * 1.10
            isa_hits.append((rsi, sym, name_map.get(sym, sym), price, stop_p, tp_p))

    isa_hits.sort(key=lambda x: x[0])
    lines.append("")
    lines.append("3) 중개형 ISA 눌림목 스윙 후보 (%d개)" % len(isa_hits))
    lines.append("(60일선 위 + RSI 38 이하 또는 20일선 ±2%)")
    if isa_hits:
        for rsi, sym, name, price, stop_p, tp_p in isa_hits[:20]:
            lines.append(
                "• %s (%s): %s원 | RSI %.0f | 손절 %s / 목표 %s"
                % (name, sym.split(".")[0], "{:,.0f}".format(price), rsi, "{:,.0f}".format(stop_p), "{:,.0f}".format(tp_p))
            )
        if len(isa_hits) > 20:
            rest = ", ".join(x[2] for x in isa_hits[20:])
            lines.append("  외 %d개: %s" % (len(isa_hits) - 20, rest))
    else:
        lines.append("• 오늘은 없음")

    lines.append("")
    lines.append("요약: 전체 스캔 %d종목 | 수신 성공 %d종목 | ISA 후보 %d개" % (len(kr_tickers), len(ohlcv_map), len(isa_hits)))

    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
