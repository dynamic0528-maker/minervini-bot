import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

try:
    import FinanceDataReader as fdr
except Exception:
    fdr = None

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

PENSION_ETFS = {
    # 기존 핵심 5개
    "360750.KS": "TIGER 미국S&P500",
    "133690.KS": "TIGER 미국나스닥100",
    "458730.KS": "TIGER 미국배당다우존스",
    "411060.KS": "ACE KRX금현물",
    "102110.KS": "TIGER 200",
    # IRP 안전자산 · 파킹 · 커버드콜 (4개)
    "438100.KS": "ACE 미국나스닥100미국채혼합50액티브",
    "490490.KS": "SOL 미국배당미국채혼합50",
    "489030.KS": "KODEX 머니마켓액티브",
    "486290.KS": "TIGER 미국나스닥100타겟데일리커버드콜",
    # 인프라 (2개)
    "0239Z0.KS": "PLUS AI반도체소부장액티브",
    "0239Y0.KS": "PLUS 코리아HBM반도체",
    # 전력 (4개)
    "160580.KS": "TIGER 구리실물",
    "0123G0.KS": "TIGER 미국AI전력SMR",
    "0101N0.KS": "RISE AI전력인프라",
    "487230.KS": "KODEX 미국AI전력핵심인프라",
}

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


def download_all(tickers, etf_set):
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
            min_len = 1 if t in etf_set else 70
            if df is not None and len(df) >= min_len:
                out[t] = df
    return out


def save_dashboard_kr(kr_items, etf_items, path="data/latest.json"):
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
    data.setdefault("usInfra", [])
    data["krInfra"] = kr_items
    data["etfStatus"] = etf_items
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def send_telegram(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram secrets missing. Printing message:")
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


def make_kr_item(sym, label, df):
    close = df["Close"]
    vol = df["Volume"]
    price = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) >= 2 else price
    chg_pct = (price / prev - 1.0) * 100.0 if prev > 0 else 0.0
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    rsi = calc_rsi(close, 14)
    vol_avg = float(vol.iloc[-21:-1].mean())
    vol_ratio = float(vol.iloc[-1]) / vol_avg if vol_avg > 0 else 1.0

    near_ma20 = (price >= ma20 * 0.98) and (price <= ma20 * 1.02)
    if price > ma60 and (rsi <= 38 or near_ma20):
        status = "PULLBACK"
        reason = "60일선 위 상승 흐름에서 단기 조정(눌림목)"
    elif price > ma60:
        status = "WATCH"
        reason = "60일선 위 상승 추세 유지 중, 눌림 대기"
    else:
        status = "WEAK"
        reason = "60일선 아래 조정 구간, 관망 권장"

    hist_df = close.iloc[-60:]
    history = [
        {"date": pd.to_datetime(idx).strftime("%Y-%m-%d"), "close": round(float(val), 0)}
        for idx, val in hist_df.items()
    ]
    return {
        "ticker": sym,
        "name": label,
        "market": "KR",
        "status": status,
        "price": round(price, 0),
        "chgPct": round(chg_pct, 2),
        "rsi": round(rsi, 1),
        "volRatio": round(vol_ratio, 2),
        "stopPct": 5,
        "targetPct": 10,
        "reason": reason,
        "history": history,
    }


def main():
    kst_now = datetime.now(timezone.utc) + timedelta(hours=9)
    date_str = kst_now.strftime("%Y-%m-%d")

    kr_tickers, name_map = get_kr_top_stocks()
    etf_set = set(PENSION_ETFS.keys())
    all_tickers = list(dict.fromkeys(list(PENSION_ETFS.keys()) + kr_tickers))
    print("Downloading %d tickers..." % len(all_tickers))
    ohlcv_map = download_all(all_tickers, etf_set)

    lines = ["[연금·IRP·ISA + 국내 전종목 리포트] %s" % date_str]

    etf_items = []
    lines.append("")
    lines.append("1) 연금저축 · IRP ETF (15개 · 200일선 체크)")
    for sym, label in PENSION_ETFS.items():
        df = ohlcv_map.get(sym)
        if df is None or df.empty:
            lines.append("• %s: 데이터 없음" % label)
            continue
        price = float(df["Close"].iloc[-1])
        if len(df) < 200:
            lines.append("• %s: %s원 | 200일선 집계중" % (label, "{:,.0f}".format(price)))
            etf_items.append({
                "ticker": sym,
                "name": label,
                "price": round(price, 0),
                "ma200": 0,
                "gapPct": 0.0,
                "above": True,
            })
            continue
        ma200 = float(df["Close"].rolling(200).mean().iloc[-1])
        diff = (price / ma200 - 1.0) * 100.0
        above = price >= ma200
        status = "정상(정액적립)" if above else "200일선 하회(추가적립 관심)"
        lines.append("• %s: %s원 (200일선 대비 %+.1f%%) | %s" % (label, "{:,.0f}".format(price), diff, status))
        etf_items.append({
            "ticker": sym,
            "name": label,
            "price": round(price, 0),
            "ma200": round(ma200, 0),
            "gapPct": round(diff, 2),
            "above": above,
        })

    kr_items = []
    lines.append("")
    lines.append("2) 국내 AI 인프라·전력·반도체 상시 체크 (14종목)")
    for sym, label in CORE_INFRA_KR.items():
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 60:
            lines.append("• %s: 데이터 부족" % label)
            continue
        item = make_kr_item(sym, label, df)
        kr_items.append(item)
        tag = "ISA 눌림목" if item["status"] == "PULLBACK" else ("상승추세" if item["status"] == "WATCH" else "조정·관망")
        lines.append("• %s: %s원 (RSI %.0f) | %s" % (label, "{:,.0f}".format(item["price"]), item["rsi"], tag))

    isa_hits = []
    for sym in kr_tickers:
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 65:
            continue
        item = make_kr_item(sym, name_map.get(sym, sym), df)
        if item["status"] == "PULLBACK":
            stop_p = item["price"] * 0.95
            tp_p = item["price"] * 1.10
            isa_hits.append((item["rsi"], sym, item["name"], item["price"], stop_p, tp_p))
            if sym not in CORE_INFRA_KR and len(kr_items) < 35:
                kr_items.append(item)

    save_dashboard_kr(kr_items, etf_items)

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
    lines.append("요약: 전체 스캔 %d종목 | 수신 성공 %d종목 | ETF %d개 | ISA 후보 %d개" % (len(kr_tickers), len(ohlcv_map), len(etf_items), len(isa_hits)))

    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
