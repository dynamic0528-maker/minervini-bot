import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

US_TICKERS = list(dict.fromkeys([
    "VRT", "ETN", "GEV", "CEG", "VST", "PWR",
    "EQIX", "DLR", "ANET", "SMCI", "NVDA", "AVGO", "MU", "MRVL", "OKLO",
    "FTNT", "ZS", "OKTA", "S", "CHKP", "AKAM",
    "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "NFLX", "JPM", "LLY", "COST", "AMD", "PLTR",
]))

KR_NAMES = {
    "267260.KS": "HD현대일렉트릭", "298040.KS": "효성중공업", "010120.KS": "LS ELECTRIC",
    "103590.KS": "일진전기", "033100.KQ": "제룡전기", "006260.KS": "LS",
    "001440.KS": "대한전선", "000500.KS": "가온전선", "034020.KS": "두산에너빌리티",
    "051600.KS": "한전KPS", "005930.KS": "삼성전자", "000660.KS": "SK하이닉스",
    "042700.KS": "한미반도체", "007660.KS": "이수페타시스",
    "005380.KS": "현대차", "000270.KS": "기아", "035420.KS": "NAVER",
    "035720.KS": "카카오", "105560.KS": "KB금융", "055550.KS": "신한지주",
    "086790.KS": "하나금융지주", "068270.KS": "셀트리온", "207940.KS": "삼성바이오로직스",
    "373220.KS": "LG에너지솔루션", "051910.KS": "LG화학", "012450.KS": "한화에어로스페이스",
    "042660.KS": "한화오션", "277810.KQ": "레인보우로보틱스",
}


def extract_close(batch_df, ticker, single):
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
    if "Close" not in df.columns:
        return None
    s = df["Close"].dropna()
    return s if len(s) >= 200 else None


def safe_num(val):
    try:
        x = float(val)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def pct_rank(series, higher_is_better=True):
    valid = series.dropna()
    out = pd.Series(50.0, index=series.index, dtype=float)
    if len(valid) < 2:
        return out
    ranks = valid.rank(pct=True, ascending=higher_is_better) * 100.0
    out.loc[valid.index] = ranks
    return out


def score_universe(tickers, market, name_map):
    print("Scanning %s (%d tickers)..." % (market, len(tickers)))
    closes = {}
    batch_size = 30
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        single = len(batch) == 1
        try:
            data = yf.download(
                batch,
                period="18mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print("[WARN] download error:", e)
            continue
        if data is None or data.empty:
            continue
        for t in batch:
            s = extract_close(data, t, single)
            if s is not None:
                closes[t] = s

    rows = []
    for t, close in closes.items():
        price = float(close.iloc[-1])
        ma200 = float(close.rolling(200).mean().iloc[-1])
        above_ma200 = price >= ma200

        ret_1m = (price / float(close.iloc[-22]) - 1.0) * 100.0 if len(close) > 22 else 0.0
        ret_6m = (price / float(close.iloc[-126]) - 1.0) * 100.0 if len(close) > 126 else None
        if len(close) > 252:
            ret_12_1m = (float(close.iloc[-22]) / float(close.iloc[-252]) - 1.0) * 100.0
        else:
            ret_12_1m = ret_6m

        pe = None
        pb = None
        roe = None
        opm = None
        debt = None
        try:
            info = yf.Ticker(t).info or {}
            pe = safe_num(info.get("forwardPE")) or safe_num(info.get("trailingPE"))
            if pe is not None and pe <= 0:
                pe = None
            pb = safe_num(info.get("priceToBook"))
            if pb is not None and pb <= 0:
                pb = None
            roe = safe_num(info.get("returnOnEquity"))
            opm = safe_num(info.get("operatingMargins"))
            debt = safe_num(info.get("debtToEquity"))
        except Exception:
            pass

        hist_s = close.iloc[-60:]
        dec = 0 if market == "KR" else 2
        history = [
            {"date": pd.to_datetime(idx).strftime("%Y-%m-%d"), "close": round(float(val), dec)}
            for idx, val in hist_s.items()
        ]

        rows.append({
            "ticker": t,
            "name": name_map.get(t, t),
            "market": market,
            "price": round(price, dec),
            "ret1m": round(ret_1m, 2),
            "ret6m": ret_6m,
            "ret12_1m": ret_12_1m,
            "aboveMa200": bool(above_ma200),
            "crashAlert": bool(ret_1m <= -15.0 or (not above_ma200)),
            "pe": pe,
            "pb": pb,
            "roe": roe,
            "opm": opm,
            "debt": debt,
            "history": history,
        })

    if not rows:
        return []

    df = pd.DataFrame(rows)
    v_score = (pct_rank(df["pe"], False) + pct_rank(df["pb"], False)) / 2.0
    q_score = (pct_rank(df["roe"], True) + pct_rank(df["opm"], True) + pct_rank(df["debt"], False)) / 3.0
    m_score = (pct_rank(df["ret6m"], True) + pct_rank(df["ret12_1m"], True)) / 2.0

    df["valueScore"] = v_score.round(1)
    df["qualityScore"] = q_score.round(1)
    df["momentumScore"] = m_score.round(1)
    df["score"] = (0.25 * v_score + 0.35 * q_score + 0.40 * m_score).round(1)

    df = df.sort_values("score", ascending=False).head(10).reset_index(drop=True)
    out = []
    for idx, r in df.iterrows():
        out.append({
            "rank": int(idx + 1),
            "ticker": str(r["ticker"]),
            "name": str(r["name"]),
            "market": market,
            "price": r["price"],
            "score": float(r["score"]),
            "valueScore": float(r["valueScore"]),
            "qualityScore": float(r["qualityScore"]),
            "momentumScore": float(r["momentumScore"]),
            "ret1m": float(r["ret1m"]),
            "aboveMa200": bool(r["aboveMa200"]),
            "crashAlert": bool(r["crashAlert"]),
            "history": r["history"],
        })
    return out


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
    for chunk in chunks:
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "disable_web_page_preview": True},
            timeout=20,
        )
        if not resp.ok:
            print("[WARN] Telegram send failed:", resp.status_code, resp.text)
        time.sleep(0.3)


def format_section(title, items, is_kr):
    lines = [title]
    if not items:
        lines.append("• 데이터 없음")
        return lines
    for it in items:
        price_str = ("%s원" % "{:,.0f}".format(it["price"])) if is_kr else ("$%.2f" % it["price"])
        if it["crashAlert"]:
            parts = []
            if it["ret1m"] <= -15.0:
                parts.append("1M %+.1f%%" % it["ret1m"])
            if not it["aboveMa200"]:
                parts.append("200일선 아래")
            alert = "⚠️ 급락/추세이탈 주의 (%s)" % ", ".join(parts)
        else:
            alert = "1M %+.1f%% · 200일선 위" % it["ret1m"]
        lines.append(
            "%d. %s (%s) %s | 종합 %.1f점 (V%.0f·Q%.0f·M%.0f)\n   %s"
            % (
                it["rank"],
                it["name"],
                it["ticker"].split(".")[0],
                price_str,
                it["score"],
                it["valueScore"],
                it["qualityScore"],
                it["momentumScore"],
                alert,
            )
        )
    return lines


def main():
    kst_now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")
    us_top10 = score_universe(US_TICKERS, "US", {})
    kr_top10 = score_universe(list(KR_NAMES.keys()), "KR", KR_NAMES)

    payload = {
        "updatedAt": kst_now,
        "usTop10": us_top10,
        "krTop10": kr_top10,
    }
    p = Path("data/quant.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved data/quant.json (US=%d, KR=%d)" % (len(us_top10), len(kr_top10)))

    lines = ["[순수 멀티팩터 퀀트 Top 10] %s" % kst_now, "(가치 25% · 퀄리티 35% · 모멘텀 40%)", ""]
    lines.extend(format_section("1) 미국 Top 10", us_top10, False))
    lines.append("")
    lines.extend(format_section("2) 국내 Top 10", kr_top10, True))
    lines.extend(["", "운영 원칙: Top 10 균등 비중 분산 보유 · 월/분기 1회 리밸런싱 (차트 타이밍 혼합 없음)"])

    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
