
#!/usr/bin/env python3
"""
quant_screener.py — Multi-Factor Quant Screener (US & KR)
Factors (0-100 composite percentile rank):
  - Value (25%): Forward/Trailing PE & Price-to-Book (lower is better)
  - Quality (35%): ROE, Operating Margin (higher better), Debt-to-Equity (lower better)
  - Momentum (40%): 6m return & classic 12-1m return (excl. last 21 trading days)

Adds 1-line timing check: '+차트 OK' vs '차트 대기'
Outputs Top 10 US & Top 10 KR via stdout and plain Telegram message.
Python 3.11 compatible. Self-contained.
"""

from __future__ import annotations

import os
import sys
import warnings
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

try:
    import yfinance as yf
except ImportError as exc:
    raise SystemExit(
        "yfinance is not installed. Run: pip install yfinance pandas numpy requests"
    ) from exc

warnings.filterwarnings("ignore")

KST = timezone(timedelta(hours=9))
TELEGRAM_MAX_CHUNK = 3800

# ---------------------------------------------------------------------------
# Universes
# ---------------------------------------------------------------------------
CORE_INFRA_US = [
    "VRT", "ETN", "GEV", "CEG", "VST", "PWR", "EQIX", "DLR",
    "ANET", "SMCI", "NVDA", "AVGO", "MU", "MRVL", "OKLO",
]
CYBER_US = ["FTNT", "ZS", "OKTA", "S", "CHKP", "AKAM"]
MEGA_LEADERS_US = [
    "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA",
    "NFLX", "JPM", "LLY", "COST", "AMD", "PLTR",
]
US_UNIVERSE = list(dict.fromkeys(CORE_INFRA_US + CYBER_US + MEGA_LEADERS_US))

CORE_INFRA_KR = [
    "267260.KS", "298040.KS", "010120.KS", "103590.KS", "033100.KQ",
    "006260.KS", "001440.KS", "000500.KS", "034020.KS", "051600.KS",
    "005930.KS", "000660.KS", "042700.KS", "007660.KS",
]
EXTRA_LIQUID_KR = [
    "005380.KS", "000270.KS", "035420.KS", "035720.KS", "068270.KS",
    "207940.KS", "055550.KS", "105560.KS", "012330.KS", "066570.KS",
    "247540.KQ", "086520.KQ", "196170.KQ", "028300.KQ",
]
KR_UNIVERSE = list(dict.fromkeys(CORE_INFRA_KR + EXTRA_LIQUID_KR))

KR_NAMES = {
    "267260.KS": "HD현대일렉트릭", "298040.KS": "효성중공업", "010120.KS": "LS ELECTRIC",
    "103590.KS": "일진전기", "033100.KQ": "제룡전기", "006260.KS": "LS",
    "001440.KS": "대한전선", "000500.KS": "가온전선", "034020.KS": "두산에너빌리티",
    "051600.KS": "한전KPS", "005930.KS": "삼성전자", "000660.KS": "SK하이닉스",
    "042700.KS": "한미반도체", "007660.KS": "이수페타시스", "005380.KS": "현대차",
    "000270.KS": "기아", "035420.KS": "NAVER", "035720.KS": "카카오",
    "068270.KS": "셀트리온", "207940.KS": "삼성바이오로직스", "055550.KS": "신한지주",
    "105560.KS": "KB금융", "012330.KS": "현대모비스", "066570.KS": "LG전자",
    "247540.KQ": "에코프로비엠", "086520.KQ": "에코프로", "196170.KQ": "알테오젠",
    "028300.KQ": "HLB",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def safe_float(val) -> float:
    try:
        if val is None:
            return float("nan")
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def pct_rank(series: pd.Series, ascending: bool = True) -> pd.Series:
    """0-100 percentile rank; missing values receive neutral 50.0."""
    valid = series.dropna()
    if len(valid) < 2:
        return pd.Series(50.0, index=series.index)
    ranked = series.rank(pct=True, ascending=ascending) * 100.0
    return ranked.fillna(50.0)


def fetch_history(tickers: List[str]) -> Dict[str, pd.DataFrame]:
    raw = yf.download(
        tickers=tickers,
        period="18mo",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    out: Dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        level1 = set(raw.columns.get_level_values(1))
        for t in tickers:
            df = raw[t].copy() if t in level0 else (raw.xs(t, axis=1, level=1).copy() if t in level1 else None)
            if df is not None and not df.empty:
                df = df[["Close", "Volume"]].dropna()
                if len(df) >= 60:
                    out[t] = df.sort_index()
    elif len(tickers) == 1:
        df = raw[["Close", "Volume"]].dropna()
        if len(df) >= 60:
            out[tickers[0]] = df.sort_index()
    return out


def fetch_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    fwd_pe = safe_float(info.get("forwardPE"))
    tr_pe = safe_float(info.get("trailingPE"))
    pe = fwd_pe if np.isfinite(fwd_pe) and fwd_pe > 0 else (tr_pe if np.isfinite(tr_pe) and tr_pe > 0 else float("nan"))
    pb = safe_float(info.get("priceToBook"))
    pb = pb if np.isfinite(pb) and pb > 0 else float("nan")
    return {
        "name": info.get("shortName") or ticker,
        "pe": pe,
        "pb": pb,
        "roe": safe_float(info.get("returnOnEquity")),
        "op_margin": safe_float(info.get("operatingMargins")),
        "debt_eq": safe_float(info.get("debtToEquity")),
    }


def build_factor_table(tickers: List[str], market: str) -> pd.DataFrame:
    hist = fetch_history(tickers)
    rows: List[dict] = []

    for t in tickers:
        if t not in hist:
            continue
        df = hist[t]
        c = df["Close"]
        last_c = float(c.iloc[-1])

        # Momentum: 6m (126d) and 12-1m (252d to 21d ago)
        ret_6m = float(c.iloc[-1] / c.iloc[-126] - 1.0) if len(c) >= 126 else float("nan")
        ret_12_1m = float(c.iloc[-21] / c.iloc[-252] - 1.0) if len(c) >= 252 else float("nan")

        # Simple timing check matching user's US/KR scanners
        ma20 = c.rolling(20).mean().iloc[-1]
        ma50 = c.rolling(50).mean().iloc[-1]
        ma60 = c.rolling(60).mean().iloc[-1]
        ma200 = c.rolling(200).mean().iloc[-1] if len(c) >= 200 else float("nan")
        rsi14 = float(compute_rsi(c, 14).iloc[-1]) if len(c) >= 20 else 50.0

        if market == "US":
            timing_ok = bool(np.isfinite(ma200) and last_c > ma50 > ma200)
        else:
            near_ma20 = abs(last_c / ma20 - 1.0) <= 0.02 if np.isfinite(ma20) and ma20 > 0 else False
            timing_ok = bool(np.isfinite(ma60) and last_c > ma60 and (rsi14 <= 38.0 or near_ma20))

        fund = fetch_fundamentals(t)
        display_name = KR_NAMES.get(t, fund["name"]) if market == "KR" else t

        rows.append({
            "ticker": t,
            "name": display_name,
            "price": last_c,
            "pe": fund["pe"],
            "pb": fund["pb"],
            "roe": fund["roe"],
            "op_margin": fund["op_margin"],
            "debt_eq": fund["debt_eq"],
            "ret_6m": ret_6m,
            "ret_12_1m": ret_12_1m,
            "timing": "+차트 OK" if timing_ok else "차트 대기",
        })

    if not rows:
        return pd.DataFrame()

    df_out = pd.DataFrame(rows)

    # Value (25%): lower PE & PB are better
    pe_score = pct_rank(df_out["pe"], ascending=False)
    pb_score = pct_rank(df_out["pb"], ascending=False)
    df_out["value_score"] = (pe_score + pb_score) / 2.0

    # Quality (35%): higher ROE & Operating Margin, lower Debt/Equity
    roe_score = pct_rank(df_out["roe"], ascending=True)
    margin_score = pct_rank(df_out["op_margin"], ascending=True)
    debt_score = pct_rank(df_out["debt_eq"], ascending=False)
    df_out["quality_score"] = (roe_score + margin_score + debt_score) / 3.0

    # Momentum (40%): higher 6m & 12-1m returns
    m6_score = pct_rank(df_out["ret_6m"], ascending=True)
    m12_score = pct_rank(df_out["ret_12_1m"], ascending=True)
    df_out["momentum_score"] = (m6_score + m12_score) / 2.0

    df_out["composite"] = (
        0.25 * df_out["value_score"]
        + 0.35 * df_out["quality_score"]
        + 0.40 * df_out["momentum_score"]
    )
    return df_out.sort_values("composite", ascending=False).reset_index(drop=True)


def format_top10(title: str, df: pd.DataFrame, is_kr: bool = False) -> str:
    lines = [f"[{title}]"]
    if df.empty:
        lines.append("데이터 없음")
        return "\n".join(lines)
    for idx, row in df.head(10).iterrows():
        code = row["ticker"].replace(".KS", "").replace(".KQ", "") if is_kr else row["ticker"]
        label = f"{row['name']}({code})" if is_kr else code
        lines.append(
            f"{idx + 1}. {label} | 종합 {row['composite']:.1f} "
            f"(V {row['value_score']:.0f} · Q {row['quality_score']:.0f} · M {row['momentum_score']:.0f}) | "
            f"{row['timing']}"
        )
    return "\n".join(lines)


def chunk_text(text: str, max_len: int = TELEGRAM_MAX_CHUNK) -> List[str]:
    if len(text) <= max_len:
        return [text]
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and cur:
            chunks.append("".join(cur).rstrip())
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line)
    if cur:
        chunks.append("".join(cur).rstrip())
    return chunks


def send_telegram_message(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[INFO] Telegram secrets not set; skipping send.")
        return
    url = "https://api.telegram.org/bot" + token + "/sendMessage"
    for idx, chunk in enumerate(chunk_text(text), start=1):
        resp = requests.post(url, json={"chat_id": chat_id, "text": chunk}, timeout=20)
        if not resp.ok:
            print(f"[WARN] Telegram chunk {idx} failed: {resp.status_code} {resp.text}")


def main() -> int:
    kst_now = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    print(f"Running Multi-Factor Quant Screener ({kst_now})...")
    us_df = build_factor_table(US_UNIVERSE, "US")
    kr_df = build_factor_table(KR_UNIVERSE, "KR")

    if us_df.empty and kr_df.empty:
        print("[ERROR] No data fetched. Aborting.")
        return 1

    report = "\n\n".join([
        f"멀티팩터 퀀트 스크리너 Top 10 ({kst_now})\n비중: 가치(V) 25% · 퀄리티(Q) 35% · 모멘텀(M) 40% (12-1m/6m)",
        format_top10("US 퀀트 Top 10", us_df, is_kr=False),
        format_top10("KR 퀀트 Top 10", kr_df, is_kr=True),
        "※ 누락된 재무 지표는 중립(50점) 처리. '+차트 OK'는 US(정배열)·KR(60일선 위 눌림목) 충족 종목.",
    ])
    print("\n" + report)
    send_telegram_message(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())