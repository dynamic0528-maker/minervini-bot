```python
#!/usr/bin/env python3
"""
pension_isa_bot.py — KR Broker ISA Pullback Scanner & Pension/IRP ETF 200-Day MA Bot

Features:
- Scans CORE_INFRA_KR (14 stocks) for KR ISA pullback entries (Close > MA60 & (RSI14 <= 38 or within ±2% of MA20))
- Tracks 15 PENSION_ETFS with role prefixes ([지수], [혼합], [파킹], [테마]) and min_len=1 support for new listings
- Saves last 60 trading days `history` + `ma200` + `gapPct` + `above` for every ETF and KR stock
- Load-merge-saves `data/latest.json` preserving existing `usInfra`
- Sends concise Korean Telegram summary using plain URL string and 3,800-char chunking

Python 3.11 compatible. Self-contained.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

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

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
KST = timezone(timedelta(hours=9))
DATA_PATH = "data/latest.json"
TELEGRAM_MAX_CHUNK = 3800
HISTORY_DAYS = 60

# CORE_INFRA_KR (14 stocks)
CORE_INFRA_KR: List[Tuple[str, str, str]] = [
    ("267260.KS", "HD현대일렉트릭", "변압기"),
    ("298040.KS", "효성중공업", "변압기"),
    ("010120.KS", "LS ELECTRIC", "전력기기"),
    ("103590.KS", "일진전기", "전력선"),
    ("033100.KQ", "제룡전기", "변압기"),
    ("006260.KS", "LS", "지주·전력"),
    ("001440.KS", "대한전선", "초고압선"),
    ("000500.KS", "가온전선", "전선"),
    ("034020.KS", "두산에너빌리티", "원전·터빈"),
    ("051600.KS", "한전KPS", "발전정비"),
    ("005930.KS", "삼성전자", "반도체"),
    ("000660.KS", "SK하이닉스", "HBM"),
    ("042700.KS", "한미반도체", "후공정"),
    ("007660.KS", "이수페타시스", "MLB기판"),
]

# PENSION_ETFS (15 ETFs with [지수] / [혼합] / [파킹] / [테마] prefixes)
PENSION_ETFS: List[Tuple[str, str]] = [
    # [지수] 5종목
    ("360750.KS", "[지수] TIGER 미국S&P500"),
    ("133690.KS", "[지수] TIGER 미국나스닥100"),
    ("458730.KS", "[지수] TIGER 미국배당다우존스"),
    ("411060.KS", "[지수] ACE KRX금현물"),
    ("102110.KS", "[지수] TIGER 200"),
    # [혼합] 2종목 (IRP 안전자산 30% 한도용)
    ("438100.KS", "[혼합] ACE 미국나스닥100미국채혼합50액티브"),
    ("490490.KS", "[혼합] SOL 미국배당미국채혼합50"),
    # [파킹] 1종목 (대기자금)
    ("489030.KS", "[파킹] KODEX 머니마켓액티브"),
    # [테마] 7종목
    ("486290.KS", "[테마] TIGER 미국나스닥100타겟데일리커버드콜"),
    ("0239Z0.KS", "[테마] PLUS AI반도체소부장액티브"),
    ("0239Y0.KS", "[테마] PLUS 코리아HBM반도체"),
    ("160580.KS", "[테마] TIGER 구리실물"),
    ("0123G0.KS", "[테마] TIGER 미국AI전력SMR"),
    ("0101N0.KS", "[테마] RISE AI전력인프라"),
    ("487230.KS", "[테마] KODEX 미국AI전력핵심인프라"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(100.0).where(avg_loss > 0, 100.0).where(
        (avg_gain > 0) | (avg_loss > 0), 50.0
    )


def download_ohlcv(
    tickers: List[str],
    period: str = "18mo",
    min_len: int = 1,
) -> Dict[str, pd.DataFrame]:
    """Download daily OHLCV via yfinance with safe MultiIndex normalization."""
    all_tickers = list(dict.fromkeys(tickers))
    raw = yf.download(
        tickers=all_tickers,
        period=period,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if raw is None or raw.empty:
        return {}

    data: Dict[str, pd.DataFrame] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        level1 = set(raw.columns.get_level_values(1))
        for t in all_tickers:
            df = None
            if t in level0:
                df = raw[t].copy()
            elif t in level1:
                df = raw.xs(t, axis=1, level=1).copy()
            if df is None or df.empty:
                continue
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            df = df[df["Close"] > 0]
            if len(df) >= min_len:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                data[t] = df.sort_index()
    elif len(all_tickers) == 1:
        df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        df = df[df["Close"] > 0]
        if len(df) >= min_len:
            df.index = pd.to_datetime(df.index).tz_localize(None)
            data[all_tickers[0]] = df.sort_index()

    return data


def build_history(close: pd.Series, days: int = HISTORY_DAYS) -> List[dict]:
    tail = close.dropna().tail(days)
    return [
        {"date": pd.to_datetime(idx).strftime("%Y-%m-%d"), "close": round(float(val), 0)}
        for idx, val in tail.items()
    ]


# ---------------------------------------------------------------------------
# Scanners
# ---------------------------------------------------------------------------
def scan_kr_infra(kr_data: Dict[str, pd.DataFrame]) -> List[dict]:
    kr_items: List[dict] = []
    for ticker, name, sector in CORE_INFRA_KR:
        df = kr_data.get(ticker)
        if df is None or len(df) < 2:
            continue

        close = df["Close"].dropna()
        vol = df["Volume"].fillna(0.0)
        last_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2]) if len(close) >= 2 else last_price
        chg_pct = ((last_price / prev_price) - 1.0) * 100.0 if prev_price > 0 else 0.0

        ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else float("nan")
        ma60 = float(close.rolling(60).mean().iloc[-1]) if len(close) >= 60 else float("nan")
        rsi_val = float(compute_rsi(close, 14).iloc[-1]) if len(close) >= 15 else 50.0
        vol_avg20 = float(vol.shift(1).rolling(20).mean().iloc[-1]) if len(vol) >= 21 else 0.0
        vol_ratio = (float(vol.iloc[-1]) / vol_avg20) if vol_avg20 > 0 else 1.0

        above_ma60 = bool(np.isfinite(ma60) and last_price > ma60)
        near_ma20 = bool(np.isfinite(ma20) and ma20 > 0 and abs(last_price / ma20 - 1.0) <= 0.02)
        prior_20d_high = float(df["High"].shift(1).rolling(20).max().iloc[-1]) if len(df) >= 21 else float("nan")

        if above_ma60 and np.isfinite(prior_20d_high) and last_price > prior_20d_high and vol_ratio >= 1.3:
            status = "BREAKOUT"
            reason = f"거래량 {vol_ratio:.1f}배를 싣고 20일 고점을 돌파한 자리"
        elif above_ma60 and (rsi_val <= 38.0 or near_ma20):
            status = "PULLBACK"
            reason = f"60일선 위 상승 흐름에서 RSI {rsi_val:.0f}로 쉬어가는 자리"
        elif above_ma60:
            status = "WATCH"
            reason = "60일선 위 유지 중이며 눌림목 진입 구간 대기"
        else:
            status = "WEAK"
            reason = "60일선 아래 조정 구간 — 추세 회복 확인 필요"

        kr_items.append({
            "ticker": ticker,
            "name": name,
            "market": "KR",
            "status": status,
            "price": round(last_price, 0),
            "chgPct": round(chg_pct, 2),
            "rsi": round(rsi_val, 1),
            "volRatio": round(vol_ratio, 2),
            "stopPct": 5,
            "targetPct": 10,
            "sector": sector,
            "reason": reason,
            "history": build_history(close, HISTORY_DAYS),
        })

    return kr_items


def scan_pension_etfs(etf_data: Dict[str, pd.DataFrame]) -> List[dict]:
    etf_items: List[dict] = []
    for ticker, name in PENSION_ETFS:
        df = etf_data.get(ticker)
        if df is None or df.empty:
            continue

        close = df["Close"].dropna()
        if close.empty:
            continue

        last_price = float(close.iloc[-1])
        if len(close) >= 200:
            ma200 = float(close.rolling(200).mean().iloc[-1])
            gap_pct = round((last_price / ma200 - 1.0) * 100.0, 2) if ma200 > 0 else 0.0
            above = bool(last_price >= ma200)
        else:
            # Newly listed ETF (min_len=1 support)
            ma200 = 0.0
            gap_pct = 0.0
            above = False

        history = build_history(close, HISTORY_DAYS)

        etf_items.append({
            "ticker": ticker,
            "name": name,
            "price": round(last_price, 0),
            "ma200": round(ma200, 0),
            "gapPct": gap_pct,
            "above": above,
            "history": history,
        })

    return etf_items


# ---------------------------------------------------------------------------
# Save Merged JSON & Send Plain Telegram Report
# ---------------------------------------------------------------------------
def save_dashboard_kr(
    kr_items: List[dict],
    etf_items: List[dict],
    path: str = DATA_PATH,
) -> str:
    """Load-merge-save data/latest.json while preserving existing usInfra."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = {}

    kst_now = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    data["updatedAt"] = kst_now
    data.setdefault("usInfra", [])
    data["krInfra"] = kr_items
    data["etfStatus"] = etf_items

    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] Saved merged {p} (usInfra preserved: {len(data['usInfra'])}, krInfra: {len(kr_items)}, etfStatus: {len(etf_items)})")
    return kst_now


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


def build_report(kst_now: str, kr_items: List[dict], etf_items: List[dict]) -> str:
    pullbacks = [x for x in kr_items if x["status"] in ("PULLBACK", "BREAKOUT")]
    core_below = [
        e for e in etf_items
        if e["name"].startswith("[지수]") and e["ma200"] > 0 and not e["above"]
    ]

    lines = [
        f"KR ISA · 연금/IRP 스캐너 ({kst_now})",
        "",
        "[KR 중개형 ISA 눌림목·돌파 후보]",
    ]
    if pullbacks:
        for x in pullbacks:
            code = x["ticker"].replace(".KS", "").replace(".KQ", "")
            tag = "매수(돌파)" if x["status"] == "BREAKOUT" else "매수(눌림목)"
            lines.append(f"- {tag} {x['name']}({code}) {x['price']:,.0f}원 | RSI {x['rsi']:.1f} | {x['reason']}")
    else:
        lines.append("- 오늘은 조건 충족 종목이 없습니다.")

    lines.extend(["", "[연금·IRP 지수 ETF 추가적립 체크]"])
    if core_below:
        for e in core_below:
            lines.append(f"- 추가적립 찬스: {e['name']} ({e['price']:,.0f}원, 200일선 {e['gapPct']:+.1f}%)")
    else:
        lines.append("- 오늘은 추가적립 대상 지수 없음 · 평소대로 정액적립")

    lines.extend(["", "[전체 ETF 200일선 상태]"])
    for e in etf_items:
        if e["ma200"] <= 0:
            lines.append(f"- {e['name']}: {e['price']:,.0f}원 (집계중/신규)")
        else:
            pos = "위" if e["above"] else "아래"
            lines.append(f"- {e['name']}: {e['price']:,.0f}원 (200일선 {pos} {e['gapPct']:+.1f}%)")

    return "\n".join(lines)


def main() -> int:
    print("Downloading CORE_INFRA_KR data...")
    kr_tickers = [t for t, _, _ in CORE_INFRA_KR]
    kr_data = download_ohlcv(kr_tickers, period="18mo", min_len=2)

    print("Downloading PENSION_ETFS data (min_len=1)...")
    etf_tickers = [t for t, _ in PENSION_ETFS]
    etf_data = download_ohlcv(etf_tickers, period="18mo", min_len=1)

    if not kr_data and not etf_data:
        print("[ERROR] No KR/ETF market data downloaded. Aborting.")
        return 1

    kr_items = scan_kr_infra(kr_data)
    etf_items = scan_pension_etfs(etf_data)
    kst_now = save_dashboard_kr(kr_items, etf_items, DATA_PATH)

    report = build_report(kst_now, kr_items, etf_items)
    print("\n" + report)
    send_telegram_message(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```