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

WARMUP_START = "2023-01-01"
BT_START = "2024-01-01"

US_UNIVERSE = list(dict.fromkeys([
    "VRT", "ETN", "GEV", "CEG", "VST", "PWR",
    "EQIX", "DLR", "ANET", "SMCI", "NVDA", "AVGO", "MU", "MRVL", "OKLO",
    "FTNT", "ZS", "OKTA", "S", "CHKP", "AKAM",
    "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "NFLX", "JPM", "LLY", "COST", "AMD", "PLTR",
]))

KR_UNIVERSE = [
    "267260.KS", "298040.KS", "010120.KS", "103590.KS", "033100.KQ",
    "006260.KS", "001440.KS", "000500.KS", "034020.KS", "051600.KS",
    "005930.KS", "000660.KS", "042700.KS", "007660.KS",
    "005380.KS", "000270.KS", "035420.KS", "035720.KS", "105560.KS",
    "055550.KS", "086790.KS", "068270.KS", "207940.KS", "373220.KS",
    "051910.KS", "012450.KS", "042660.KS", "277810.KQ",
]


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


def download_map(tickers):
    out = {}
    batch_size = 30
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        single = len(batch) == 1
        try:
            data = yf.download(
                batch,
                start=WARMUP_START,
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
            df = extract_ohlcv(data, t, single)
            if df is not None and len(df) >= 220:
                out[t] = df
    return out


def calc_rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def run_strategy(data_map, mode, exit_mode, stop_pct, target_pct, max_hold, cost_pct_rt, risk_pct=0.01):
    # 종목별 지표 계산 및 진입/청산 거래 수집 (t일 종가 신호 -> t+1일 시가 체결)
    trades = []
    pos_weight = min(1.0, risk_pct / stop_pct)

    for sym, df in data_map.items():
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        op = df["Open"]
        vol = df["Volume"]

        ma20 = close.rolling(20).mean()
        ma50 = close.rolling(50).mean()
        ma60 = close.rolling(60).mean()
        ma150 = close.rolling(150).mean()
        ma200 = close.rolling(200).mean()
        high_52w = high.rolling(252).max()
        low_52w = low.rolling(252).min()
        prev_20_high = high.shift(1).rolling(20).max()
        vol_20_avg = vol.shift(1).rolling(20).mean()
        rsi = calc_rsi_series(close, 14)

        idx = df.index
        i = 252
        while i < len(df) - 2:
            if str(idx[i].date()) < BT_START:
                i += 1
                continue

            if mode == "US":
                sig = (
                    close.iloc[i] > ma50.iloc[i] > ma150.iloc[i] > ma200.iloc[i]
                    and ma200.iloc[i] > ma200.iloc[i - 20]
                    and close.iloc[i] >= 1.25 * low_52w.iloc[i]
                    and close.iloc[i] >= 0.75 * high_52w.iloc[i]
                    and close.iloc[i] > prev_20_high.iloc[i]
                    and vol.iloc[i] >= 1.3 * vol_20_avg.iloc[i]
                )
            else:
                near_ma20 = (close.iloc[i] >= ma20.iloc[i] * 0.98) and (close.iloc[i] <= ma20.iloc[i] * 1.02)
                sig = close.iloc[i] > ma60.iloc[i] and (rsi.iloc[i] <= 38.0 or near_ma20)

            if not sig:
                i += 1
                continue

            entry_i = i + 1
            entry_p = float(op.iloc[entry_i])
            if entry_p <= 0:
                i += 1
                continue

            stop_p = entry_p * (1.0 - stop_pct)
            tp_p = entry_p * (1.0 + target_pct) if target_pct else None
            exit_i = min(entry_i + max_hold, len(df) - 1)
            exit_p = float(close.iloc[exit_i])

            for j in range(entry_i, min(entry_i + max_hold, len(df))):
                lo_j = float(low.iloc[j])
                hi_j = float(high.iloc[j])
                cl_j = float(close.iloc[j])

                if lo_j <= stop_p:
                    exit_i, exit_p = j, stop_p
                    break
                if tp_p is not None and hi_j >= tp_p:
                    exit_i, exit_p = j, tp_p
                    break
                if exit_mode == "MA20" and j > entry_i and cl_j < float(ma20.iloc[j]):
                    exit_i, exit_p = j, cl_j
                    break
                if exit_mode == "MA50" and j > entry_i and cl_j < float(ma50.iloc[j]):
                    exit_i, exit_p = j, cl_j
                    break

            raw_ret = (exit_p / entry_p) - 1.0
            net_ret = raw_ret - cost_pct_rt
            trades.append({
                "entry_date": idx[entry_i],
                "exit_date": idx[exit_i],
                "ret": net_ret,
                "weighted_ret": net_ret * pos_weight,
            })
            i = exit_i + 1

    trades.sort(key=lambda x: x["exit_date"])
    if not trades:
        return None

    rets = np.array([t["ret"] for t in trades])
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    win_rate = float(len(wins) / len(rets) * 100.0)
    avg_win = float(wins.mean() * 100.0) if len(wins) else 0.0
    avg_loss = float(losses.mean() * 100.0) if len(losses) else 0.0
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 9.99
    expectancy = float(rets.mean() * 100.0)

    # 자산 곡선 (거래 종료일 기준 누적 복리)
    eq_dates = [t["exit_date"] for t in trades]
    eq_vals = []
    cur = 100.0
    peak = 100.0
    mdd = 0.0
    for t in trades:
        cur = cur * (1.0 + t["weighted_ret"])
        eq_vals.append(cur)
        if cur > peak:
            peak = cur
        dd = (cur / peak - 1.0) * 100.0
        if dd < mdd:
            mdd = dd

    eq_series = pd.Series(eq_vals, index=pd.to_datetime(eq_dates))
    eq_series = eq_series[~eq_series.index.duplicated(keep="last")]
    total_ret = cur - 100.0

    return {
        "trades": len(trades),
        "winRate": round(win_rate, 1),
        "avgWin": round(avg_win, 2),
        "avgLoss": round(avg_loss, 2),
        "profitFactor": pf,
        "expectancy": round(expectancy, 2),
        "totalReturn": round(total_ret, 1),
        "mdd": round(mdd, 1),
        "eq_series": eq_series,
    }


def sample_curve(series, idx_dates):
    if series is None or series.empty:
        return [100.0] * len(idx_dates)
    s = series.reindex(idx_dates, method="ffill").fillna(100.0)
    base = float(s.iloc[0]) if float(s.iloc[0]) > 0 else 100.0
    return [round(float(v / base * 100.0), 1) for v in s]


def send_telegram(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram secrets missing. Printing output:")
        print(text)
        return
    url = "https://api.telegram.org/bot" + TELEGRAM_TOKEN + "/sendMessage"
    requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": text[:3800], "disable_web_page_preview": True},
        timeout=20,
    )


def main():
    kst_today = (datetime.now(timezone.utc) + timedelta(hours=9)).strftime("%Y-%m-%d")
    print("Downloading US & KR historical data...")
    us_map = download_map(US_UNIVERSE)
    kr_map = download_map(KR_UNIVERSE)
    spy_df = download_map(["SPY"]).get("SPY")
    tiger_df = download_map(["102110.KS"]).get("102110.KS")

    us_specs = [
        ("고정 -7% / +15%", "FIXED", 0.07, 0.15, "#38bdf8"),
        ("고정 -7% / +20%", "FIXED", 0.07, 0.20, "#10b981"),
        ("트레일링 MA20", "MA20", 0.07, None, "#f59e0b"),
        ("트레일링 MA50", "MA50", 0.07, None, "#a78bfa"),
    ]
    us_rows = []
    for name, em, sp, tp, color in us_specs:
        res = run_strategy(us_map, "US", em, sp, tp, 60, cost_pct_rt=0.0020)
        if res:
            us_rows.append((name, color, res))

    kr_res = run_strategy(kr_map, "KR", "FIXED", 0.05, 0.10, 40, cost_pct_rt=0.0031)
    kr_rows = [("ISA 눌림목 (-5%/+10%)", "#10b981", kr_res)] if kr_res else []

    if spy_df is not None:
        ref_idx = spy_df.loc[BT_START:].resample("ME").last().index
        spy_eq = spy_df["Close"].loc[BT_START:]
    elif tiger_df is not None:
        ref_idx = tiger_df.loc[BT_START:].resample("ME").last().index
        spy_eq = None
    else:
        ref_idx = pd.date_range(BT_START, kst_today, freq="ME")
        spy_eq = None

    labels = [d.strftime("%y.%m") for d in ref_idx]
    tiger_eq = tiger_df["Close"].loc[BT_START:] if tiger_df is not None else None

    def pack_side(rows, bench_name, bench_eq):
        strategies = []
        for label, color, r in rows:
            strategies.append({
                "name": label,
                "color": color,
                "trades": r["trades"],
                "winRate": r["winRate"],
                "avgWin": r["avgWin"],
                "avgLoss": r["avgLoss"],
                "profitFactor": r["profitFactor"],
                "expectancy": r["expectancy"],
                "totalReturn": r["totalReturn"],
                "mdd": r["mdd"],
                "curve": sample_curve(r["eq_series"], ref_idx),
            })
        return {
            "benchmarkName": bench_name,
            "benchmarkCurve": sample_curve(bench_eq, ref_idx),
            "strategies": strategies,
        }

    payload = {
        "period": "%s ~ %s" % (BT_START, kst_today),
        "updatedAt": (datetime.now(timezone.utc) + timedelta(hours=9)).strftime("%Y-%m-%d %H:%M KST"),
        "labels": labels,
        "US": pack_side(us_rows, "SPY", spy_eq),
        "KR": pack_side(kr_rows, "TIGER 200 (102110.KS)", tiger_eq),
    }

    p = Path("data/backtest.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["[3년 전략 백테스트 완료] %s" % payload["period"]]
    lines.append("")
    lines.append("1) 미국 미너비니 돌파 (비용 차감)")
    for name, _, r in us_rows:
        lines.append("• %s: 수익 %+.1f%% | 승률 %.1f%% | PF %.2f | MDD %.1f%% (%d회)"
                     % (name, r["totalReturn"], r["winRate"], r["profitFactor"], r["mdd"], r["trades"]))
    if spy_eq is not None and len(spy_eq) > 1:
        spy_ret = (float(spy_eq.iloc[-1]) / float(spy_eq.iloc[0]) - 1.0) * 100.0
        lines.append("• SPY 단순보유: %+.1f%%" % spy_ret)

    lines.append("")
    lines.append("2) 국내 ISA 눌림목 (비용 차감)")
    for name, _, r in kr_rows:
        lines.append("• %s: 수익 %+.1f%% | 승률 %.1f%% | PF %.2f | MDD %.1f%% (%d회)"
                     % (name, r["totalReturn"], r["winRate"], r["profitFactor"], r["mdd"], r["trades"]))
    if tiger_eq is not None and len(tiger_eq) > 1:
        tg_ret = (float(tiger_eq.iloc[-1]) / float(tiger_eq.iloc[0]) - 1.0) * 100.0
        lines.append("• TIGER 200 단순보유: %+.1f%%" % tg_ret)

    lines.append("")
    lines.append("※ 현재 주도주 기준 생존편향·세금(미국 22%/ISA 비과세 한도) 미반영 참고치")

    msg = "\n".join(lines)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
