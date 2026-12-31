
#!/usr/bin/env python3
"""
backtest_strategies.py (v2 — 5Y Portfolio, Regime Filter, Pension DCA & Tax-Aware Backtest)
Warmup: 2021-01-01 | Backtest: 2022-01-01 ~ today (includes 2022 bear market)

1) US Minervini Breakout Swing vs SPY
   - Compares SPY > MA200 regime filter ON vs OFF
   - Compares Fixed -7%/+15%, Half-exit +15% + Trailing MA20, and Trailing MA50
   - Max 7 concurrent positions, 1% risk/trade (~14.3% max weight), 0.20% RT cost+slippage
2) KR Broker ISA Pullback Swing vs TIGER 200 (102110.KS)
   - Max 5 concurrent positions, -5%/+10% (max 40d), 1% risk (~20% weight), 0.31% RT cost+tax
3) Pension / IRP Monthly DCA (2022-01-01 ~ today)
   - Fixed KRW 500,000/month vs 200-day MA extra buy (+50% boost when Close < MA200)
   - 360750.KS (40%), 133690.KS (20%), 458730.KS (25%), 411060.KS (15%)

Writes data/backtest.json matching index.html schema (+ optional pension summary).
Python 3.11 compatible. Self-contained.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
TODAY_STR = datetime.now(KST).strftime("%Y-%m-%d")
WARMUP_START = "2021-01-01"
BACKTEST_START = "2022-01-01"
BACKTEST_END = TODAY_STR

INITIAL_EQUITY = 100_000.0
US_MAX_POSITIONS = 7
KR_MAX_POSITIONS = 5

# Costs (per side)
US_BUY_COST = 0.0010     # 0.10% fee + slippage (~0.20% round-trip)
US_SELL_COST = 0.0010
KR_BUY_COST = 0.00065    # 0.015% fee + 0.05% slippage
KR_SELL_COST = 0.00245   # 0.015% fee + 0.18% KRX tax + 0.05% slippage (~0.31% round-trip)

# Simplified tax estimates on cumulative positive net gain
US_TAX_RATE = 0.22       # 22% capital gains (KRW 2.5M annual deduction noted separately)
KR_ISA_TAX_RATE = 0.099  # 9.9% separate taxation (KRW 2M/4M tax-free bracket noted separately)

# Risk sizing
US_RISK_PER_TRADE = 0.01
US_STOP_PCT = 0.07
KR_RISK_PER_TRADE = 0.01
KR_STOP_PCT = 0.05

# Pension / IRP DCA
PENSION_MONTHLY_KRW = 500_000.0
PENSION_BOOST_FACTOR = 1.5  # +50% when Close < MA200
PENSION_WEIGHTS = {
    "360750.KS": 0.40,  # TIGER 미국S&P500
    "133690.KS": 0.20,  # TIGER 미국나스닥100
    "458730.KS": 0.25,  # TIGER 미국배당다우존스 (later listing handled dynamically)
    "411060.KS": 0.15,  # ACE KRX금현물
}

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
US_BENCHMARK = "SPY"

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
KR_BENCHMARK = "102110.KS"  # TIGER 200


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class Trade:
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    net_ret: float
    pnl_net: float
    hold_days: int
    exit_reason: str


@dataclass
class BacktestResult:
    name: str
    market: str
    color: str
    trades: List[Trade]
    equity_curve: pd.Series
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    expectancy: float
    total_return: float
    after_tax_return: float
    mdd: float
    bench_name: str
    bench_return: float
    bench_mdd: float


@dataclass
class PensionResult:
    name: str
    total_invested: float
    final_value: float
    total_return: float
    xirr: float
    mdd: float
    boost_months: int


# ---------------------------------------------------------------------------
# Download & Indicators
# ---------------------------------------------------------------------------
def download_ohlcv(tickers: List[str], start: str, end: str) -> Dict[str, pd.DataFrame]:
    all_tickers = list(dict.fromkeys(tickers))
    raw = yf.download(
        tickers=all_tickers,
        start=start,
        end=end,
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
            if df is not None and not df.empty:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
                df = df[df["Close"].notna() & (df["Close"] > 0)]
                if len(df) >= 30:
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    data[t] = df.sort_index()
    elif len(all_tickers) == 1:
        df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
        df = df[df["Close"].notna() & (df["Close"] > 0)]
        if len(df) >= 30:
            df.index = pd.to_datetime(df.index).tz_localize(None)
            data[all_tickers[0]] = df.sort_index()
    return data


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


def prepare_us_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c, h, l, v = out["Close"], out["High"], out["Low"], out["Volume"]
    out["MA20"] = c.rolling(20).mean()
    out["MA50"] = c.rolling(50).mean()
    out["MA150"] = c.rolling(150).mean()
    out["MA200"] = c.rolling(200).mean()
    out["MA200_20D"] = out["MA200"].shift(20)
    out["LOW_52W"] = l.rolling(252).min()
    out["HIGH_52W"] = h.rolling(252).max()
    out["PRIOR_20D_HIGH"] = h.shift(1).rolling(20).max()
    out["VOL_20D_AVG"] = v.shift(1).rolling(20).mean()

    out["SIGNAL"] = (
        (c > out["MA50"])
        & (out["MA50"] > out["MA150"])
        & (out["MA150"] > out["MA200"])
        & (out["MA200"] > out["MA200_20D"])
        & (c >= 1.25 * out["LOW_52W"])
        & (c >= 0.75 * out["HIGH_52W"])
        & (c > out["PRIOR_20D_HIGH"])
        & (v >= 1.3 * out["VOL_20D_AVG"])
    )
    out["SCORE"] = (v / out["VOL_20D_AVG"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def prepare_kr_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"]
    out["MA20"] = c.rolling(20).mean()
    out["MA60"] = c.rolling(60).mean()
    out["RSI14"] = compute_rsi(c, 14)
    near_ma20 = (c / out["MA20"] - 1.0).abs() <= 0.02
    out["SIGNAL"] = (c > out["MA60"]) & ((out["RSI14"] <= 38.0) | near_ma20)
    out["SCORE"] = (100.0 - out["RSI14"]).fillna(0.0)
    return out


def compute_mdd(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    s = series.dropna()
    if s.empty:
        return 0.0
    peak = s.cummax()
    return float((s / peak - 1.0).min())


def compute_benchmark_stats(bench_df: Optional[pd.DataFrame], start: str, end: str) -> Tuple[float, float]:
    if bench_df is None or bench_df.empty:
        return 0.0, 0.0
    sub = bench_df.loc[start:end, "Close"].dropna()
    if len(sub) < 2:
        return 0.0, 0.0
    return float(sub.iloc[-1] / sub.iloc[0] - 1.0), compute_mdd(sub / sub.iloc[0])


# ---------------------------------------------------------------------------
# Portfolio Backtest Engine (t-1 close signal -> t open entry)
# ---------------------------------------------------------------------------
def run_portfolio_backtest(
    name: str,
    market: str,
    color: str,
    data: Dict[str, pd.DataFrame],
    bench_name: str,
    bench_df: Optional[pd.DataFrame],
    stop_pct: float,
    target_pct: Optional[float],
    half_exit_target_pct: Optional[float],
    trail_ma_col: Optional[str],
    max_hold_days: int,
    max_positions: int,
    risk_per_trade: float,
    buy_cost: float,
    sell_cost: float,
    tax_rate: float,
    regime_filter_df: Optional[pd.DataFrame] = None,
    start: str = BACKTEST_START,
    end: str = BACKTEST_END,
) -> BacktestResult:
    all_dates = sorted({d for df in data.values() for d in df.loc[start:end].index})
    if not all_dates:
        return BacktestResult(
            name=name, market=market, color=color, trades=[],
            equity_curve=pd.Series(dtype=float),
            win_rate=0.0, avg_win=0.0, avg_loss=0.0, profit_factor=0.0,
            expectancy=0.0, total_return=0.0, after_tax_return=0.0, mdd=0.0,
            bench_name=bench_name, bench_return=0.0, bench_mdd=0.0,
        )

    regime_ok: Optional[pd.Series] = None
    if regime_filter_df is not None and not regime_filter_df.empty:
        bc = regime_filter_df["Close"]
        bma200 = bc.rolling(200).mean()
        regime_ok = bc > bma200

    max_pos_weight = min(1.0, risk_per_trade / stop_pct)
    cash = INITIAL_EQUITY
    positions: Dict[str, dict] = {}
    trades: List[Trade] = []
    eq_rows: List[Tuple[pd.Timestamp, float]] = []

    prev_map = {all_dates[i]: all_dates[i - 1] for i in range(1, len(all_dates))}

    for dt in all_dates:
        # 1) Exits (conservative stop-first intraday order)
        for ticker in list(positions.keys()):
            pos = positions[ticker]
            df = data[ticker]
            if dt not in df.index:
                continue
            row = df.loc[dt]
            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            pos["hold_days"] += 1
            entry_eff = pos["entry_eff"]
            stop_price = entry_eff * (1.0 - stop_pct)

            # Half-exit at +15% if enabled and not yet taken
            if half_exit_target_pct is not None and not pos["half_taken"]:
                t_price = entry_eff * (1.0 + half_exit_target_pct)
                if l <= stop_price:
                    exit_p = min(o, stop_price) if o < stop_price else stop_price
                    _close_position(positions, ticker, pos, dt, exit_p, sell_cost, "STOP", trades)
                    cash += pos["last_proceeds"]
                    continue
                if h >= t_price:
                    exit_p = max(o, t_price) if o > t_price else t_price
                    half_shares = pos["shares"] * 0.5
                    proceeds = half_shares * exit_p * (1.0 - sell_cost)
                    half_basis = pos["cost_basis"] * 0.5
                    cash += proceeds
                    pos["realized_pnl"] += proceeds - half_basis
                    pos["shares"] -= half_shares
                    pos["cost_basis"] -= half_basis
                    pos["half_taken"] = True

            # Full exit checks
            exit_p: Optional[float] = None
            reason = ""
            if l <= stop_price:
                exit_p = min(o, stop_price) if o < stop_price else stop_price
                reason = "STOP"
            elif target_pct is not None and h >= entry_eff * (1.0 + target_pct):
                tp = entry_eff * (1.0 + target_pct)
                exit_p = max(o, tp) if o > tp else tp
                reason = "TARGET"
            elif trail_ma_col is not None and pos["hold_days"] >= 2:
                ma_v = row.get(trail_ma_col, np.nan)
                if pd.notna(ma_v) and c < float(ma_v):
                    exit_p = c
                    reason = f"TRAIL_{trail_ma_col}"

            if exit_p is None and pos["hold_days"] >= max_hold_days:
                exit_p = c
                reason = "MAX_HOLD"

            if exit_p is not None:
                _close_position(positions, ticker, pos, dt, exit_p, sell_cost, reason, trades)
                cash += pos["last_proceeds"]

        # 2) Equity before new entries
        mkt_val = 0.0
        for ticker, pos in positions.items():
            df = data[ticker]
            if dt in df.index:
                pos["last_close"] = float(df.loc[dt, "Close"])
            mkt_val += pos["shares"] * pos["last_close"]
        total_eq = cash + mkt_val

        # 3) Entries from t-1 close signals
        prev_dt = prev_map.get(dt)
        can_enter = len(positions) < max_positions and cash > total_eq * 0.02
        if can_enter and prev_dt is not None and regime_ok is not None:
            can_enter = bool(regime_ok.get(prev_dt, False))

        if can_enter and prev_dt is not None:
            candidates: List[Tuple[float, str, float]] = []
            for ticker, df in data.items():
                if ticker in positions or prev_dt not in df.index or dt not in df.index:
                    continue
                if bool(df.loc[prev_dt, "SIGNAL"]):
                    op = float(df.loc[dt, "Open"])
                    if op > 0:
                        candidates.append((float(df.loc[prev_dt, "SCORE"]), ticker, op))
            candidates.sort(key=lambda x: x[0], reverse=True)

            target_alloc = total_eq * max_pos_weight
            for _, ticker, raw_op in candidates:
                if len(positions) >= max_positions or cash < total_eq * 0.02:
                    break
                alloc = min(target_alloc, cash)
                entry_eff = raw_op * (1.0 + buy_cost)
                shares = alloc / entry_eff
                cash -= alloc
                positions[ticker] = {
                    "entry_date": dt,
                    "entry_eff": entry_eff,
                    "orig_basis": alloc,
                    "cost_basis": alloc,
                    "shares": shares,
                    "hold_days": 0,
                    "half_taken": False,
                    "realized_pnl": 0.0,
                    "last_close": float(data[ticker].loc[dt, "Close"]),
                    "last_proceeds": 0.0,
                }

        # 4) EOD mark-to-market
        eod_mv = 0.0
        for ticker, pos in positions.items():
            df = data[ticker]
            if dt in df.index:
                pos["last_close"] = float(df.loc[dt, "Close"])
            eod_mv += pos["shares"] * pos["last_close"]
        eq_rows.append((dt, cash + eod_mv))

    # Close remaining open positions at final bar for trade statistics
    final_dt = all_dates[-1]
    for ticker in list(positions.keys()):
        pos = positions[ticker]
        _close_position(positions, ticker, pos, final_dt, pos["last_close"], sell_cost, "END", trades)

    eq = pd.Series([v for _, v in eq_rows], index=[d for d, _ in eq_rows], name=name)
    total_ret = float(eq.iloc[-1] / INITIAL_EQUITY - 1.0)
    after_tax = total_ret * (1.0 - tax_rate) if total_ret > 0 else total_ret
    mdd = compute_mdd(eq)

    if trades:
        rets = np.array([t.net_ret for t in trades], dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        win_rate = float(len(wins) / len(rets))
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        gw = float(sum(t.pnl_net for t in trades if t.pnl_net > 0))
        gl = float(abs(sum(t.pnl_net for t in trades if t.pnl_net <= 0)))
        pf = (gw / gl) if gl > 0 else float("inf")
        exp = float(rets.mean())
    else:
        win_rate = avg_win = avg_loss = pf = exp = 0.0

    b_ret, b_mdd = compute_benchmark_stats(bench_df, start, end)
    return BacktestResult(
        name=name, market=market, color=color, trades=trades, equity_curve=eq,
        win_rate=win_rate, avg_win=avg_win, avg_loss=avg_loss,
        profit_factor=pf, expectancy=exp,
        total_return=total_ret, after_tax_return=after_tax, mdd=mdd,
        bench_name=bench_name, bench_return=b_ret, bench_mdd=b_mdd,
    )


def _close_position(
    positions: Dict[str, dict],
    ticker: str,
    pos: dict,
    dt: pd.Timestamp,
    raw_exit_price: float,
    sell_cost: float,
    reason: str,
    trades: List[Trade],
) -> None:
    positions.pop(ticker, None)
    proceeds = pos["shares"] * raw_exit_price * (1.0 - sell_cost)
    pos["last_proceeds"] = proceeds
    pnl_total = pos["realized_pnl"] + (proceeds - pos["cost_basis"])
    net_ret = pnl_total / pos["orig_basis"] if pos["orig_basis"] > 0 else 0.0
    trades.append(
        Trade(
            ticker=ticker,
            entry_date=pos["entry_date"],
            exit_date=dt,
            net_ret=net_ret,
            pnl_net=pnl_total,
            hold_days=pos["hold_days"],
            exit_reason=reason,
        )
    )


# ---------------------------------------------------------------------------
# Standalone Quant Momentum Top-10 Quarterly Rebalance (NO Lookahead Bias)
# ---------------------------------------------------------------------------
def run_quant_momentum_backtest(
    name: str,
    market: str,
    color: str,
    data: Dict[str, pd.DataFrame],
    bench_name: str,
    bench_df: Optional[pd.DataFrame],
    top_n: int,
    buy_cost: float,
    sell_cost: float,
    tax_rate: float,
    start: str = BACKTEST_START,
    end: str = BACKTEST_END,
) -> BacktestResult:
    """
    Pure price-based classic Momentum (12-1m + 6m) Top-10 equal-weight quarterly rebalance.
    Uses ONLY historical prices up to t-1 close (no today's fundamentals, zero lookahead).
    Turnover transaction costs deducted on rebalance buys/sells.
    """
    all_dates = sorted({d for df in data.values() for d in df.loc[start:end].index})
    if len(all_dates) < 20:
        return BacktestResult(
            name=name, market=market, color=color, trades=[],
            equity_curve=pd.Series(dtype=float),
            win_rate=0.0, avg_win=0.0, avg_loss=0.0, profit_factor=0.0,
            expectancy=0.0, total_return=0.0, after_tax_return=0.0, mdd=0.0,
            bench_name=bench_name, bench_return=0.0, bench_mdd=0.0,
        )

    # First trading day of each calendar quarter
    rebal_dates = set()
    seen_yq = set()
    for d in all_dates:
        yq = (d.year, (d.month - 1) // 3 + 1)
        if yq not in seen_yq:
            seen_yq.add(yq)
            rebal_dates.add(d)

    # Precompute past-only momentum features for fast lookup
    mom_map: Dict[str, pd.DataFrame] = {}
    for t, df in data.items():
        c = df["Close"]
        r6 = c / c.shift(126) - 1.0
        r12_1 = c.shift(21) / c.shift(252) - 1.0
        mom_map[t] = pd.DataFrame({"r6": r6, "r12_1": r12_1}, index=df.index)

    prev_map = {all_dates[i]: all_dates[i - 1] for i in range(1, len(all_dates))}
    cash = INITIAL_EQUITY
    holdings: Dict[str, dict] = {}  # ticker -> {shares, cost_basis, entry_date, last_close}
    trades: List[Trade] = []
    eq_rows: List[Tuple[pd.Timestamp, float]] = []

    for dt in all_dates:
        if dt in rebal_dates:
            prev_dt = prev_map.get(dt)
            score_rows = []
            for t, df in data.items():
                if dt not in df.index:
                    continue
                if prev_dt is not None and prev_dt in mom_map[t].index:
                    mr = mom_map[t].loc[prev_dt]
                    r6_v, r12_v = float(mr["r6"]), float(mr["r12_1"])
                else:
                    # First day of backtest: look up last available bar strictly before dt
                    sub = mom_map[t].loc[: dt - pd.Timedelta(days=1)]
                    if sub.empty:
                        continue
                    r6_v, r12_v = float(sub["r6"].iloc[-1]), float(sub["r12_1"].iloc[-1])
                if np.isfinite(r6_v) or np.isfinite(r12_v):
                    score_rows.append((t, r6_v, r12_v))

            if score_rows:
                sdf = pd.DataFrame(score_rows, columns=["ticker", "r6", "r12_1"])
                s6 = sdf["r6"].rank(pct=True).fillna(0.5) * 100.0
                s12 = sdf["r12_1"].rank(pct=True).fillna(0.5) * 100.0
                sdf["score"] = 0.5 * s6 + 0.5 * s12
                selected = sdf.sort_values("score", ascending=False).head(top_n)["ticker"].tolist()
                selected_set = set(selected)

                # Liquidate entire current portfolio at today's Open? Better: sell ONLY turnover (dropped names & excess weight)
                port_val = cash
                open_prices: Dict[str, float] = {}
                for t, h in holdings.items():
                    if dt in data[t].index:
                        op = float(data[t].loc[dt, "Open"])
                        open_prices[t] = op
                        h["last_close"] = op
                    port_val += h["shares"] * h["last_close"]

                target_val = port_val / len(selected) if selected else 0.0

                # 1) Sell dropped positions fully
                for t in list(holdings.keys()):
                    if t not in selected_set:
                        h = holdings.pop(t)
                        raw_p = open_prices.get(t, h["last_close"])
                        proceeds = h["shares"] * raw_p * (1.0 - sell_cost)
                        cash += proceeds
                        pnl = proceeds - h["cost_basis"]
                        nret = pnl / h["cost_basis"] if h["cost_basis"] > 0 else 0.0
                        trades.append(Trade(
                            ticker=t, entry_date=h["entry_date"], exit_date=dt,
                            net_ret=nret, pnl_net=pnl,
                            hold_days=max(1, (dt - h["entry_date"]).days),
                            exit_reason="REBAL_OUT",
                        ))

                # 2) Trim overweight retained positions
                for t in selected:
                    if t in holdings:
                        h = holdings[t]
                        raw_p = open_prices.get(t, float(data[t].loc[dt, "Open"]))
                        cur_v = h["shares"] * raw_p
                        if cur_v > target_val * 1.02:
                            trim_v = cur_v - target_val
                            trim_sh = trim_v / raw_p
                            frac = min(1.0, trim_sh / h["shares"])
                            proceeds = trim_sh * raw_p * (1.0 - sell_cost)
                            cash += proceeds
                            h["shares"] -= trim_sh
                            h["cost_basis"] *= (1.0 - frac)

                # 3) Buy new or underweight positions
                for t in selected:
                    raw_p = float(data[t].loc[dt, "Open"])
                    if raw_p <= 0:
                        continue
                    cur_v = holdings[t]["shares"] * raw_p if t in holdings else 0.0
                    need_v = target_val - cur_v
                    if need_v > port_val * 0.005 and cash > 0:
                        alloc = min(need_v, cash)
                        eff_p = raw_p * (1.0 + buy_cost)
                        add_sh = alloc / eff_p
                        cash -= alloc
                        if t in holdings:
                            holdings[t]["shares"] += add_sh
                            holdings[t]["cost_basis"] += alloc
                            holdings[t]["last_close"] = float(data[t].loc[dt, "Close"])
                        else:
                            holdings[t] = {
                                "shares": add_sh,
                                "cost_basis": alloc,
                                "entry_date": dt,
                                "last_close": float(data[t].loc[dt, "Close"]),
                            }

        # Mark-to-market EOD
        mv = 0.0
        for t, h in holdings.items():
            if dt in data[t].index:
                h["last_close"] = float(data[t].loc[dt, "Close"])
            mv += h["shares"] * h["last_close"]
        eq_rows.append((dt, cash + mv))

    # Close remaining positions for trade statistics
    final_dt = all_dates[-1]
    for t, h in list(holdings.items()):
        proceeds = h["shares"] * h["last_close"] * (1.0 - sell_cost)
        pnl = proceeds - h["cost_basis"]
        nret = pnl / h["cost_basis"] if h["cost_basis"] > 0 else 0.0
        trades.append(Trade(
            ticker=t, entry_date=h["entry_date"], exit_date=final_dt,
            net_ret=nret, pnl_net=pnl,
            hold_days=max(1, (final_dt - h["entry_date"]).days),
            exit_reason="END",
        ))

    eq = pd.Series([v for _, v in eq_rows], index=[d for d, _ in eq_rows], name=name)
    total_ret = float(eq.iloc[-1] / INITIAL_EQUITY - 1.0)
    after_tax = total_ret * (1.0 - tax_rate) if total_ret > 0 else total_ret
    mdd = compute_mdd(eq)

    if trades:
        rets = np.array([tr.net_ret for tr in trades], dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        win_rate = float(len(wins) / len(rets))
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        gw = float(sum(tr.pnl_net for tr in trades if tr.pnl_net > 0))
        gl = float(abs(sum(tr.pnl_net for tr in trades if tr.pnl_net <= 0)))
        pf = (gw / gl) if gl > 0 else float("inf")
        exp = float(rets.mean())
    else:
        win_rate = avg_win = avg_loss = pf = exp = 0.0

    b_ret, b_mdd = compute_benchmark_stats(bench_df, start, end)
    return BacktestResult(
        name=name, market=market, color=color, trades=trades, equity_curve=eq,
        win_rate=win_rate, avg_win=avg_win, avg_loss=avg_loss,
        profit_factor=pf, expectancy=exp,
        total_return=total_ret, after_tax_return=after_tax, mdd=mdd,
        bench_name=bench_name, bench_return=b_ret, bench_mdd=b_mdd,
    )


# ---------------------------------------------------------------------------
# Pension / IRP DCA Simulation (Fixed vs 200-day MA Extra Buy)
# ---------------------------------------------------------------------------
def calc_xirr(cashflows: List[Tuple[pd.Timestamp, float]]) -> float:
    """Compute XIRR via Newton-Raphson fallback to bisection."""
    if len(cashflows) < 2:
        return 0.0
    t0 = cashflows[0][0]
    years = np.array([(d - t0).days / 365.25 for d, _ in cashflows], dtype=float)
    amounts = np.array([a for _, a in cashflows], dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(amounts / np.power(1.0 + rate, years)))

    lo, hi = -0.90, 5.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return 0.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        f_mid = npv(mid)
        if abs(f_mid) < 1e-4:
            return mid
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2.0


def run_pension_dca(
    etf_data: Dict[str, pd.DataFrame],
    use_ma200_boost: bool,
    start: str = BACKTEST_START,
    end: str = BACKTEST_END,
) -> Optional[PensionResult]:
    available = {t: df for t, df in etf_data.items() if t in PENSION_WEIGHTS and not df.empty}
    if not available:
        return None

    all_dates = sorted({d for df in available.values() for d in df.loc[start:end].index})
    if len(all_dates) < 20:
        return None

    # First trading day of each month
    month_starts = set()
    seen_ym = set()
    for d in all_dates:
        ym = (d.year, d.month)
        if ym not in seen_ym:
            seen_ym.add(ym)
            month_starts.add(d)

    ma200_map = {t: df["Close"].rolling(200).mean() for t, df in available.items()}
    shares = {t: 0.0 for t in available}
    cashflows: List[Tuple[pd.Timestamp, float]] = []
    total_invested = 0.0
    boost_months = 0
    equity_vals: List[float] = []

    for dt in all_dates:
        if dt in month_starts:
            # Active ETFs that have a price on dt (handles later listings like 458730.KS)
            active = {t: PENSION_WEIGHTS[t] for t, df in available.items() if dt in df.index}
            w_sum = sum(active.values())
            if w_sum > 0:
                month_inv = 0.0
                any_boost = False
                for t, w in active.items():
                    price = float(available[t].loc[dt, "Close"])
                    alloc = PENSION_MONTHLY_KRW * (w / w_sum)
                    ma200_val = ma200_map[t].get(dt, np.nan)
                    if use_ma200_boost and pd.notna(ma200_val) and price < float(ma200_val):
                        alloc *= PENSION_BOOST_FACTOR
                        any_boost = True
                    shares[t] += alloc / price
                    month_inv += alloc
                if any_boost:
                    boost_months += 1
                total_invested += month_inv
                cashflows.append((dt, -month_inv))

        mv = 0.0
        for t, df in available.items():
            sub = df.loc[:dt, "Close"]
            if not sub.empty:
                mv += shares[t] * float(sub.iloc[-1])
        equity_vals.append(mv)

    final_val = equity_vals[-1]
    cashflows.append((all_dates[-1], final_val))
    total_ret = (final_val / total_invested - 1.0) if total_invested > 0 else 0.0
    xirr_val = calc_xirr(cashflows)
    # Time-weighted style simple drawdown on portfolio value (after first deposit)
    eq_s = pd.Series(equity_vals, index=all_dates)
    mdd = compute_mdd(eq_s[eq_s > 0])

    label = "200일선 아래 +50% 추가적립" if use_ma200_boost else "매달 정액적립 (50만원)"
    return PensionResult(
        name=label,
        total_invested=total_invested,
        final_value=final_val,
        total_return=total_ret,
        xirr=xirr_val,
        mdd=mdd,
        boost_months=boost_months,
    )


# ---------------------------------------------------------------------------
# Save JSON for index.html & Send Telegram
# ---------------------------------------------------------------------------
def _sample_curve(series: pd.Series, target_dates: pd.DatetimeIndex) -> List[float]:
    if series is None or series.empty:
        return []
    s = series.reindex(target_dates).ffill().bfill()
    base = float(s.iloc[0])
    if base <= 0:
        return []
    return [round(float(v / base * 100.0), 1) for v in s]


def _build_window_payload(
    win_start: pd.Timestamp,
    win_end: pd.Timestamp,
    label_fmt: str,
    max_points: int,
    us_results: List[BacktestResult],
    kr_results: List[BacktestResult],
    us_bench_df: Optional[pd.DataFrame],
    kr_bench_df: Optional[pd.DataFrame],
) -> Optional[dict]:
    ref_curve = (
        us_results[0].equity_curve
        if us_results and not us_results[0].equity_curve.empty
        else (kr_results[0].equity_curve if kr_results else pd.Series(dtype=float))
    )
    if ref_curve.empty:
        return None
    sub_idx = ref_curve.loc[win_start:win_end].index
    if len(sub_idx) < 2:
        sub_idx = ref_curve.index[-min(len(ref_curve.index), 20):]
    step = max(1, len(sub_idx) // max_points)
    sample_dates = sub_idx[::step]
    if sub_idx[-1] != sample_dates[-1]:
        sample_dates = sample_dates.append(sub_idx[-1:])
    labels = [d.strftime(label_fmt) for d in sample_dates]

    def _build_side(res_list: List[BacktestResult], bench_df: Optional[pd.DataFrame], bench_name: str, tax_rate: float):
        if not res_list:
            return None
        b_close = bench_df.loc[win_start:win_end, "Close"] if bench_df is not None else pd.Series(dtype=float)
        b_curve = _sample_curve(b_close, sample_dates)
        rows = []
        for r in res_list:
            eq_sub = r.equity_curve.loc[win_start:win_end].dropna()
            if len(eq_sub) >= 2 and float(eq_sub.iloc[0]) > 0:
                total_ret = float(eq_sub.iloc[-1] / eq_sub.iloc[0] - 1.0)
                mdd_v = compute_mdd(eq_sub)
            else:
                total_ret = r.total_return
                mdd_v = r.mdd
            after_tax = total_ret * (1.0 - tax_rate) if total_ret > 0 else total_ret

            w_trades = [t for t in r.trades if win_start <= t.exit_date <= win_end]
            if w_trades:
                rets = np.array([t.net_ret for t in w_trades], dtype=float)
                wins = rets[rets > 0]
                losses = rets[rets <= 0]
                win_rate = float(len(wins) / len(rets))
                avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
                avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
                gw = float(sum(t.pnl_net for t in w_trades if t.pnl_net > 0))
                gl = float(abs(sum(t.pnl_net for t in w_trades if t.pnl_net <= 0)))
                pf = (gw / gl) if gl > 0 else float("inf")
                exp = float(rets.mean())
            else:
                win_rate = avg_win = avg_loss = pf = exp = 0.0

            rows.append({
                "name": r.name,
                "color": r.color,
                "trades": len(w_trades),
                "winRate": round(win_rate * 100.0, 1),
                "avgWin": round(avg_win * 100.0, 2),
                "avgLoss": round(avg_loss * 100.0, 2),
                "profitFactor": round(pf, 2) if np.isfinite(pf) else 99.9,
                "expectancy": round(exp * 100.0, 2),
                "totalReturn": round(total_ret * 100.0, 1),
                "afterTaxReturn": round(after_tax * 100.0, 1),
                "mdd": round(mdd_v * 100.0, 1),
                "curve": _sample_curve(r.equity_curve.loc[win_start:win_end], sample_dates),
            })
        return {
            "benchmarkName": bench_name,
            "benchmarkCurve": b_curve,
            "strategies": rows,
        }

    return {
        "period": f"{sample_dates[0].strftime('%Y-%m-%d')} ~ {sample_dates[-1].strftime('%Y-%m-%d')}",
        "labels": labels,
        "US": _build_side(us_results, us_bench_df, US_BENCHMARK, US_TAX_RATE),
        "KR": _build_side(kr_results, kr_bench_df, "TIGER 200 (102110.KS)", KR_ISA_TAX_RATE),
    }


def save_backtest_json(
    us_results: List[BacktestResult],
    kr_results: List[BacktestResult],
    us_bench_df: Optional[pd.DataFrame],
    kr_bench_df: Optional[pd.DataFrame],
    pension_results: List[PensionResult],
    path: str = "data/backtest.json",
) -> None:
    ref_curve = (
        us_results[0].equity_curve
        if us_results and not us_results[0].equity_curve.empty
        else (kr_results[0].equity_curve if kr_results else pd.Series(dtype=float))
    )
    if ref_curve.empty:
        return

    end_dt = ref_curve.index[-1]
    start_5y = ref_curve.index[0]
    period_defs = [
        ("1M", end_dt - pd.Timedelta(days=30), "%m.%d", 60),
        ("3M", end_dt - pd.Timedelta(days=91), "%m.%d", 60),
        ("6M", end_dt - pd.Timedelta(days=182), "%y.%m.%d", 60),
        ("1Y", end_dt - pd.Timedelta(days=365), "%y.%m", 60),
        ("3Y", end_dt - pd.Timedelta(days=1095), "%y.%m", 60),
        ("5Y", start_5y, "%y.%m", 40),
    ]
    periods: Dict[str, dict] = {}
    for key, w_start, fmt, max_pts in period_defs:
        wp = _build_window_payload(
            max(w_start, start_5y), end_dt, fmt, max_pts,
            us_results, kr_results, us_bench_df, kr_bench_df,
        )
        if wp is not None:
            periods[key] = wp

    p5 = periods.get("5Y") or next(iter(periods.values()))
    kst_now = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    payload = {
        "period": f"{BACKTEST_START} ~ {BACKTEST_END}",
        "updatedAt": kst_now,
        "labels": p5["labels"],
        "US": p5["US"],
        "KR": p5["KR"],
        "periods": periods,
        "quantNote": "과거 시점(2022~2024) 재무(PE/ROE/부채비율)는 무료 yfinance 미제공으로, 미래참조 편향 방지를 위해 순수 12-1m + 6m 가격 모멘텀 Top 10 분기 리밸런싱으로만 백테스트했습니다.",
        "pension": [
            {
                "name": p.name,
                "totalInvested": round(p.total_invested),
                "finalValue": round(p.final_value),
                "totalReturn": round(p.total_return * 100.0, 1),
                "xirr": round(p.xirr * 100.0, 1),
                "mdd": round(p.mdd * 100.0, 1),
                "boostMonths": p.boost_months,
            }
            for p in pension_results
        ],
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] Saved {out_path}")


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


def build_report(
    us_results: List[BacktestResult],
    kr_results: List[BacktestResult],
    pension_results: List[PensionResult],
) -> str:
    lines = [
        f"5년 통합 백테스트 리포트 ({BACKTEST_START} ~ {BACKTEST_END})",
        "※ 2022년 하락장 포함 / 시그널(t종가) -> 진입(t+1시가)",
        "",
    ]
    if us_results:
        r0 = us_results[0]
        lines.append(f"[1. 미국 미너비니 돌파 · 최대 7종목 · 왕복비용 0.20%]")
        lines.append(f"기준 SPY: {r0.bench_return*100:+.1f}% (MDD {r0.bench_mdd*100:.1f}%)")
        for r in us_results:
            pf_s = f"{r.profit_factor:.2f}" if np.isfinite(r.profit_factor) else "INF"
            lines.append(
                f"- {r.name}: {len(r.trades)}건 | 승률 {r.win_rate*100:.1f}% | "
                f"PF {pf_s} | 기대값 {r.expectancy*100:+.2f}% | "
                f"수익 {r.total_return*100:+.1f}% (세후근사 {r.after_tax_return*100:+.1f}%) | MDD {r.mdd*100:.1f}%"
            )
        lines.append("")

    if kr_results:
        r0 = kr_results[0]
        lines.append(f"[2. 한국 ISA 눌림목 · 최대 5종목 · 왕복비용·세금 0.31%]")
        lines.append(f"기준 TIGER 200: {r0.bench_return*100:+.1f}% (MDD {r0.bench_mdd*100:.1f}%)")
        for r in kr_results:
            pf_s = f"{r.profit_factor:.2f}" if np.isfinite(r.profit_factor) else "INF"
            lines.append(
                f"- {r.name}: {len(r.trades)}건 | 승률 {r.win_rate*100:.1f}% | "
                f"PF {pf_s} | 기대값 {r.expectancy*100:+.2f}% | "
                f"수익 {r.total_return*100:+.1f}% (세후근사 {r.after_tax_return*100:+.1f}%) | MDD {r.mdd*100:.1f}%"
            )
        lines.append("")

    if pension_results:
        lines.append("[3. 연금저축·IRP 적립식 비교 · 월 50만원 기본]")
        for p in pension_results:
            lines.append(
                f"- {p.name}: 총투입 {p.total_invested:,.0f}원 -> 평가 {p.final_value:,.0f}원 | "
                f"수익 {p.total_return*100:+.1f}% | XIRR {p.xirr*100:+.1f}% | "
                f"MDD {p.mdd*100:.1f}% | 추가적립 {p.boost_months}개월"
            )
        lines.append("")

    lines.extend([
        "[유의사항]",
        "- 퀀트 한계: 무료 yfinance는 과거 시점(2022~2024) 재무 데이터를 제공하지 않아, 가치/퀄리티 없이 순수 12-1m+6m 모멘텀 Top 10 분기 리밸런싱으로만 검증했습니다.",
        "- 생존 편향: 현재 워치리스트/주도주 기준이라 상장폐지·탈락 종목 제외.",
        "- 세금 근사: 미국 양도세 22%(연 250만원 공제 미반영), 한국 ISA 9.9%(비과세 200/400만원 미반영).",
        "- 환율(USD/KRW) 변동 효과 및 ETF 배당 재투자 세부 과세는 별도 모델링하지 않음.",
    ])
    return "\n".join(lines)


def main() -> int:
    print(f"Downloading US data ({WARMUP_START} ~ {BACKTEST_END})...")
    us_raw = download_ohlcv(US_UNIVERSE + [US_BENCHMARK], WARMUP_START, BACKTEST_END)
    us_bench = us_raw.pop(US_BENCHMARK, None)
    us_data = {t: prepare_us_indicators(df) for t, df in us_raw.items()}

    print(f"Downloading KR data ({WARMUP_START} ~ {BACKTEST_END})...")
    kr_raw = download_ohlcv(KR_UNIVERSE + [KR_BENCHMARK], WARMUP_START, BACKTEST_END)
    kr_bench = kr_raw.pop(KR_BENCHMARK, None)
    kr_data = {t: prepare_kr_indicators(df) for t, df in kr_raw.items()}

    print(f"Downloading Pension ETF data ({WARMUP_START} ~ {BACKTEST_END})...")
    etf_raw = download_ohlcv(list(PENSION_WEIGHTS.keys()), WARMUP_START, BACKTEST_END)

    if not us_data and not kr_data and not etf_raw:
        print("[ERROR] No market data downloaded. Aborting without fabricating results.")
        return 1

    us_results: List[BacktestResult] = []
    if us_data:
        us_specs = [
            ("고정 -7%/+15% (레짐 ON)", "#38bdf8", 0.15, None, None, us_bench),
            ("고정 -7%/+15% (레짐 OFF)", "#64748b", 0.15, None, None, None),
            ("반익절 +15% + MA20 (레짐 ON)", "#10b981", None, 0.15, "MA20", us_bench),
            ("트레일링 MA50 (레짐 ON)", "#a78bfa", None, None, "MA50", us_bench),
            ("트레일링 MA50 (레짐 OFF)", "#f59e0b", None, None, "MA50", None),
        ]
        for label, color, tgt, half_tgt, trail_col, reg_df in us_specs:
            us_results.append(
                run_portfolio_backtest(
                    name=label, market="US", color=color, data=us_data,
                    bench_name=US_BENCHMARK, bench_df=us_bench,
                    stop_pct=US_STOP_PCT, target_pct=tgt,
                    half_exit_target_pct=half_tgt, trail_ma_col=trail_col,
                    max_hold_days=60, max_positions=US_MAX_POSITIONS,
                    risk_per_trade=US_RISK_PER_TRADE,
                    buy_cost=US_BUY_COST, sell_cost=US_SELL_COST,
                    tax_rate=US_TAX_RATE, regime_filter_df=reg_df,
                )
            )
        us_results.append(
            run_quant_momentum_backtest(
                name="퀀트 모멘텀 Top10 (분기)", market="US", color="#f472b6",
                data=us_data, bench_name=US_BENCHMARK, bench_df=us_bench,
                top_n=10, buy_cost=US_BUY_COST, sell_cost=US_SELL_COST,
                tax_rate=US_TAX_RATE,
            )
        )

    kr_results: List[BacktestResult] = []
    if kr_data:
        kr_results.append(
            run_portfolio_backtest(
                name="KR ISA 눌림 -5%/+10% (40d)", market="KR", color="#10b981", data=kr_data,
                bench_name="TIGER 200 (102110.KS)", bench_df=kr_bench,
                stop_pct=KR_STOP_PCT, target_pct=0.10,
                half_exit_target_pct=None, trail_ma_col=None,
                max_hold_days=40, max_positions=KR_MAX_POSITIONS,
                risk_per_trade=KR_RISK_PER_TRADE,
                buy_cost=KR_BUY_COST, sell_cost=KR_SELL_COST,
                tax_rate=KR_ISA_TAX_RATE, regime_filter_df=None,
            )
        )

        kr_results.append(
            run_quant_momentum_backtest(
                name="퀀트 모멘텀 Top10 (분기)", market="KR", color="#f472b6",
                data=kr_data, bench_name="TIGER 200 (102110.KS)", bench_df=kr_bench,
                top_n=10, buy_cost=KR_BUY_COST, sell_cost=KR_SELL_COST,
                tax_rate=KR_ISA_TAX_RATE,
            )
        )

    pension_results: List[PensionResult] = []
    if etf_raw:
        p_fixed = run_pension_dca(etf_raw, use_ma200_boost=False)
        p_boost = run_pension_dca(etf_raw, use_ma200_boost=True)
        pension_results = [p for p in (p_fixed, p_boost) if p is not None]

    save_backtest_json(us_results, kr_results, us_bench, kr_bench, pension_results)
    report = build_report(us_results, kr_results, pension_results)
    print("\n" + report)
    send_telegram_message(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
