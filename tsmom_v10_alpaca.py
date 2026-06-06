"""
Vol-Scaled TSMOM v10 — Alpaca Paper Trader
------------------------------------------
Mirrors tsmom_v10.py logic exactly:
  Universe  : SPY, TLT, GLD, DBC  (cash proxy: SHY)
  Signal    : 12m momentum (skip 1m), 3m confirmation (50% scalar if negative)
  Sizing    : inverse-vol (60d) → portfolio vol target 12% → DBC carry gate
  Carry gate: DBC roll yield (TotalReturn - Raw price return over 21d)
              Backwardated+stable → 1.0 | Deteriorating → 0.75 | Contango → 0.5
              Full exit only when 12m momentum turns negative (signals loop)
              Freed DBC weight → SHY (not redistributed to other ETFs)
  Rebalance : last trading day of each month, ~16:15 ET (after close)
              Orders execute as DAY market orders at next open.

Run monthly on the last trading day of each month via scheduler or cron.
Set ALLOCATION to 0.50 for first 30 live days, raise to 1.0 after.

Environment variables required:
  ALPACA_PAPER_KEY    — paper trading API key
  ALPACA_PAPER_SECRET — paper trading secret key
"""

import json
import logging
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas_market_calendars as mcal

import numpy as np
import pandas as pd
import yfinance as yf

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

# ── Credentials ───────────────────────────────────────────────────────────────
API_KEY    = os.environ.get("ALPACA_PAPER_KEY")
SECRET_KEY = os.environ.get("ALPACA_PAPER_SECRET")

if not API_KEY or not SECRET_KEY:
    print("ERROR: ALPACA_PAPER_KEY and ALPACA_PAPER_SECRET must be set.")
    sys.exit(1)

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)

# ── Strategy parameters (locked — do not tune) ────────────────────────────────
ETFS               = ["SPY", "TLT", "GLD", "DBC"]
CASH_PROXY         = "SHY"
MOMENTUM_MONTHS    = 12
SKIP_MONTHS        = 1
CONFIRM_MONTHS     = 3
VOL_WINDOW         = 60      # trading days
TARGET_PORT_VOL    = 0.12
WEAK_SIGNAL_SCALAR = 0.50
ROLL_WINDOW        = 21      # trading days for roll yield
SLOPE_THRESHOLD    = 0.005

ALLOCATION         = 0.50    # raise to 1.0 after 30 live days
HISTORY_DAYS       = 400     # calendar days to fetch (covers 12m + vol window)

# ── Paths ─────────────────────────────────────────────────────────────────────
DIR        = Path(__file__).parent
STATE_FILE = DIR / "tsmom_v10_state.json"
LOG_FILE   = DIR / "tsmom_v10_log.txt"

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── Last-trading-day guard ────────────────────────────────────────────────────
def is_last_trading_day_of_month() -> bool:
    """Returns True only on the last NYSE trading day of the current month."""
    nyse = mcal.get_calendar("NYSE")
    today = date.today()
    # Get all trading days this month
    first = today.replace(day=1)
    last  = (first.replace(month=first.month % 12 + 1, day=1)
             if first.month < 12
             else first.replace(year=first.year + 1, month=1, day=1)) - timedelta(days=1)
    schedule = nyse.schedule(start_date=first.isoformat(), end_date=last.isoformat())
    if schedule.empty:
        return False
    last_trading_day = schedule.index[-1].date()
    return today == last_trading_day

# ── State ─────────────────────────────────────────────────────────────────────
def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"last_rebalance": None, "rebalance_count": 0}

def save_state(s: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(s, f, indent=2, default=str)

# ── Market data ───────────────────────────────────────────────────────────────
def fetch_closes(ticker: str, days: int, adjusted: bool = True) -> pd.Series:
    df = yf.download(ticker, period=f"{days}d", progress=False, auto_adjust=adjusted)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    closes = df["Close"].squeeze().dropna()
    if len(closes) < 60:
        raise RuntimeError(f"Insufficient history for {ticker}: {len(closes)} bars")
    return closes

# ── Roll yield gate ───────────────────────────────────────────────────────────
def dbc_carry_scalar(total_closes: pd.Series, raw_closes: pd.Series) -> float:
    """
    roll_yield = total_return_21d - price_return_21d
    Positive = backwardation, negative = contango.
    Returns scalar: 1.0 / 0.75 / 0.50  (never 0.0 — full exit via momentum only)
    """
    if len(total_closes) < ROLL_WINDOW * 2 + 2 or len(raw_closes) < ROLL_WINDOW * 2 + 2:
        log.warning("DBC carry: insufficient history, defaulting to 1.0")
        return 1.0

    total_ret_now  = (total_closes.iloc[-1] / total_closes.iloc[-(ROLL_WINDOW + 1)]) - 1.0
    price_ret_now  = (raw_closes.iloc[-1]   / raw_closes.iloc[-(ROLL_WINDOW + 1)])   - 1.0
    roll_yield_now = total_ret_now - price_ret_now

    total_ret_1m   = (total_closes.iloc[-(ROLL_WINDOW + 1)] /
                      total_closes.iloc[-(ROLL_WINDOW * 2 + 1)]) - 1.0
    price_ret_1m   = (raw_closes.iloc[-(ROLL_WINDOW + 1)] /
                      raw_closes.iloc[-(ROLL_WINDOW * 2 + 1)]) - 1.0
    roll_yield_1m  = total_ret_1m - price_ret_1m
    slope_change   = roll_yield_now - roll_yield_1m

    if roll_yield_now <= 0:
        scalar = 0.50
        state  = f"CONTANGO(ry={roll_yield_now:.3f}) -> 0.50"
    elif slope_change < -SLOPE_THRESHOLD:
        scalar = 0.75
        state  = f"DETERIORATING(ry={roll_yield_now:.3f} dslope={slope_change:.3f}) -> 0.75"
    else:
        scalar = 1.00
        state  = f"BACKWARDATED(ry={roll_yield_now:.3f}) -> 1.00"

    log.info(f"DBC carry gate: {state}")
    return scalar

# ── Signal computation ────────────────────────────────────────────────────────
def compute_signals(price_data: dict[str, pd.Series]) -> list[tuple]:
    """Returns list of (ticker, realized_vol, mom_3m) for eligible assets."""
    skip_td     = SKIP_MONTHS * 21
    lookback_td = (MOMENTUM_MONTHS + SKIP_MONTHS) * 21
    confirm_td  = CONFIRM_MONTHS * 21

    signals = []
    for ticker, prices in price_data.items():
        if len(prices) < max(lookback_td + 5, VOL_WINDOW + 5):
            log.warning(f"{ticker}: insufficient history ({len(prices)} bars), skipping")
            continue

        mom_12m = (prices.iloc[-(skip_td + 1)] / prices.iloc[-(lookback_td + 1)]) - 1.0
        if mom_12m <= 0:
            log.info(f"{ticker}: 12m mom={mom_12m:+.2%} → skip (negative)")
            continue

        mom_3m = (prices.iloc[-1] / prices.iloc[-(confirm_td + 1)]) - 1.0 \
                 if len(prices) >= confirm_td + 2 else 1.0

        vol = prices.iloc[-VOL_WINDOW:].pct_change().dropna().std() * np.sqrt(252)
        if vol <= 1e-6:
            continue

        log.info(f"{ticker}: 12m mom={mom_12m:+.2%}  3m mom={mom_3m:+.2%}  vol={vol:.2%}")
        signals.append((ticker, vol, mom_3m))

    return signals

# ── Target weights ────────────────────────────────────────────────────────────
def compute_target_weights(
    signals: list[tuple],
    price_data: dict[str, pd.Series],
    carry: float,
) -> dict[str, float]:
    """
    Returns {ticker: weight} including SHY for cash.
    Weights sum to ~1.0.
    """
    if not signals:
        return {CASH_PROXY: 1.0}

    # Layer 1: inverse-vol + 3m confirmation
    raw_w = {}
    for ticker, vol, mom_3m in signals:
        conf = 1.0 if mom_3m >= 0 else WEAK_SIGNAL_SCALAR
        raw_w[ticker] = (1.0 / vol) * conf

    total = sum(raw_w.values())
    base_w = {t: w / total for t, w in raw_w.items()}

    # Layer 2: portfolio vol scaling
    port_rets = None
    for ticker, w in base_w.items():
        if ticker not in price_data:
            continue
        asset_rets = price_data[ticker].iloc[-VOL_WINDOW:].pct_change().dropna()
        weighted   = asset_rets * w
        port_rets  = weighted if port_rets is None else port_rets.add(weighted, fill_value=0)

    if port_rets is None or len(port_rets) < 10:
        port_vol = np.mean([v for _, v, _ in signals]) / np.sqrt(len(signals))
    else:
        port_vol = port_rets.std() * np.sqrt(252)

    port_vol  = max(port_vol, 1e-6)
    scale     = min(1.0, TARGET_PORT_VOL / port_vol)
    final_w   = {t: w * scale for t, w in base_w.items()}
    cash_w    = max(0.0, 1.0 - scale)

    log.info(f"Port vol={port_vol:.2%}  scale={scale:.2f}  cash before gate={cash_w:.2%}")

    # Layer 3: DBC carry gate → freed weight to SHY
    if "DBC" in final_w:
        dbc_full    = final_w["DBC"]
        dbc_held    = dbc_full * carry
        dbc_to_cash = dbc_full * (1.0 - carry)
        final_w["DBC"] = dbc_held
        cash_w += dbc_to_cash
        log.info(f"DBC carry={carry:.2f}: held={dbc_held:.2%}  to_cash={dbc_to_cash:.2%}")

    if cash_w > 1e-4:
        final_w[CASH_PROXY] = cash_w

    return final_w

# ── Alpaca helpers ────────────────────────────────────────────────────────────
def get_portfolio_value() -> float:
    return float(trading.get_account().portfolio_value)

def get_positions() -> dict[str, float]:
    positions = {}
    for p in trading.get_all_positions():
        positions[p.symbol] = float(p.market_value)
    return positions

def place_order(ticker: str, side: OrderSide, notional: float):
    if notional < 1.0:
        return
    req = MarketOrderRequest(
        symbol=ticker,
        notional=round(notional, 2),
        side=side,
        time_in_force=TimeInForce.DAY,
    )
    order = trading.submit_order(req)
    log.info(f"ORDER  {side.value.upper():4s}  {ticker:4s}  ${notional:,.2f}  id={order.id}")
    return order

def get_position_qty(ticker: str) -> float:
    try:
        pos = trading.get_open_position(ticker)
        return float(pos.qty)
    except Exception:
        return 0.0

def liquidate_position(ticker: str):
    """Sell entire position by qty to avoid fractional rounding errors."""
    qty = get_position_qty(ticker)
    if qty <= 0:
        return
    req = MarketOrderRequest(
        symbol=ticker,
        qty=qty,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.DAY,
    )
    order = trading.submit_order(req)
    log.info(f"ORDER  SELL  {ticker:4s}  qty={qty}  id={order.id}")

def rebalance_portfolio(target_weights: dict[str, float], portfolio_value: float):
    """
    Sell exiting/reducing positions first (by qty), then buy by notional.
    All orders are market DAY orders — execute at next open.
    """
    effective_value = portfolio_value * ALLOCATION
    current         = get_positions()
    all_tickers     = set(target_weights.keys()) | set(current.keys())

    sells, buys = [], []
    for ticker in all_tickers:
        target_val  = target_weights.get(ticker, 0.0) * effective_value
        current_val = current.get(ticker, 0.0)
        diff        = target_val - current_val

        if diff < -50:
            sells.append(ticker)
        elif diff > 50:
            buys.append((ticker, diff))

    log.info(f"Rebalance: {len(sells)} sells, {len(buys)} buys  "
             f"(effective=${effective_value:,.0f})")

    for ticker in sells:
        liquidate_position(ticker)

    for ticker, notional in buys:
        place_order(ticker, OrderSide.BUY, notional)

# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    if not is_last_trading_day_of_month():
        log.info(f"Today ({date.today()}) is not the last trading day of the month — skipping.")
        return

    log.info("=== TSMOM v10 - monthly rebalance ===")
    state = load_state()

    # ── Fetch adjusted closes for all ETFs ────────────────────────────────────
    log.info("Fetching price data...")
    price_data = {}
    for ticker in ETFS:
        try:
            price_data[ticker] = fetch_closes(ticker, HISTORY_DAYS, adjusted=True)
            log.info(f"  {ticker}: {len(price_data[ticker])} bars  "
                     f"last={price_data[ticker].iloc[-1]:.2f}")
        except RuntimeError as e:
            log.error(str(e))

    if not price_data:
        log.error("No price data fetched — aborting.")
        sys.exit(1)

    # ── Fetch raw (unadjusted) DBC for roll yield ─────────────────────────────
    dbc_raw = None
    try:
        dbc_raw = fetch_closes("DBC", HISTORY_DAYS, adjusted=False)
        log.info(f"  DBC (raw): {len(dbc_raw)} bars")
    except RuntimeError as e:
        log.warning(f"DBC raw fetch failed: {e} — defaulting carry scalar to 1.0")

    # ── Compute carry scalar ──────────────────────────────────────────────────
    carry = 1.0
    if dbc_raw is not None and "DBC" in price_data:
        carry = dbc_carry_scalar(price_data["DBC"], dbc_raw)

    # ── Compute signals ───────────────────────────────────────────────────────
    signals = compute_signals(price_data)
    log.info(f"Signals: {[t for t,_,_ in signals] if signals else 'none → 100% SHY'}")

    # ── Compute target weights ────────────────────────────────────────────────
    target_weights = compute_target_weights(signals, price_data, carry)

    log.info("Target weights:")
    for ticker, w in sorted(target_weights.items(), key=lambda x: -x[1]):
        log.info(f"  {ticker:4s}  {w:.2%}")

    # ── Execute rebalance ─────────────────────────────────────────────────────
    portfolio_value = get_portfolio_value()
    log.info(f"Portfolio value: ${portfolio_value:,.2f}")
    rebalance_portfolio(target_weights, portfolio_value)

    state["last_rebalance"]  = date.today().isoformat()
    state["rebalance_count"] = state.get("rebalance_count", 0) + 1
    save_state(state)

    log.info(f"Rebalance #{state['rebalance_count']} complete.")
    log.info("=== done ===\n")

if __name__ == "__main__":
    run()
