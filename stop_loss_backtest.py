"""
Same entry as simple_95_3min.py (buy the favored side when it's >= price_threshold
with time_threshold_s left), but now with an optional STOP-LOSS: if the price on
your side falls to stop_price or below before settlement, exit there instead of
riding it to a possible total loss.

IMPORTANT LIMITATION: candlesticks here are 1-minute resolution, and you're
entering with only ~2 minutes left, so there are only 1-2 more candles to even
check for a stop trigger. This is an approximation, not a tick-precise
simulation -- a lot can happen inside a single 1-minute bar that this can't see.
Two consequences:
  - It will UNDER-count stop triggers that happened and reverted within the same
    minute bar (since we only see that bar's low/high, we know the low occurred
    but not whether it also would have recovered before you could act on a
    real-time price feed with sub-minute latency).
  - The assumed fill price (exactly your stop level) is optimistic -- real
    execution during a fast-moving final minute could easily slip past it.
Treat these numbers as a directional read (does stopping out INSTEAD OF holding
look better or worse), not a precise dollar forecast.

Usage:
    python stop_loss_backtest.py --candles kalshi_btc15m.csv --meta kalshi_btc15m_meta.csv \
        --price-threshold 0.95 --time-threshold 120 --stop-price 0.85 --stake 100

    # compare against no stop-loss at all:
    python stop_loss_backtest.py --candles kalshi_btc15m.csv --meta kalshi_btc15m_meta.csv \
        --price-threshold 0.95 --time-threshold 120 --stake 100
"""

import argparse
import math
import pandas as pd


def to_unix_ts(series):
    numeric = pd.to_numeric(series, errors="coerce")
    iso = pd.to_datetime(series, errors="coerce", utc=True)
    iso_as_unix = iso.astype("int64") // 10**9
    return numeric.fillna(iso_as_unix)


def kalshi_fee(price, contracts=1):
    return math.ceil(0.07 * contracts * price * (1 - price) * 100) / 100.0


def find_entry(g, close_ts, price_threshold, time_threshold_s):
    g = g.assign(seconds_left=close_ts - g["end_period_ts"])
    candidates = g[g["seconds_left"] <= time_threshold_s].sort_values("end_period_ts")
    if candidates.empty:
        return None
    row = candidates.iloc[0]
    yes_price = row.get("price_close")
    if yes_price is None or pd.isna(yes_price):
        return None
    yes_price = float(yes_price)

    if yes_price >= price_threshold:
        side = "yes"
        ask = row.get("yes_ask_close")
        entry_price = float(ask) if ask is not None and not pd.isna(ask) else yes_price
    elif yes_price <= (1 - price_threshold):
        side = "no"
        yes_bid = row.get("yes_bid_close")
        entry_price = 1 - float(yes_bid) if yes_bid is not None and not pd.isna(yes_bid) else (1 - yes_price)
    else:
        return None

    entry_price = min(max(entry_price, 0.01), 0.99)
    return {"entry_ts": row["end_period_ts"], "side": side, "entry_price": entry_price}


def check_stop(g, entry_ts, side, stop_price):
    """Walk forward through candles after entry looking for the side's price
    dropping to stop_price or below. Uses candle low (for yes) / candle high
    (for no, since no_price = 1 - yes_price) as the approximation."""
    later = g[g["end_period_ts"] > entry_ts].sort_values("end_period_ts")
    for _, row in later.iterrows():
        if side == "yes":
            side_low = row.get("price_low")
            if side_low is None or pd.isna(side_low):
                continue
            side_low = float(side_low)
        else:
            price_high = row.get("price_high")
            if price_high is None or pd.isna(price_high):
                continue
            side_low = 1 - float(price_high)

        if side_low <= stop_price:
            return row["end_period_ts"]
    return None


def run(candles_df, meta_df, price_threshold, time_threshold_s, stake_dollars, stop_price=None):
    meta_df = meta_df.copy()
    meta_df["close_time"] = to_unix_ts(meta_df["close_time"])
    meta = meta_df.set_index("ticker")

    trades = []
    for ticker, g in candles_df.groupby("ticker"):
        if ticker not in meta.index:
            continue
        close_ts = meta.loc[ticker, "close_time"]
        result = meta.loc[ticker, "result"]
        if pd.isna(close_ts) or result not in ("yes", "no"):
            continue

        g_sorted = g.sort_values("end_period_ts")
        entry = find_entry(g_sorted, close_ts, price_threshold, time_threshold_s)
        if entry is None:
            continue

        side = entry["side"]
        entry_price = entry["entry_price"]
        contracts = int(stake_dollars // entry_price)
        if contracts < 1:
            continue
        cost = contracts * entry_price
        entry_fee = kalshi_fee(entry_price, contracts)

        stop_ts = None
        if stop_price is not None:
            stop_ts = check_stop(g_sorted, entry["entry_ts"], side, stop_price)

        if stop_ts is not None:
            exit_fee = kalshi_fee(stop_price, contracts)
            proceeds = contracts * stop_price
            pnl = proceeds - cost - entry_fee - exit_fee
            outcome = "stopped_out"
            won = False  # counted separately below as "stopped" not "held-loss"
        else:
            won = (side == result)
            payout = contracts * 1.0 if won else 0.0
            pnl = payout - cost - entry_fee
            outcome = "held_win" if won else "held_loss"

        trades.append({
            "ticker": ticker, "side": side, "entry_price": entry_price,
            "contracts": contracts, "cost": cost, "outcome": outcome,
            "won": won, "pnl": pnl,
        })

    return pd.DataFrame(trades)


def summarize(trades, label):
    if trades.empty:
        print(f"\n=== {label}: no trades ===")
        return
    n = len(trades)
    total_pnl = trades["pnl"].sum()
    total_staked = trades["cost"].sum()
    held_wins = (trades["outcome"] == "held_win").sum()
    held_losses = (trades["outcome"] == "held_loss").sum()
    stopped = (trades["outcome"] == "stopped_out").sum()

    print(f"\n=== {label} ===")
    print(f"  n trades: {n}")
    print(f"  held to settlement -> win: {held_wins}, loss: {held_losses}")
    print(f"  stopped out early: {stopped}")
    print(f"  total P&L: ${total_pnl:,.2f}")
    print(f"  total staked: ${total_staked:,.2f}")
    print(f"  ROI on staked: {total_pnl/total_staked:.2%}")
    print(f"  avg P&L per trade: ${total_pnl/n:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candles", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--price-threshold", type=float, default=0.95)
    ap.add_argument("--time-threshold", type=int, default=120)
    ap.add_argument("--stake", type=float, default=100.0)
    ap.add_argument("--stop-price", type=float, default=None,
                     help="exit if price on your side drops to this level or below; "
                          "omit to see baseline (hold every trade to settlement)")
    ap.add_argument("--sweep", action="store_true",
                     help="try a range of stop-loss levels and compare them all")
    args = ap.parse_args()

    candles_df = pd.read_csv(args.candles)
    meta_df = pd.read_csv(args.meta)

    baseline = run(candles_df, meta_df, args.price_threshold, args.time_threshold,
                    args.stake, stop_price=None)
    summarize(baseline, "Baseline (hold every trade to settlement)")

    if args.sweep:
        for sp in [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50]:
            trades = run(candles_df, meta_df, args.price_threshold, args.time_threshold,
                          args.stake, stop_price=sp)
            summarize(trades, f"Stop-loss at {sp}")
        return

    if args.stop_price is not None:
        stopped = run(candles_df, meta_df, args.price_threshold, args.time_threshold,
                       args.stake, stop_price=args.stop_price)
        summarize(stopped, f"With stop-loss at {args.stop_price}")
        stopped.to_csv("stop_loss_trades.csv", index=False)
        print("\nWrote stop_loss_trades.csv")


if __name__ == "__main__":
    main()