"""
Backtest: "buy the favored side late, when it's far from the strike."

Signal, per 15-min market, evaluated on each 1-min candle as time ticks
towards close:
  - distance_from_mid = abs(yes_price - 0.5)   # how "far from the target" the
    contract is pricing it (0 = coin flip, 0.5 = certain). This is the
    tradeable proxy for "BTC price is far from the strike" -- the contract
    price already embeds the market's estimate of that distance. (See the
    bottom of this file for how to swap in a literal $-distance-from-strike
    using an external BTC spot feed instead.)
  - seconds_left = close_time - candle_end_ts

Entry rule: the FIRST candle where distance_from_mid >= DIST_THRESHOLD AND
seconds_left <= TIME_THRESHOLD triggers a single buy of 1 contract on
whichever side the contract is currently favoring (YES if yes_price > 0.5,
NO if yes_price < 0.5), at that candle's ask price. Held to settlement
(no early exit -- these contracts settle in minutes anyway).

Usage:
    pip install pandas numpy

    python backtest.py --candles kalshi_btc15m.csv \
                        --meta kalshi_btc15m_meta.csv \
                        --dist-threshold 0.35 --time-threshold 120

    # or grid-search thresholds:
    python backtest.py --candles kalshi_btc15m.csv \
                        --meta kalshi_btc15m_meta.csv --grid
"""

import argparse
import math
import numpy as np
import pandas as pd


def to_unix_ts(series):
    """meta close_time can come back as a unix int, a unix-looking string,
    or an ISO8601 string depending on what the API returned -- normalize
    all of those to int seconds since epoch."""
    numeric = pd.to_numeric(series, errors="coerce")
    iso = pd.to_datetime(series, errors="coerce", utc=True)
    iso_as_unix = iso.astype("int64") // 10**9
    return numeric.fillna(iso_as_unix)


def kalshi_fee(price, contracts=1):
    """Kalshi's published per-contract fee formula: fee = ceil(0.07 * n * p * (1-p) * 100) / 100
    This is the *standard* schedule; crypto markets have at times used a
    different (often lower, sometimes flat) schedule -- check
    https://kalshi.com/docs/kalshi-fee-schedule before trusting this for
    real sizing, and adjust FEE_RATE / this function accordingly."""
    FEE_RATE = 0.07
    raw = FEE_RATE * contracts * price * (1 - price)
    return math.ceil(raw * 100) / 100.0


def simulate(candles_df, meta_df, dist_threshold, time_threshold_s, contracts=1,
             fee_fn=kalshi_fee, min_seconds_left=0):
    """
    candles_df: one row per (ticker, minute) with columns
        ticker, end_period_ts, price_close (yes mid, 0-1), yes_bid_close,
        yes_ask_close, floor_strike, result
    meta_df: one row per ticker with close_time (unix ts), result ('yes'/'no')

    Returns a DataFrame of executed trades with per-trade P&L.
    """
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

        g = g.sort_values("end_period_ts")
        entered = False
        for _, row in g.iterrows():
            seconds_left = close_ts - row["end_period_ts"]
            if seconds_left < min_seconds_left:
                continue
            yes_price = row.get("price_close")
            if yes_price is None or pd.isna(yes_price):
                continue
            yes_price = float(yes_price)
            dist = abs(yes_price - 0.5)

            if dist >= dist_threshold and seconds_left <= time_threshold_s:
                side = "yes" if yes_price > 0.5 else "no"
                if side == "yes":
                    ask = row.get("yes_ask_close")
                    entry_price = float(ask) if ask is not None and not pd.isna(ask) else yes_price
                else:
                    yes_bid = row.get("yes_bid_close")
                    # NO ask ~= 1 - YES bid
                    entry_price = 1 - float(yes_bid) if yes_bid is not None and not pd.isna(yes_bid) else (1 - yes_price)

                entry_price = min(max(entry_price, 0.01), 0.99)
                cost = entry_price * contracts
                fee = fee_fn(entry_price, contracts)
                won = (side == result)
                payout = contracts * 1.0 if won else 0.0
                pnl = payout - cost - fee

                trades.append({
                    "ticker": ticker,
                    "entry_ts": row["end_period_ts"],
                    "seconds_left": seconds_left,
                    "side": side,
                    "entry_price": entry_price,
                    "contracts": contracts,
                    "cost": cost,
                    "fee": fee,
                    "won": won,
                    "pnl": pnl,
                })
                entered = True
                break  # one trade per market
        # if never entered, no trade for this market -- that's fine

    return pd.DataFrame(trades)


def summarize(trades_df):
    if trades_df.empty:
        return {"n_trades": 0}
    n = len(trades_df)
    wins = trades_df["won"].sum()
    total_pnl = trades_df["pnl"].sum()
    total_cost = trades_df["cost"].sum()
    total_fees = trades_df["fee"].sum()
    equity = trades_df["pnl"].cumsum()
    running_max = equity.cummax()
    drawdown = (equity - running_max)
    return {
        "n_trades": n,
        "win_rate": wins / n,
        "avg_entry_price": trades_df["entry_price"].mean(),
        "total_pnl": total_pnl,
        "total_staked": total_cost,
        "roi_on_staked": total_pnl / total_cost if total_cost else float("nan"),
        "avg_pnl_per_trade": total_pnl / n,
        "total_fees": total_fees,
        "max_drawdown": drawdown.min(),
        "pnl_std": trades_df["pnl"].std(),
        "sharpe_per_trade": (trades_df["pnl"].mean() / trades_df["pnl"].std())
                              if trades_df["pnl"].std() else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candles", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dist-threshold", type=float, default=0.35,
                     help="min |yes_price - 0.5|, e.g. 0.35 means yes_price >= 0.85 or <= 0.15")
    ap.add_argument("--time-threshold", type=int, default=120,
                     help="seconds left <= this to trigger entry")
    ap.add_argument("--contracts", type=int, default=1)
    ap.add_argument("--grid", action="store_true",
                     help="grid-search dist/time thresholds instead of a single run")
    args = ap.parse_args()

    candles_df = pd.read_csv(args.candles)
    meta_df = pd.read_csv(args.meta)

    if not args.grid:
        trades = simulate(candles_df, meta_df, args.dist_threshold, args.time_threshold,
                           contracts=args.contracts)
        stats = summarize(trades)
        print(f"\n=== dist>={args.dist_threshold}, seconds_left<={args.time_threshold} ===")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        trades.to_csv("trades.csv", index=False)
        print("\nWrote trades.csv")
        return

    # --- grid search (IN-SAMPLE -- see warning printed at the end) ---
    dist_grid = [0.10, 0.20, 0.30, 0.40, 0.45, 0.48]
    time_grid = [30, 60, 120, 180, 300]
    results = []
    for d in dist_grid:
        for t in time_grid:
            trades = simulate(candles_df, meta_df, d, t, contracts=args.contracts)
            stats = summarize(trades)
            stats.update({"dist_threshold": d, "time_threshold": t})
            results.append(stats)

    res_df = pd.DataFrame(results).sort_values("roi_on_staked", ascending=False)
    pd.set_option("display.width", 160)
    print(res_df.to_string(index=False))
    res_df.to_csv("grid_search_results.csv", index=False)
    print(
        "\nWrote grid_search_results.csv\n"
        "WARNING: this grid was optimized IN-SAMPLE on the same data you're "
        "reading it from. Split your history into train/test (or walk-forward) "
        "windows before trusting any single (dist, time) combo -- see README."
    )


if __name__ == "__main__":
    main()