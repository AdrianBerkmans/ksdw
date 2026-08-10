"""
Dead-simple version of the strategy:

At exactly ~3 minutes (180s) left in a 15-min BTC market, if the contract
price is >= 95c (or <= 5c, meaning the OTHER side is >= 95%), put $10 on
the favored side. Hold to settlement. Report win rate and P&L.

Usage:
    python simple_95_3min.py --candles kalshi_btc15m.csv --meta kalshi_btc15m_meta.csv
"""

import argparse
import pandas as pd


def to_unix_ts(series):
    """meta close_time can come back as a unix int, a unix-looking string,
    or an ISO8601 string depending on what the API returned -- normalize
    all of those to int seconds since epoch."""
    # Try straight numeric first (covers int and numeric-string cases)
    numeric = pd.to_numeric(series, errors="coerce")
    # Fall back to ISO datetime parsing for whatever numeric() couldn't handle
    iso = pd.to_datetime(series, errors="coerce", utc=True)
    iso_as_unix = iso.astype("int64") // 10**9
    return numeric.fillna(iso_as_unix)


def run(candles_df, meta_df, price_threshold=0.95, time_threshold_s=180, stake_dollars=10.0):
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

        # find the candle closest to (but not after) the 3-minutes-left mark
        g = g.assign(seconds_left=close_ts - g["end_period_ts"])
        candidates = g[g["seconds_left"] <= time_threshold_s]
        if candidates.empty:
            continue
        row = candidates.iloc[0]  # first candle at/after crossing the time threshold

        yes_price = row.get("price_close")
        if yes_price is None or pd.isna(yes_price):
            continue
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
            continue  # not extreme enough, no trade this market

        entry_price = min(max(entry_price, 0.01), 0.99)

        # $10 stake -> whole number of contracts you can actually buy
        contracts = int(stake_dollars // entry_price)
        if contracts < 1:
            continue
        cost = contracts * entry_price
        won = (side == result)
        payout = contracts * 1.0 if won else 0.0
        pnl = payout - cost

        trades.append({
            "ticker": ticker,
            "seconds_left": row["seconds_left"],
            "side": side,
            "entry_price": entry_price,
            "contracts": contracts,
            "cost": cost,
            "won": won,
            "pnl": pnl,
        })

    return pd.DataFrame(trades)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candles", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--price-threshold", type=float, default=0.95)
    ap.add_argument("--time-threshold", type=int, default=180)
    ap.add_argument("--stake", type=float, default=10.0)
    args = ap.parse_args()

    candles_df = pd.read_csv(args.candles)
    meta_df = pd.read_csv(args.meta)

    trades = run(candles_df, meta_df, args.price_threshold, args.time_threshold, args.stake)

    if trades.empty:
        print("No trades matched (either no data, or nothing hit 95c+ at the 3-min mark).")
        return

    n = len(trades)
    wins = trades["won"].sum()
    total_staked = trades["cost"].sum()
    total_pnl = trades["pnl"].sum()

    print(f"\nMarkets that qualified (95c+ favorite, 3 min left): {n}")
    print(f"Win rate: {wins}/{n} = {wins/n:.1%}")
    print(f"Total staked: ${total_staked:,.2f}")
    print(f"Total P&L: ${total_pnl:,.2f}")
    print(f"ROI on staked: {total_pnl/total_staked:.2%}")
    print(f"Avg P&L per $10 bet: ${total_pnl/n:.3f}")

    trades.to_csv("simple_95_3min_trades.csv", index=False)
    print("\nWrote simple_95_3min_trades.csv")


if __name__ == "__main__":
    main()