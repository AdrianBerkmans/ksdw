"""
For a given "seconds left" cutoff, look at EVERY market's contract price at
that moment (not just ones above some threshold), bucket by price level
(50-55c, 55-60c, ... 95-100c), and report the REALIZED win rate in each
bucket vs. what the price implied.

This is the calibration check: if Kalshi's pricing is efficient, a market
priced at 90c should resolve favorably ~90% of the time, an 80c market
~80% of the time, etc. Buckets where realized win rate is meaningfully
above the price band are where a "buy the favorite" edge would actually
live -- buckets where it's below are where this strategy loses money.

Usage:
    python calibration_scan.py --candles kalshi_btc15m.csv --meta kalshi_btc15m_meta.csv \
                                --time-threshold 120
"""

import argparse
import pandas as pd


def to_unix_ts(series):
    numeric = pd.to_numeric(series, errors="coerce")
    iso = pd.to_datetime(series, errors="coerce", utc=True)
    iso_as_unix = iso.astype("int64") // 10**9
    return numeric.fillna(iso_as_unix)


def collect_snapshots(candles_df, meta_df, time_threshold_s):
    """For every market, find the contract price at (or just after crossing)
    the time_threshold_s-remaining mark, and whether the favored side won."""
    meta_df = meta_df.copy()
    meta_df["close_time"] = to_unix_ts(meta_df["close_time"])
    meta = meta_df.set_index("ticker")

    rows = []
    for ticker, g in candles_df.groupby("ticker"):
        if ticker not in meta.index:
            continue
        close_ts = meta.loc[ticker, "close_time"]
        result = meta.loc[ticker, "result"]
        if pd.isna(close_ts) or result not in ("yes", "no"):
            continue

        g = g.assign(seconds_left=close_ts - g["end_period_ts"]).sort_values("end_period_ts")
        candidates = g[g["seconds_left"] <= time_threshold_s]
        if candidates.empty:
            continue
        row = candidates.iloc[0]

        yes_price = row.get("price_close")
        if yes_price is None or pd.isna(yes_price):
            continue
        yes_price = float(yes_price)

        # favored side and the price implied for THAT side (not always yes_price)
        if yes_price >= 0.5:
            side = "yes"
            side_price = yes_price
        else:
            side = "no"
            side_price = 1 - yes_price

        won = (side == result)
        rows.append({
            "ticker": ticker,
            "side": side,
            "side_price": side_price,  # always >= 0.5, the implied win probability
            "won": won,
        })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candles", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--time-threshold", type=int, default=120,
                     help="seconds left at which to snapshot every market's price")
    ap.add_argument("--bucket-width", type=float, default=0.05,
                     help="bucket width in price terms, e.g. 0.05 = 5c buckets")
    args = ap.parse_args()

    candles_df = pd.read_csv(args.candles)
    meta_df = pd.read_csv(args.meta)

    snaps = collect_snapshots(candles_df, meta_df, args.time_threshold)
    if snaps.empty:
        print("No markets had data at that time-left cutoff.")
        return

    # bucket into bins from 0.50 up to 1.00
    import numpy as np
    bins = np.arange(0.50, 1.0 + args.bucket_width, args.bucket_width)
    snaps["bucket"] = pd.cut(snaps["side_price"], bins=bins, include_lowest=True)

    report = snaps.groupby("bucket", observed=True).agg(
        n_trades=("won", "count"),
        win_rate=("won", "mean"),
        avg_implied_price=("side_price", "mean"),
    ).reset_index()
    report["edge"] = report["win_rate"] - report["avg_implied_price"]
    report["breakeven_at_implied"] = report["avg_implied_price"]

    pd.set_option("display.width", 140)
    print(f"\nSnapshot taken at {args.time_threshold}s left, {len(snaps)} total markets with data.\n")
    print(report.to_string(index=False))
    print(
        "\n'edge' = realized win rate minus the average implied price in that bucket.\n"
        "Positive edge = that odds range has historically outperformed what the market\n"
        "priced in (i.e. where this kind of strategy would have made money).\n"
        "Negative edge = that range has historically underperformed (money-losing).\n"
        "Buckets with a small n_trades are NOT reliable -- treat anything under ~30\n"
        "trades as noise, not signal."
    )

    snaps.to_csv("calibration_snapshots.csv", index=False)
    report.to_csv("calibration_report.csv", index=False)
    print("\nWrote calibration_snapshots.csv and calibration_report.csv")


if __name__ == "__main__":
    main()