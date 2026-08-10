"""
Same entry signal as simple_95_3min.py (price >= threshold at N minutes left),
but with a compounding stake instead of a flat $10/$100 bet:

  - Start with base_stake (e.g. $100).
  - On a WIN: roll the whole thing forward -- next bet = current_stake + profit
    from this trade. So winning streaks grow your bet size.
  - On a LOSS: you lose the full stake (since these are bought contracts,
    max loss = amount staked), and the NEXT bet resets back down to
    base_stake, not to zero and not to some shrunken amount.

This must be run sequentially in time order (unlike the flat-stake version),
since each bet size depends on the last trade's outcome.

Usage:
    python compounding_strategy.py --candles kalshi_btc15m.csv --meta kalshi_btc15m_meta.csv \
                                    --price-threshold 0.95 --time-threshold 120 --base-stake 100
"""

import argparse
import pandas as pd


def to_unix_ts(series):
    numeric = pd.to_numeric(series, errors="coerce")
    iso = pd.to_datetime(series, errors="coerce", utc=True)
    iso_as_unix = iso.astype("int64") // 10**9
    return numeric.fillna(iso_as_unix)


def find_entry(g, close_ts, price_threshold, time_threshold_s):
    """Return the first qualifying candle for this market, or None."""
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
    return {"entry_ts": row["end_period_ts"], "seconds_left": row["seconds_left"],
            "side": side, "entry_price": entry_price}


def run_compounding(candles_df, meta_df, price_threshold, time_threshold_s, base_stake=100.0,
                     reinvest_fraction=1.0, max_stake=None):
    meta_df = meta_df.copy()
    meta_df["close_time"] = to_unix_ts(meta_df["close_time"])
    meta = meta_df.set_index("ticker")

    # gather every qualifying signal first, then sort chronologically
    signals = []
    for ticker, g in candles_df.groupby("ticker"):
        if ticker not in meta.index:
            continue
        close_ts = meta.loc[ticker, "close_time"]
        result = meta.loc[ticker, "result"]
        if pd.isna(close_ts) or result not in ("yes", "no"):
            continue
        entry = find_entry(g.sort_values("end_period_ts"), close_ts, price_threshold, time_threshold_s)
        if entry is None:
            continue
        entry["ticker"] = ticker
        entry["result"] = result
        signals.append(entry)

    signals.sort(key=lambda s: s["entry_ts"])

    current_stake = base_stake
    banked = 0.0
    rows = []
    for s in signals:
        entry_price = s["entry_price"]
        contracts = int(current_stake // entry_price)
        if contracts < 1:
            continue
        cost = contracts * entry_price
        won = (s["side"] == s["result"])
        payout = contracts * 1.0 if won else 0.0
        pnl = payout - cost

        stake_before = current_stake
        if won:
            reinvested = pnl * reinvest_fraction
            banked += pnl * (1 - reinvest_fraction)
            current_stake = current_stake + reinvested
            if max_stake is not None and current_stake > max_stake:
                # cap it -- bank whatever would have pushed us over the ceiling
                # instead of compounding into a fantasy position size
                banked += current_stake - max_stake
                current_stake = max_stake
        else:
            current_stake = base_stake  # reset to base after a loss

        rows.append({
            "ticker": s["ticker"],
            "entry_ts": s["entry_ts"],
            "side": s["side"],
            "entry_price": entry_price,
            "stake_before": stake_before,
            "contracts": contracts,
            "cost": cost,
            "won": won,
            "pnl": pnl,
            "stake_after": current_stake,
            "banked_total": banked,
        })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candles", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--price-threshold", type=float, default=0.95)
    ap.add_argument("--time-threshold", type=int, default=120)
    ap.add_argument("--base-stake", type=float, default=100.0)
    ap.add_argument("--reinvest-fraction", type=float, default=1.0,
                     help="fraction of each win's profit rolled into next bet; "
                          "1.0 = full parlay (original behavior), 0.5 = bank half, "
                          "0.0 = always bet base_stake flat")
    ap.add_argument("--max-stake", type=float, default=None,
                     help="realistic ceiling on stake size (e.g. what the market "
                          "could actually absorb, or what you're willing to risk). "
                          "Profit above this gets banked instead of compounded. "
                          "Strongly recommended -- without it, compounding a real "
                          "edge over thousands of trades produces fantasy numbers.")
    args = ap.parse_args()

    candles_df = pd.read_csv(args.candles)
    meta_df = pd.read_csv(args.meta)

    trades = run_compounding(candles_df, meta_df, args.price_threshold,
                              args.time_threshold, args.base_stake, args.reinvest_fraction,
                              args.max_stake)

    if trades.empty:
        print("No trades matched.")
        return

    n = len(trades)
    wins = trades["won"].sum()
    losses = n - wins
    final_stake = trades.iloc[-1]["stake_after"]
    final_banked = trades.iloc[-1]["banked_total"]
    peak_stake = trades["stake_after"].max()
    total_staked = trades["cost"].sum()
    total_pnl = trades["pnl"].sum()

    # worst single give-back: the largest stake_before on any losing trade,
    # i.e. the most a single loss ever took back
    losing_rows = trades[~trades["won"]]
    worst_giveback = losing_rows["stake_before"].max() if not losing_rows.empty else 0.0

    # find longest win streak (since one loss wipes the compounding back to base)
    longest_streak = cur_streak = 0
    for w in trades["won"]:
        if w:
            cur_streak += 1
            longest_streak = max(longest_streak, cur_streak)
        else:
            cur_streak = 0

    print(f"\nQualifying trades: {n}  (wins: {wins}, losses: {losses}, win rate {wins/n:.1%})")
    print(f"Base stake: ${args.base_stake:.2f}  |  reinvest fraction: {args.reinvest_fraction}")
    print(f"Longest win streak: {longest_streak}")
    print(f"Peak stake reached mid-streak: ${peak_stake:,.2f}")
    print(f"Worst single give-back (biggest stake lost in one trade): ${worst_giveback:,.2f}")
    print(f"Stake after final trade: ${final_stake:,.2f}")
    print(f"Banked (never-reinvested) profit: ${final_banked:,.2f}")
    print(f"Total wealth (stake + banked) vs base_stake: "
          f"${(final_stake + final_banked) - args.base_stake:,.2f}")
    print(
        "\nNote: 'total P&L summed individually' and 'net change in stake' will "
        "usually differ once compounding kicks in -- the stake number is what "
        "actually happened to your bankroll walking through the trades in order; "
        "summed per-trade P&L is not meaningful here since bet sizes changed "
        "trade to trade."
    )

    trades.to_csv("compounding_trades.csv", index=False)
    print("\nWrote compounding_trades.csv (see stake_before/stake_after columns "
          "to trace the bankroll trade by trade)")


if __name__ == "__main__":
    main()
