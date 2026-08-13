"""
Tick-level backtest of "buy the favorite late" on Kalshi 15-min crypto markets,
with an explicit FILL MODEL instead of the usual assume-you-always-get-filled.

The premise this is built to test: on deep markets (BTC/ETH 15m) resting size
dries up roughly 30s before close, so a backtest that fills at the last candle
price is fantasy. On thinner/hotter markets (ZEC 15m) executions keep printing
inside the final 20s, so a late entry may actually be reachable. That is an
empirical question about liquidity, so this backtest answers it from executions
rather than from candle closes.

How a trade is simulated, per market:
  1. At `--entry-seconds` before close, read the market's price from the most
     recent execution at or before that instant (must be within
     `--stale-after` seconds, else the market is treated as untradeable).
  2. If the favored side's implied probability >= `--price-threshold`, we want
     to buy that side, up to `--max-price` (you never pay more than this).
  3. FILL: we only fill against executions that actually happened AFTER our
     entry instant and before close, on our side, at a price <= our limit.
     Each such print contributes `--participation` of its size (you would have
     been competing with the taker who actually got it, not replacing them).
     No qualifying print => NO FILL => no trade. This is the whole point.
  4. Hold to settlement. P&L = payout - cost - fee (Kalshi quadratic fee).

Usage:
    python zec_backtest.py --trades kalshi_zec15m_trades.csv --meta kalshi_zec15m_meta.csv
    python zec_backtest.py --trades ... --meta ... --entry-seconds 20 --price-threshold 0.95
    python zec_backtest.py --trades ... --meta ... --fill-report
    python zec_backtest.py --trades ... --meta ... --sweep
"""

import argparse
import math

import pandas as pd

FEE_RATE = 0.07


def kalshi_fee(price, contracts):
    """Kalshi quadratic fee: ceil(0.07 * C * P * (1-P) * 100)/100. The 15-min
    crypto series carry fee_type=quadratic, fee_multiplier=1 as of 2026-08."""
    return math.ceil(FEE_RATE * contracts * price * (1 - price) * 100) / 100.0


def load(trades_path, meta_path):
    trades = pd.read_csv(trades_path)
    meta = pd.read_csv(meta_path)
    meta = meta.drop_duplicates(subset="ticker")
    meta = meta[meta["result"].isin(["yes", "no"])]
    trades = trades[trades["ticker"].isin(set(meta["ticker"]))]
    # a block trade is privately negotiated size, not liquidity you could have
    # taken off the public book -- exclude it from fill evidence
    if "is_block" in trades.columns:
        trades = trades[~trades["is_block"].astype(bool)]
    return trades.sort_values(["ticker", "seconds_left"], ascending=[True, False]), meta


def simulate(trades, meta, entry_seconds, price_threshold, max_price,
             participation, stale_after, target_contracts, min_fill,
             fill_window=10.0):
    """One trade attempt per market. Returns (trades_df, skip_reason_counts)."""
    results = []
    skips = {"no_price_at_entry": 0, "stale_price": 0, "not_extreme": 0,
             "too_expensive": 0, "no_fill": 0, "fill_too_small": 0}

    meta_idx = meta.set_index("ticker")

    for ticker, g in trades.groupby("ticker", sort=False):
        result = meta_idx.loc[ticker, "result"]

        before = g[g["seconds_left"] >= entry_seconds]
        if before.empty:
            skips["no_price_at_entry"] += 1
            continue
        # most recent print at or before the entry instant
        ref = before.iloc[-1]
        staleness = ref["seconds_left"] - entry_seconds
        if staleness > stale_after:
            skips["stale_price"] += 1
            continue

        yes_price = float(ref["yes_price"])
        if yes_price >= price_threshold:
            side, side_price = "yes", yes_price
        elif yes_price <= 1 - price_threshold:
            side, side_price = "no", 1 - yes_price
        else:
            skips["not_extreme"] += 1
            continue

        limit = max_price
        if side_price > limit:
            # favorite already trades above what we are willing to pay
            skips["too_expensive"] += 1
            continue

        # --- fill model: only real prints on our side, after entry, at/below limit.
        # Bounded by fill_window: a marketable order takes what is on the book
        # now, it does not sit around collecting fills after the price has moved.
        # Without this bound the model "fills" you cheaply on markets that
        # collapsed after entry, which flatters losing trades.
        lo = max(0.0, entry_seconds - fill_window)
        after = g[(g["seconds_left"] < entry_seconds) & (g["seconds_left"] >= lo)]
        price_col = "yes_price" if side == "yes" else "no_price"
        fillable = after[(after["taker_side"] == side) & (after[price_col] <= limit)]

        if fillable.empty:
            skips["no_fill"] += 1
            continue

        filled, cost, remaining = 0.0, 0.0, target_contracts
        last_fill_sec = None
        for _, p in fillable.iterrows():
            avail = float(p["count"]) * participation
            take = min(avail, remaining)
            if take <= 0:
                continue
            px = float(p[price_col])
            filled += take
            cost += take * px
            remaining -= take
            last_fill_sec = float(p["seconds_left"])
            if remaining <= 1e-9:
                break

        if filled < min_fill:
            skips["fill_too_small"] += 1
            continue

        avg_price = cost / filled
        fee = kalshi_fee(avg_price, filled)
        won = (side == result)
        payout = filled if won else 0.0
        pnl = payout - cost - fee

        results.append({
            "ticker": ticker,
            "side": side,
            "ref_price": side_price,
            "avg_fill_price": avg_price,
            "contracts_filled": filled,
            "fill_ratio": filled / target_contracts,
            "last_fill_seconds_left": last_fill_sec,
            "cost": cost,
            "fee": fee,
            "won": won,
            "pnl": pnl,
            "result": result,
        })

    return pd.DataFrame(results), skips


def clopper_pearson(k, n, alpha=0.05):
    """Exact binomial CI. Needed because the loss counts here are tiny (often
    0-5 events), where normal approximations are meaningless."""
    from scipy import stats
    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def breakeven_loss_rate_report(df):
    """The decisive statistic for this payoff shape.

    Per contract: you pay P plus fee f, and receive 1 if you win, 0 if you lose.
    EV = (1 - q) - P - f, so the strategy breaks even at a loss rate of
    q* = 1 - P - f. Because a loss costs ~200x what a win pays, the entire
    question is whether the TRUE q sits below q* -- and a handful of observed
    losses cannot establish that.

    A t-stat on mean P&L is NOT trustworthy here: the P&L distribution is
    extremely skewed (many +$0.30s, rare -$99s), which violates the normality
    the t-test leans on and makes the edge look far more certain than it is.
    """
    n = len(df)
    losses = int((~df["won"]).sum())
    avg_p = (df["cost"].sum()) / df["contracts_filled"].sum()
    avg_fee = df["fee"].sum() / df["contracts_filled"].sum()
    q_star = 1 - avg_p - avg_fee
    q_hat = losses / n
    lo, hi = clopper_pearson(losses, n)

    print(f"  --- loss-rate test (the one that matters) ---")
    print(f"  break-even loss rate:    {q_star:.3%}   (q* = 1 - price - fee)")
    print(f"  observed loss rate:      {q_hat:.3%}   ({losses}/{n})")
    print(f"  95% CI on loss rate:     [{lo:.3%}, {hi:.3%}]")
    print(f"  wins needed to repay one loss: {int(round(avg_p / max(1 - avg_p - avg_fee, 1e-9)))}")
    if hi < q_star:
        print("  VERDICT: loss rate is provably below break-even on this sample.")
    elif lo > q_star:
        print("  VERDICT: loss rate is provably ABOVE break-even -- this loses money.")
    else:
        print("  VERDICT: INCONCLUSIVE. The CI straddles break-even, so this sample\n"
              "           cannot distinguish a real edge from a slow bleed. You need\n"
              f"           roughly {int(3 / max(q_star, 1e-9)):,}+ filled trades to resolve it.")


def summarize(df, skips, label, n_markets):
    print(f"\n=== {label} ===")
    if df.empty:
        print("  no trades filled")
        print(f"  skip reasons: {skips}")
        return
    n = len(df)
    wins = int(df["won"].sum())
    staked = df["cost"].sum()
    pnl = df["pnl"].sum()
    fees = df["fee"].sum()
    equity = df["pnl"].cumsum()
    dd = (equity - equity.cummax()).min()

    print(f"  markets considered:      {n_markets}")
    print(f"  trades actually filled:  {n}  ({n / n_markets:.1%} of markets)")
    print(f"  skipped: {skips}")
    print(f"  win rate:                {wins}/{n} = {wins / n:.2%}")
    print(f"  avg ref price:           {df['ref_price'].mean():.4f}")
    print(f"  avg fill price:          {df['avg_fill_price'].mean():.4f}")
    print(f"  avg slippage vs ref:     {(df['avg_fill_price'] - df['ref_price']).mean():+.4f}")
    print(f"  avg fill ratio:          {df['fill_ratio'].mean():.1%} of target size")
    print(f"  median last fill at:     {df['last_fill_seconds_left'].median():.1f}s left")
    print(f"  total staked:            ${staked:,.2f}")
    print(f"  total fees:              ${fees:,.2f}")
    print(f"  total P&L:               ${pnl:,.2f}")
    print(f"  ROI on staked:           {pnl / staked:.3%}")
    print(f"  avg P&L per trade:       ${pnl / n:.4f}")
    print(f"  max drawdown:            ${dd:,.2f}")
    if df["pnl"].std():
        print(f"  sharpe per trade:        {df['pnl'].mean() / df['pnl'].std():.4f}")

    breakeven_loss_rate_report(df)


def fill_report(trades, meta, buckets):
    """How reachable is a late entry at all? For each seconds-left bucket,
    what share of markets printed ANY execution, and how much size."""
    n_markets = meta["ticker"].nunique()
    print(f"\n=== FILL AVAILABILITY ({n_markets} markets) ===")
    print(f"{'window':>16} {'mkts w/ any print':>18} {'share':>8} "
          f"{'median size':>12} {'median prints':>14}")
    for lo, hi in buckets:
        sub = trades[(trades["seconds_left"] >= lo) & (trades["seconds_left"] < hi)]
        per_mkt = sub.groupby("ticker").agg(vol=("count", "sum"), prints=("count", "size"))
        share = len(per_mkt) / n_markets if n_markets else 0
        med_vol = per_mkt["vol"].median() if len(per_mkt) else 0
        med_prints = per_mkt["prints"].median() if len(per_mkt) else 0
        print(f"{lo:>6}-{hi:<4}s left {len(per_mkt):>17} {share:>7.1%} "
              f"{med_vol:>12.1f} {med_prints:>14.0f}")
    print("\n'share' is the fraction of markets with at least one execution in that\n"
          "window -- an upper bound on how often a taker order placed there could\n"
          "have found a counterparty at all.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--entry-seconds", type=int, default=20,
                    help="seconds before close at which the order is placed")
    ap.add_argument("--price-threshold", type=float, default=0.95,
                    help="only trade when the favorite's implied prob is >= this")
    ap.add_argument("--max-price", type=float, default=0.999,
                    help="never pay more than this per contract. NOTE the 15-min "
                         "crypto books quote in tenths of a cent up to 0.999, so a "
                         "0.99 cap here silently rejects nearly every late entry")
    ap.add_argument("--participation", type=float, default=0.5,
                    help="fraction of each observed print you could have taken")
    ap.add_argument("--stale-after", type=int, default=120,
                    help="if the last print before entry is older than this, skip")
    ap.add_argument("--fill-window", type=float, default=10.0,
                    help="seconds after entry during which your order can fill; "
                         "models an order that takes current liquidity rather than "
                         "resting until close")
    ap.add_argument("--contracts", type=float, default=100.0,
                    help="target position size in contracts")
    ap.add_argument("--min-fill", type=float, default=1.0,
                    help="minimum contracts filled for the trade to count")
    ap.add_argument("--fill-report", action="store_true",
                    help="report liquidity by seconds-to-close instead of backtesting")
    ap.add_argument("--sweep", action="store_true",
                    help="sweep entry-seconds to show how the edge decays into close")
    ap.add_argument("--out", default="zec_trades.csv")
    args = ap.parse_args()

    trades, meta = load(args.trades, args.meta)
    n_markets = meta["ticker"].nunique()
    print(f"Loaded {len(trades):,} executions across {n_markets:,} settled markets")
    print(f"Fee model: Kalshi quadratic, {FEE_RATE} * C * P * (1-P), rounded up to the cent")

    if args.fill_report:
        fill_report(trades, meta,
                    [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30),
                     (30, 45), (45, 60), (60, 120), (120, 300), (300, 900)])
        return

    if args.sweep:
        rows = []
        for es in [10, 15, 20, 30, 45, 60, 90, 120, 180, 300]:
            df, skips = simulate(trades, meta, es, args.price_threshold, args.max_price,
                                 args.participation, args.stale_after,
                                 args.contracts, args.min_fill, args.fill_window)
            if df.empty:
                rows.append({"entry_seconds": es, "n_filled": 0})
                continue
            losses = int((~df["won"]).sum())
            avg_p = df["cost"].sum() / df["contracts_filled"].sum()
            avg_fee = df["fee"].sum() / df["contracts_filled"].sum()
            q_star = 1 - avg_p - avg_fee
            lo, hi = clopper_pearson(losses, len(df))
            rows.append({
                "entry_seconds": es,
                "n_filled": len(df),
                "fill_rate": len(df) / n_markets,
                "avg_fill_price": df["avg_fill_price"].mean(),
                "avg_fill_ratio": df["fill_ratio"].mean(),
                "avg_pnl_per_trade": df["pnl"].mean(),
                "total_pnl": df["pnl"].sum(),
                # the decisive comparison: is the loss rate below break-even,
                # and is that difference bigger than the sampling error?
                "loss_rate": losses / len(df),
                "breakeven_loss_rate": q_star,
                "loss_rate_ci_hi": hi,
                "verdict": ("EDGE" if hi < q_star else
                            "LOSES" if lo > q_star else "INCONCLUSIVE"),
            })
        res = pd.DataFrame(rows)
        pd.set_option("display.width", 200)
        print("\n=== ENTRY TIME SWEEP ===")
        print(res.to_string(index=False))
        res.to_csv("zec_entry_sweep.csv", index=False)
        print("\nWrote zec_entry_sweep.csv")
        print("\nWARNING: this sweep is fit IN-SAMPLE. Split into train/test windows\n"
              "before trusting any single entry time.")
        return

    df, skips = simulate(trades, meta, args.entry_seconds, args.price_threshold,
                         args.max_price, args.participation, args.stale_after,
                         args.contracts, args.min_fill, args.fill_window)
    summarize(df, skips, f"entry at {args.entry_seconds}s left, "
                         f"price>={args.price_threshold}, participation={args.participation}",
              n_markets)
    if not df.empty:
        df.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
