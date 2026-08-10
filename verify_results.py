"""
Sanity check: recompute win/loss directly from floor_strike vs expiration_value
in the meta file, independent of the 'result' field, and compare. If these
disagree a lot, there's a data/parsing bug somewhere upstream. If they agree,
the 100% win rate is real data, not a bug -- and the explanation is more likely
Kalshi's 99c price ceiling than an actual inefficiency.

Usage:
    python verify_results.py --meta kalshi_btc15m_meta.csv
"""
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    args = ap.parse_args()

    meta = pd.read_csv(args.meta)
    print(f"Total markets in meta: {len(meta)}")
    print(f"Result value counts:\n{meta['result'].value_counts(dropna=False)}\n")

    has_both = meta.dropna(subset=["floor_strike", "expiration_value", "result"])
    print(f"Markets with floor_strike, expiration_value, AND result all present: {len(has_both)}")

    if has_both.empty:
        print("Can't cross-validate -- floor_strike/expiration_value missing from this data.")
        return

    derived_result = (has_both["expiration_value"] > has_both["floor_strike"]).map({True: "yes", False: "no"})
    agree = (derived_result == has_both["result"])

    print(f"Agreement between derived (strike vs expiration) and reported 'result': "
          f"{agree.mean():.2%} ({agree.sum()}/{len(agree)})")

    if agree.mean() < 0.999:
        print("\nDisagreements found -- showing a few:")
        mismatches = has_both[~agree][["ticker", "floor_strike", "expiration_value", "result"]].copy()
        mismatches["derived_result"] = derived_result[~agree]
        print(mismatches.head(20).to_string(index=False))
    else:
        print("\nDerived and reported results agree essentially everywhere -- the "
              "'result' field is trustworthy. The 100% win rate at 99c/30s isn't a "
              "data bug; it's most likely Kalshi's price ceiling (contracts can't "
              "quote above 99c even when the true probability is higher), not a "
              "genuine tradeable inefficiency.")


if __name__ == "__main__":
    main()
