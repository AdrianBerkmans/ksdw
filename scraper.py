"""
Kalshi BTC 15-min market scraper.

Pulls every settled market in the KXBTC15M series (the "Crypto > BTC 15 min"
up/down markets), plus 1-minute candlesticks for each one, and writes it all
to a CSV for backtesting.

Run this LOCALLY (not in a sandboxed environment) since it needs to reach
Kalshi's API over the internet.

    pip install requests pandas tqdm

    python scraper.py --out kalshi_btc15m.csv

Notes on the API (as of mid-2026, verify against https://docs.kalshi.com if
anything here 404s -- Kalshi renames/relocates its API host periodically;
this script tries several known candidate hosts automatically and uses
whichever one responds -- pass --base-url to force a specific one):

- Candidate base URLs tried in order: api.elections.kalshi.com,
  trading-api.kalshi.com, api.kalshi.com (all at /trade-api/v2).
- Read-only market/candlestick endpoints are public, no API key required.
- Series ticker for the 15-min BTC up/down market: KXBTC15M
- GET /series/{series_ticker}/markets  -> paginated list of markets (live tier)
- GET /historical/cutoff               -> timestamp boundary between live/historical tiers
- GET /historical/markets/{ticker}/candlesticks   -> for markets that settled
      before the cutoff
- GET /series/{series_ticker}/markets/{ticker}/candlesticks -> for markets
      still in the live tier
- period_interval=1 gives 1-minute candles (finest available); each 15-min
  market only has ~15-20 of these so this is cheap per-market.
"""

import argparse
import time
import sys
from datetime import datetime, timezone

import requests
import pandas as pd
from tqdm import tqdm

DEFAULT_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
CANDIDATE_BASE_URLS = [
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://trading-api.kalshi.com/trade-api/v2",
    "https://api.kalshi.com/trade-api/v2",
]
SERIES_TICKER = "KXBTC15M"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "btc15m-scraper/1.0"})


def find_working_base_url(candidates=CANDIDATE_BASE_URLS, timeout=8):
    """Kalshi has renamed/relocated its API host more than once. Try each
    known candidate against a cheap public endpoint and use the first one
    that actually responds, instead of assuming one hardcoded host."""
    for base in candidates:
        try:
            r = SESSION.get(f"{base}/exchange/status", timeout=timeout)
            if r.status_code < 500:
                print(f"  using base URL: {base}")
                return base
        except requests.exceptions.RequestException as e:
            print(f"  {base} -> unreachable ({e.__class__.__name__})")
            continue
    raise RuntimeError(
        "None of the known Kalshi API hosts responded. Your internet "
        "connection may be down, or Kalshi has moved the host again -- "
        "check https://docs.kalshi.com/getting_started/api_quick_start "
        "for the current base URL and pass it via --base-url."
    )


def _get(base_url, path, params=None, max_retries=6):
    url = f"{base_url}{path}"
    backoff = 1.0
    for attempt in range(max_retries):
        r = SESSION.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
            continue
        # Anything else (404, 400, 401) — surface it, don't loop forever
        raise RuntimeError(f"GET {url} failed [{r.status_code}]: {r.text[:300]}")
    raise RuntimeError(f"GET {url} failed after {max_retries} retries")


def get_historical_cutoff(base_url):
    try:
        data = _get(base_url, "/historical/cutoff")
        # response shape may vary; try common keys
        return data.get("markets_cutoff_ts") or data.get("cutoff_ts") or data
    except RuntimeError:
        return None


def list_all_markets(base_url, series_ticker, status=None, min_close_ts=None, max_close_ts=None):
    """Paginate through GET /series/{ticker}/markets, or GET /markets filtered
    by series_ticker if the series-scoped route isn't available."""
    markets = []
    cursor = None
    while True:
        params = {"limit": 1000}
        if cursor:
            params["cursor"] = cursor
        if status:
            params["status"] = status
        if min_close_ts:
            params["min_close_ts"] = min_close_ts
        if max_close_ts:
            params["max_close_ts"] = max_close_ts

        try:
            data = _get(base_url, f"/series/{series_ticker}/markets", params=params)
        except RuntimeError:
            # fallback: generic /markets endpoint with series_ticker filter
            params["series_ticker"] = series_ticker
            data = _get(base_url, "/markets", params=params)

        page = data.get("markets", [])
        markets.extend(page)
        cursor = data.get("cursor")
        if not cursor or not page:
            break
    return markets


def get_candlesticks(base_url, series_ticker, ticker, start_ts, end_ts, historical=False, period_interval=1):
    params = {
        "start_ts": start_ts,
        "end_ts": end_ts,
        "period_interval": period_interval,
    }
    if historical:
        path = f"/historical/markets/{ticker}/candlesticks"
    else:
        path = f"/series/{series_ticker}/markets/{ticker}/candlesticks"
    data = _get(base_url, path, params=params)
    return data.get("candlesticks", [])


def flatten_candles(ticker, floor_strike, result, candles):
    rows = []
    for c in candles:
        price = c.get("price", {})
        yes_bid = c.get("yes_bid", {})
        yes_ask = c.get("yes_ask", {})
        rows.append({
            "ticker": ticker,
            "end_period_ts": c["end_period_ts"],
            "floor_strike": floor_strike,
            "result": result,
            "price_open": price.get("open_dollars") or price.get("open"),
            "price_close": price.get("close_dollars") or price.get("close"),
            "price_high": price.get("high_dollars") or price.get("high"),
            "price_low": price.get("low_dollars") or price.get("low"),
            "price_mean": price.get("mean_dollars") or price.get("mean"),
            "yes_bid_close": yes_bid.get("close_dollars") or yes_bid.get("close"),
            "yes_ask_close": yes_ask.get("close_dollars") or yes_ask.get("close"),
            "volume": c.get("volume_fp") or c.get("volume"),
            "open_interest": c.get("open_interest_fp") or c.get("open_interest"),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kalshi_btc15m.csv")
    ap.add_argument("--base-url", default=None,
                     help="Override the auto-detected Kalshi API host")
    ap.add_argument("--series", default=SERIES_TICKER)
    ap.add_argument("--min-close-ts", type=int, default=None,
                     help="Unix ts; only pull markets closing after this")
    ap.add_argument("--max-close-ts", type=int, default=None,
                     help="Unix ts; only pull markets closing before this")
    ap.add_argument("--limit-markets", type=int, default=None,
                     help="Cap number of markets pulled (for testing)")
    args = ap.parse_args()

    if args.base_url is None:
        print("Auto-detecting a working Kalshi API host...")
        args.base_url = find_working_base_url()

    print(f"Fetching historical cutoff from {args.base_url} ...")
    cutoff = get_historical_cutoff(args.base_url)
    print(f"  cutoff = {cutoff}")

    print(f"Listing all '{args.series}' markets (this paginates, may take a bit)...")
    markets = list_all_markets(
        args.base_url, args.series, status="settled",
        min_close_ts=args.min_close_ts, max_close_ts=args.max_close_ts,
    )
    print(f"  found {len(markets)} settled markets")

    if args.limit_markets:
        markets = markets[: args.limit_markets]

    all_rows = []
    market_meta_rows = []
    failures = []

    for m in tqdm(markets, desc="candlesticks"):
        ticker = m["ticker"]
        floor_strike = m.get("floor_strike")
        # result: kalshi uses "yes"/"no" on settled markets, sometimes "result"
        result = m.get("result") or m.get("settlement_result")
        open_ts = m.get("open_time")
        close_ts = m.get("close_time")

        # Convert ISO strings to unix ts if needed
        def to_ts(v):
            if v is None:
                return None
            if isinstance(v, (int, float)):
                return int(v)
            try:
                return int(datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp())
            except Exception:
                return None

        start_ts = to_ts(open_ts)
        end_ts = to_ts(close_ts)
        if start_ts is None or end_ts is None:
            failures.append((ticker, "missing open/close ts"))
            continue

        is_historical = cutoff is not None and isinstance(cutoff, (int, float)) and end_ts < cutoff

        try:
            candles = get_candlesticks(
                args.base_url, args.series, ticker, start_ts, end_ts,
                historical=is_historical, period_interval=1,
            )
        except RuntimeError as e:
            # try the other tier as a fallback (cutoff boundary is fuzzy)
            try:
                candles = get_candlesticks(
                    args.base_url, args.series, ticker, start_ts, end_ts,
                    historical=not is_historical, period_interval=1,
                )
            except RuntimeError as e2:
                failures.append((ticker, str(e2)))
                continue

        all_rows.extend(flatten_candles(ticker, floor_strike, result, candles))
        market_meta_rows.append({
            "ticker": ticker,
            "floor_strike": floor_strike,
            "expiration_value": m.get("expiration_value"),
            "result": result,
            "open_time": open_ts,
            "close_time": close_ts,
        })

        time.sleep(0.05)  # be polite to the free tier rate limit

    candles_df = pd.DataFrame(all_rows)
    meta_df = pd.DataFrame(market_meta_rows)

    print(f"\nScraped {len(meta_df)} markets, {len(candles_df)} candle-rows, "
          f"{len(failures)} failures.")
    if failures:
        print("First few failures:", failures[:5])

    out_candles = args.out
    stem = args.out.rsplit(".", 1)[0]
    out_meta = f"{stem}_meta.csv"
    candles_df.to_csv(out_candles, index=False)
    meta_df.to_csv(out_meta, index=False)
    print(f"Wrote {out_candles} and {out_meta}")


if __name__ == "__main__":
    sys.exit(main())