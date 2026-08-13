"""
Kalshi tick-level TRADE scraper for 15-min crypto markets (ZEC by default).

Why this exists instead of reusing scraper.py: scraper.py pulls 1-minute
CANDLES, and the finest candle interval Kalshi offers is 1 minute. That makes
it structurally impossible to answer "could I have gotten filled 20 seconds
before close, and at what price" -- the last candle covers the whole final
minute. The public trades endpoint gives every individual execution with a
sub-second timestamp, price, and size, which is exactly what a 20s-from-close
fill question needs.

    pip install requests pandas tqdm

    python trades_scraper.py --series KXZEC15M --out kalshi_zec15m
    python trades_scraper.py --series KXBTC15M --out kalshi_btc15m_trades   # for comparison

Writes <out>_trades.csv (one row per execution) and <out>_meta.csv (one row
per market). Re-running with --resume skips markets already present, so an
interrupted scrape can be picked back up.

Endpoint notes (verified 2026-08-12):
  - GET /markets?series_ticker=...&status=settled   -> paginated market list
    (the /series/{t}/markets route 404s on this host)
  - GET /markets/trades?ticker=...                  -> paginated executions.
    min_ts/max_ts are NOT honored on this route, so we pull the full history
    per market and filter locally.
"""

import argparse
import datetime as dt
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from tqdm import tqdm

CANDIDATE_BASE_URLS = [
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://trading-api.kalshi.com/trade-api/v2",
    "https://api.kalshi.com/trade-api/v2",
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "kalshi-trades-scraper/1.0"})
_rate_lock = threading.Lock()
_last_call = [0.0]


def parse_ts(s):
    """Kalshi returns RFC3339 with a variable number of fractional-second
    digits; python's fromisoformat only accepts 3 or 6 before 3.11."""
    if s is None:
        return None
    s = s.replace("Z", "")
    if "." in s:
        head, frac = s.split(".", 1)
        s = head + "." + (frac + "000000")[:6]
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)


def to_unix(s):
    d = parse_ts(s)
    return None if d is None else d.timestamp()


def find_working_base_url(timeout=8):
    for base in CANDIDATE_BASE_URLS:
        try:
            r = SESSION.get(f"{base}/exchange/status", timeout=timeout)
            if r.status_code < 500:
                print(f"  using base URL: {base}")
                return base
        except requests.exceptions.RequestException:
            continue
    raise RuntimeError(
        "No known Kalshi API host responded. Check "
        "https://docs.kalshi.com/getting_started/api_quick_start and pass --base-url."
    )


def _get(base_url, path, params=None, max_retries=6, min_interval=0.0):
    url = f"{base_url}{path}"
    backoff = 1.0
    for _ in range(max_retries):
        if min_interval:
            with _rate_lock:
                wait = min_interval - (time.monotonic() - _last_call[0])
                if wait > 0:
                    time.sleep(wait)
                _last_call[0] = time.monotonic()
        try:
            r = SESSION.get(url, params=params, timeout=30)
        except requests.exceptions.RequestException:
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
            continue
        raise RuntimeError(f"GET {url} failed [{r.status_code}]: {r.text[:300]}")
    raise RuntimeError(f"GET {url} failed after {max_retries} retries")


def list_settled_markets(base_url, series_ticker, min_close_ts=None, max_close_ts=None):
    markets, cursor = [], None
    while True:
        params = {"limit": 1000, "status": "settled", "series_ticker": series_ticker}
        if cursor:
            params["cursor"] = cursor
        if min_close_ts:
            params["min_close_ts"] = int(min_close_ts)
        if max_close_ts:
            params["max_close_ts"] = int(max_close_ts)
        data = _get(base_url, "/markets", params=params)
        page = data.get("markets", [])
        markets.extend(page)
        cursor = data.get("cursor")
        if not cursor or not page:
            break
    return markets


def fetch_trades(base_url, ticker, min_interval=0.0, max_pages=50):
    trades, cursor = [], None
    for _ in range(max_pages):
        params = {"ticker": ticker, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        data = _get(base_url, "/markets/trades", params=params, min_interval=min_interval)
        page = data.get("trades", [])
        trades.extend(page)
        cursor = data.get("cursor")
        if not cursor or not page:
            break
    return trades


def flatten(ticker, close_ts, result, floor_strike, trades, max_seconds_left=None):
    rows = []
    for t in trades:
        ts = to_unix(t.get("created_time"))
        if ts is None:
            continue
        seconds_left = close_ts - ts
        if max_seconds_left is not None and seconds_left > max_seconds_left:
            continue
        rows.append({
            "ticker": ticker,
            "trade_ts": ts,
            "seconds_left": seconds_left,
            "yes_price": float(t["yes_price_dollars"]),
            "no_price": float(t["no_price_dollars"]),
            "count": float(t["count_fp"]),
            # which side the aggressor bought -- a taker_side of "yes" means
            # someone lifted the yes offer, i.e. that price was actually
            # available to a buyer of yes at that instant.
            "taker_side": t.get("taker_side") or t.get("taker_outcome_side"),
            "is_block": bool(t.get("is_block_trade")),
            "result": result,
            "floor_strike": floor_strike,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="KXZEC15M")
    ap.add_argument("--out", default="kalshi_zec15m",
                    help="output stem; writes <stem>_trades.csv and <stem>_meta.csv")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--min-close-ts", type=int, default=None)
    ap.add_argument("--max-close-ts", type=int, default=None)
    ap.add_argument("--limit-markets", type=int, default=None,
                    help="cap markets pulled (smoke test); takes the most recent ones")
    ap.add_argument("--max-seconds-left", type=int, default=900,
                    help="only keep trades within this many seconds of close "
                         "(900 = the whole 15-min window)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-interval", type=float, default=0.06,
                    help="min seconds between API calls across all workers")
    ap.add_argument("--resume", action="store_true",
                    help="skip markets already present in the existing output files")
    args = ap.parse_args()

    if args.base_url is None:
        print("Auto-detecting a working Kalshi API host...")
        args.base_url = find_working_base_url()

    trades_path = f"{args.out}_trades.csv"
    meta_path = f"{args.out}_meta.csv"

    print(f"Listing settled '{args.series}' markets...")
    markets = list_settled_markets(args.base_url, args.series,
                                   args.min_close_ts, args.max_close_ts)
    print(f"  found {len(markets)} settled markets")

    markets.sort(key=lambda m: m.get("close_time") or "", reverse=True)
    if args.limit_markets:
        markets = markets[: args.limit_markets]

    done = set()
    if args.resume and os.path.exists(meta_path):
        done = set(pd.read_csv(meta_path)["ticker"])
        print(f"  resume: {len(done)} markets already scraped, skipping them")
    todo = [m for m in markets if m["ticker"] not in done]
    print(f"  scraping trades for {len(todo)} markets")

    all_rows, meta_rows, failures = [], [], []
    lock = threading.Lock()

    def work(m):
        ticker = m["ticker"]
        close_ts = to_unix(m.get("close_time"))
        result = m.get("result") or m.get("settlement_result")
        if close_ts is None or result not in ("yes", "no"):
            with lock:
                failures.append((ticker, "missing close_time/result"))
            return
        try:
            trades = fetch_trades(args.base_url, ticker, args.min_interval)
        except RuntimeError as e:
            with lock:
                failures.append((ticker, str(e)[:120]))
            return
        rows = flatten(ticker, close_ts, result, m.get("floor_strike"),
                       trades, args.max_seconds_left)
        with lock:
            all_rows.extend(rows)
            meta_rows.append({
                "ticker": ticker,
                "floor_strike": m.get("floor_strike"),
                "expiration_value": m.get("expiration_value"),
                "result": result,
                "open_time": m.get("open_time"),
                "close_time": m.get("close_time"),
                "close_ts": close_ts,
                "n_trades": len(trades),
            })

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(tqdm(ex.map(work, todo), total=len(todo), desc="trades"))

    trades_df = pd.DataFrame(all_rows)
    meta_df = pd.DataFrame(meta_rows)
    print(f"\nScraped {len(meta_df)} markets, {len(trades_df)} executions, "
          f"{len(failures)} failures.")
    if failures:
        print("First few failures:", failures[:5])
    if trades_df.empty:
        print("Nothing to write.")
        return

    append = args.resume and os.path.exists(trades_path)
    trades_df.sort_values(["ticker", "trade_ts"]).to_csv(
        trades_path, index=False, mode="a" if append else "w", header=not append)
    meta_df.to_csv(meta_path, index=False,
                   mode="a" if append else "w", header=not append)
    print(f"Wrote {trades_path} and {meta_path}")


if __name__ == "__main__":
    sys.exit(main())
