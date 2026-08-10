# Kalshi BTC 15-min scraper + "buy the favorite late" backtest

## Setup (run locally — my sandbox can't reach kalshi.com)

```bash
pip install requests pandas tqdm numpy
```

## 1. Scrape history

```bash
python scraper.py --out kalshi_btc15m.csv
```

This paginates through every settled market in the `KXBTC15M` series and
pulls 1-minute candlesticks for each one (open/close/mean price, yes bid/ask,
volume, open interest), plus a metadata table with `floor_strike`,
`expiration_value`, and the settlement `result` per market. Expect this to
take a while — there are tens of thousands of these markets (one pair every
15 minutes since the series launched), and it's rate-limited to be polite to
the free tier.

Use `--min-close-ts` / `--max-close-ts` to grab a date range instead of the
full history, and `--limit-markets 200` to do a quick smoke test first. I
wrote this against Kalshi's documented endpoints as of today, but Kalshi does
occasionally rename/relocate routes — if you get 404s, check
https://docs.kalshi.com/api-reference for the current path and pass
`--base-url` if the host changed.

## 2. Backtest the strategy

```bash
python backtest.py --candles kalshi_btc15m.csv --meta kalshi_btc15m_meta.csv \
                    --dist-threshold 0.35 --time-threshold 120
```

This buys **one contract, once, per market** — whichever side (YES/NO) the
contract is currently favoring — the first time both:

- `|contract_price - 0.50| >= dist-threshold` (price is "far from a coin flip")
- `seconds_left <= time-threshold` (late in the window)

are true, at that moment's ask price, and holds to settlement. It outputs
win rate, ROI on capital staked, average P&L/trade, fees paid, and max
drawdown, and dumps every trade to `trades.csv`.

`--grid` sweeps a range of thresholds and ranks them by ROI — useful for
seeing the _shape_ of the edge (does it get better or worse as you get
closer to expiry / further from 50c), but see the overfitting warning below.

## Why this uses contract price, not raw BTC $ distance from strike

Kalshi's candlesticks give you the contract's price (0–1, i.e. the market's
implied probability), not the raw BTC spot price. Since the strike
(`floor_strike`) is fixed at market open and BTC moves continuously, contract
price _is_ essentially a real-time transform of "how far is BTC from the
strike, adjusted for time left" — so using `|price - 0.5|` as your "far from
target" signal is a reasonable and readily-available proxy.

If you want the literal dollar/percent distance instead (e.g. to separate
"far from strike but lots of time left, still could revert" from "far from
strike with no time left, basically decided"), pull a BTC 1-minute spot feed
(Binance `klines`, Coinbase, etc.) for the same timestamps, join it to
`floor_strike` from the meta table, and compute `spot - floor_strike`
yourself — then swap that into `backtest.py`'s entry condition in place of
`dist`. I didn't wire this up by default since it adds an external data
dependency you'd need to choose and rate-limit separately.

## The actual economics of this strategy — read before running real money

Buying the favorite late for pennies is a coherent shape of trade, but
whether it's _profitable_ depends entirely on one empirical question your
backtest will answer: **does Kalshi's contract price under-react to how
little time is left relative to how far the price is?**

- If the market prices these efficiently, a contract at 92¢ with 90 seconds
  left really does resolve YES about 92% of the time, and your expected P&L
  per trade before fees is ~0. Any edge left over is only what's needed to
  cover Kalshi's per-contract fee (~2–7¢ depending on price and schedule),
  meaning you'd be _slightly negative EV_ on average even though you win the
  overwhelming majority of trades.
- Because you're **buying** (not selling) contracts, your downside per trade
  is capped at what you paid — you can't get wiped out by one bad interval
  the way a strategy that _sells_ cheap options can. But a long run of ~90%
  win-rate trades with a small negative edge still bleeds capital slowly and
  steadily; "mostly winning" is not the same as "profitable" once fees are
  netted in.
- Realistic execution matters a lot here: the backtest above fills at the
  candle's _close_ ask price, but real fills late in a fast-moving window can
  slip past what a 1-minute bar shows, and liquidity at 95¢+ with 30 seconds
  left can be thin. Treat the backtest numbers as an optimistic upper bound,
  not a live-trading estimate.
- The `--grid` sweep is fit **in-sample** on whatever date range you feed it.
  Split your data into a training window (pick thresholds) and a held-out
  test window (check if they still work) before trusting any specific
  threshold pair — a threshold that looks great over one week of BTC chop can
  easily be noise.

None of this means the strategy can't work — it's a real, testable
hypothesis and your scraped history will tell you either way. It just means
"high win rate" alone isn't the metric to trust; `roi_on_staked` and
`avg_pnl_per_trade` after fees are.

This is not financial advice — I'm not a financial advisor, and past
settlement patterns in this data are not a guarantee of future pricing
behavior.
