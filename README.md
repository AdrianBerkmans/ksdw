# Kalshi 15-min crypto scraper + "buy the favorite late" backtest

## Setup

```bash
pip install requests pandas tqdm numpy
```

## Two different datasets in this repo

| | candles (`scraper.py`) | trades (`trades_scraper.py`) |
|---|---|---|
| resolution | 1 minute (finest Kalshi offers) | every execution, sub-second stamps |
| answers | "what was the price late in the window" | "could I actually have gotten filled at T-20s, at what price, in what size" |
| used by | `backtest.py`, `simple_95_3min.py`, `compounding_strategy.py`, `stop_loss_backtest.py`, `calibration_scan.py` | `zec_backtest.py` |

The candle-based scripts **cannot** evaluate an entry inside the final minute —
the last candle spans the whole final 60 seconds, so "enter at 20s left" is not
expressible, and those scripts implicitly assume you always get filled at the
candle price. That assumption is exactly what's in question for late entries,
which is why the ZEC work below is built on trade ticks instead.

## ZEC (or any series): tick-level scrape + fill-aware backtest

```bash
python trades_scraper.py --series KXZEC15M --out kalshi_zec15m
python trades_scraper.py --series KXBTC15M --out kalshi_btc15m_trades --limit-markets 1200

# is a late entry reachable at all?
python zec_backtest.py --trades kalshi_zec15m_trades.csv --meta kalshi_zec15m_meta.csv --fill-report

# backtest a specific entry time
python zec_backtest.py --trades kalshi_zec15m_trades.csv --meta kalshi_zec15m_meta.csv \
                       --entry-seconds 20 --price-threshold 0.95

# how does the edge change as you move the entry toward close?
python zec_backtest.py --trades kalshi_zec15m_trades.csv --meta kalshi_zec15m_meta.csv --sweep
```

`zec_backtest.py` never assumes a fill. It places the order at `--entry-seconds`
before close, then only fills against executions that **actually printed** on
your side, at or below your limit, within `--fill-window` seconds. If nothing
printed, the trade is recorded as a no-fill and excluded — so a market you
couldn't have traded can't contribute fake P&L.

**Watch the price ticks.** These crypto books quote in tenths of a cent up to
`0.999`, not whole cents capped at `0.99`. At 20 seconds left the favorite is
usually 0.992–0.999, meaning you risk ~99.9c to win ~0.1c.

### Results on ZEC (4,097 settled markets, 2026-06-30 → 2026-08-12)

**1. The fill asymmetry is real, but smaller than it looks.** Share of ZEC
markets with at least one execution in a given window before close:

| window | 15–20s | 20–30s | 30–45s | 45–60s | 60–120s |
|---|---|---|---|---|---|
| markets with any print | 24.7% | 49.6% | 57.3% | 69.9% | 92.0% |

So a 20s-before-close entry is reachable in roughly a quarter of ZEC markets —
better than nothing, but you are passing on ~75% of the book, and the backtest
only counts the ones you could actually hit.

**2. The strategy is not profitable — it is break-even noise.** Every entry
time from 10s to 300s comes back `INCONCLUSIVE`, and the observed loss rate sits
essentially on top of the break-even loss rate at each one:

| entry | filled | win rate | loss rate | break-even loss rate | avg P&L/trade |
|---|---|---|---|---|---|
| 10s | 684 | 99.85% | 0.146% | 0.349% | +$0.27 |
| 20s | 896 | 99.67% | 0.335% | 0.417% | +$0.11 |
| 45s | 1345 | 99.33% | 0.669% | 0.674% | +$0.10 |
| 120s | 1304 | 97.78% | 2.224% | 1.545% | +$0.02 |

That is what an efficiently-priced book looks like: the contract price is a fair
estimate of the settlement probability, and Kalshi's fee is roughly what tips it
negative. Total P&L across 896 trades at the 20s entry was **+$100 on $72,388
staked** (0.14%) — with a max drawdown of $89, i.e. one bad trade nearly erased
six weeks of gains.

**3. Why the win rate lies, and why there's no t-stat here any more.** A win
pays ~$0.30 and a loss costs ~$99.50, so **239 wins are needed to repay one
loss**. A t-test on mean P&L reports a confident-looking edge (t=+4.6 at the 10s
entry, and it even survived a train/test split) purely because the loss tail is
undersampled — the distribution is far too skewed for the normality a t-test
assumes. `zec_backtest.py` therefore reports the decisive statistic instead: an
exact (Clopper–Pearson) confidence interval on the **loss rate**, compared
against the break-even loss rate `q* = 1 - price - fee`. On six weeks of ZEC
data that CI straddles break-even at every horizon, so the data cannot tell a
real edge from a slow bleed.

**Bottom line:** ZEC's better late liquidity makes the trade *executable* where
BTC's does not. It does not make it *profitable*. Being able to get filled at
T-20s is necessary but not sufficient, and nothing here clears the fee.

One caveat the backtest cannot answer: if ZEC's book is still quoting 99.9c
fifteen seconds before settlement while BTC's has gone quiet, it is worth asking
why someone is still offering. Whoever is resting that offer may be pricing off
a faster ZEC index feed than yours, in which case the fills you get are the ones
they were willing to give you.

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
