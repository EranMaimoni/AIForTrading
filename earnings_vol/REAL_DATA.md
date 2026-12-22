# Real-data inputs for `real.py`

Source: DoltHub, `post-no-preference/options` (`option_chain`) and
`post-no-preference/earnings` (`earnings_calendar`). Data files are not committed.

| File | Columns |
|---|---|
| `events.csv` | sym, ann, timing (AMC/BMO), entry, exit |
| `moves.csv` | sym, ann, move (past earnings reactions) |
| `entry.csv.gz`, `exit.csv.gz` | date, act_symbol, expiration, strike, call_put, bid, ask |

`entry` is the last snapshot before the release, `exit` the first one after it.
Snapshots on exchange holidays must be removed, as they repeat stale prices.

## Download

Scripts are in `download/`; run them from a scratch directory containing an empty
`data/` folder and `spy.json` (Yahoo daily chart JSON for SPY, used as the trading
calendar). Order: `s1.py`, `s2.py entry 10`, `s2.py exit 16`, `moves.py`. About 1.5 hours.

## Result (2022-01 to 2026-12): the strategy loses money

120 stocks drawn at random from the 300 most traded optionable names of 2021-12-15.
2,102 usable events, 312 passed every rule.

| Variant | Events | Win rate | Mean return on risk | 95% interval | CAGR | Sharpe |
|---|---|---|---|---|---|---|
| Rules as written | 312 | 41% | -13.5% | -17.2% to -9.7% | -4.2% | -2.2 |
| No premium filter | 648 | 37% | -17.6% | -20.4% to -14.9% | -10.1% | -3.6 |
| Premium >= 1.1 | 400 | 42% | -14.1% | -17.8% to -10.8% | -5.4% | -2.6 |
| Premium >= 1.3 | 233 | 40% | -14.4% | -18.6% to -10.3% | -3.1% | -2.0 |
| Pay half the spread | 312 | 50% | -7.8% | -11.6% to -4.0% | -2.6% | -1.5 |
| Fill at mid | 312 | 58% | -1.6% | -5.6% to +2.2% | -0.8% | -0.5 |

Negative in each of the five years. Costs explain most of the loss, but even
at mid prices there is no measurable edge.

Checks: 269 trades had at least one exit leg priced from neighbouring vols; they were
not systematically worse, and the method is unbiased on listed quotes (mean error 0.02%
of spot). Five trades with no exit price were booked at maximum loss.

Limits: expiries are two weeks out or more, not the event-week options where the
earnings premium is most concentrated; exit is often 1-2 sessions late; 481 events had no
quotes (21 symbols never do, including SNOW, NIO, UPST and MSTR); 8 symbols lack price history.
This rejects this version of the strategy, not every earnings-volatility strategy.
