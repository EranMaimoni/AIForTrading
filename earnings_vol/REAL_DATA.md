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
