# Undervisited Radar

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500 in USDC).

A Python 3.13 stdlib-only program that ranks the under-25k-visit Roblox
games likeliest to break out past 100,000 visits within 30 days. It reads
`/input/<id>.in` and writes `/output/<id>.out` as `{"ranked": [...]}`.

## How it works

- **Features** from each game's 14-day daily-visits series: log coverage
  of the recent rate vs the rate required to reach 100k, log growth of the
  last 7 days vs the first 7, recent acceleration, log trend slope, spike
  size, favorites/visits ratio, average session length, age, recent
  volume, and the fraction of zero days (new launches).
- **Binned (GAM) logistic classifier** over those features, capturing the
  non-monotonic effects — e.g. games whose recent rate already meets the
  required rate almost never break out, and very steep slopes fade.
- **Ridge regression** on log forward 30-day visits gives a second,
  forward-looking score. The final order is the average of the two
  percentile ranks (50/50 ensemble).
- **Calibration**: a small logistic on the GAM margin plus week-level
  platform drift estimates the expected number of breakouts; the list
  length is `round(Bhat * 0.8)`, clamped to [3, 10].
- **Dead-week gate**: when aggregate platform drift is weak and the
  expected breakout count is low, the week looks breakout-free, so the
  answer is the empty list.

Names, creators, ids and dates carry no signal and are never used. The
program is deterministic, runs in ~15 ms per case, and needs no network.

## Validation

On the 12 practice snapshots shipped with the kit (leave-one-week-out):
**10/12 pass the 0.4 bar, mean DCG-style score 0.689** — quiet weeks
0.296–0.765, normal weeks 0.339–0.805, viral weeks 0.607–0.890, and all
three no-breakout weeks score 1.000 (empty list). The toy example outputs
`["g114"]` exactly.

## Run

```sh
python3 main.py   # reads /input/*.in, writes /output/*.out
```

## License

MIT — see [LICENSE](LICENSE).
