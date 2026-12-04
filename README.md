# Structured Products with Crypto

**Capital protection with Bitcoin exposure: code for the working paper**

This repository contains `spsim`, the Python package behind the working paper
*Structured Products with Crypto: Capital Protection with Crypto Exposure*
(F879 LLC, v0.9, December 2026). Every model number, table and figure in the
paper is produced by this code, and a test suite checks the numbers the paper
quotes.

> The paper is a beta version circulated for feedback. Comments on the paper
> or the code are welcome: open an issue here or write to
> [f879@waterlemon.us](mailto:f879@waterlemon.us).
> More at [www.waterlemon.us](https://www.waterlemon.us).

## The research in brief

Bitcoin (BTC) has delivered high long-term returns, but its volatility keeps
many risk-averse investors away. The paper studies a simple capital-protected
structure built for them:

- a **safe asset** protects a chosen share of the principal (the *floor*,
  for example 90%), and
- the rest, plus the safe asset's yield, buys a **call option on BTC**.

The investor knows the worst case at issue and keeps uncapped upside above the
strike. Two ways of financing the call are compared:

| | Safe asset | How the call is paid for |
|---|---|---|
| **Model A** | US Treasury or investment-grade zero-coupon bond, bought at a discount | The discount buys calls at issue |
| **Model B** | Regulated USD stablecoin held at par | Platform rewards buy calls in monthly tranches |

Every part is available on regulated US markets (CME, Bitnomial, IBIT
options), so the structure can be bought as a note or built directly by a
self-directed investor.

The main results:

- **Backtest, 2015–2026:** across 130 one-year windows, the floor held in every
  window. Rolled every year at 90% protection, the structure cut BTC's
  maximum drawdown from 83% to 37% while compounding at about 51% a year
  (BTC: 67%).
- **Simulation:** in about half of all years the structure returns only its
  floor; its value comes from occasional large gains.
- **Dynamic protection (CPPI)** breached its floor in a one-day crash such as
  12 March 2020; protection built from options did not.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/michaelglanger/crypto-structured-products.git
cd crypto-structured-products
poetry install            # or: pip install numpy pandas matplotlib pyyaml pytest
```

## Usage

```bash
poetry run spsim fetch    # download market data into data/
poetry run spsim all      # backtest, Monte Carlo, tables and figures (about a minute)
poetry run pytest         # check the numbers the paper quotes
```

Without Poetry, use `python -m spsim fetch`, `python -m spsim all` and
`python -m pytest`.

Individual steps: `spsim backtest`, `spsim montecarlo`, `spsim tables`,
`spsim figures`. Use `--config my.yaml` to run a variant; the base case is
`config/base.yaml`, where protection levels, strikes, volatility skew,
futures basis, simulation settings and sensitivity cases are set.

Outputs:

| Folder | Contents |
|---|---|
| `data/` | Downloaded market data |
| `results/` | Raw results as CSV |
| `tables/` | LaTeX tables in the paper's format |
| `images/` | Figures as PDF |

The LaTeX tables use `booktabs` and `xcolor` (with the `table` option). Long
tables put a faint rule between rows; to compile them in your own document, define:

```latex
\definecolor{borderlight}{RGB}{226,232,240}   % or any light grey
\newcommand{\rowsep}{\arrayrulecolor{borderlight}\specialrule{0.3pt}{1.5pt}{1.5pt}\arrayrulecolor{black}}
```

## Data

`spsim fetch` downloads the public data the paper uses; none of it is
redistributed here.

| Series | Source |
|---|---|
| BTC/USD daily close | Bitstamp |
| One-year Treasury yield (DGS1), three-month bill rate (DTB3) | FRED, Federal Reserve Bank of St. Louis |
| BTC implied volatility index (DVOL) | Deribit |

Before DVOL exists (March 2021), implied volatility is proxied by 90-day
realised volatility times the median ratio of DVOL to realised volatility
from March 2021 to October 2026. That period is fixed, so new data do not
change past results.

The paper's live case study uses a snapshot of IBIT option quotes from
12 November 2026, which is not included. Without it, the case-study table is
skipped and its three tests are reported as skipped. Everything else runs
from the downloaded data.

## Code map

| Module | Contents |
|---|---|
| `spsim/data.py` | Data download and loading; pre-2021 implied-volatility proxy |
| `spsim/pricing.py` | Black-76 and Black–Scholes, volatility skew, futures basis |
| `spsim/structures.py` | Model A, Model B (fixed or resetting strike), call spreads, whole contracts |
| `spsim/engine.py` | One-year windows, rolled strategies, daily valuation |
| `spsim/scenarios.py` | Worked example ($100,000 at 90% protection, at-the-money strike) and scenario tables |
| `spsim/case_study.py` | Case study at market prices (needs the quotes snapshot) |
| `spsim/backtest.py` | Historical backtest, 2015–2026 |
| `spsim/simulation.py` | Monte Carlo: geometric Brownian motion, jump-diffusion, block bootstrap |
| `spsim/strike_study.py` | Which strike? Backtest and simulation across strikes from 90% to 150% |
| `spsim/cppi.py` | CPPI (dynamic protection), historical and simulated |
| `spsim/metrics.py` | CAGR, drawdown, Sharpe, Sortino, outcome distributions |
| `spsim/report.py` | LaTeX tables |
| `spsim/figures/` | All figures |
| `tests/` | Checks every number the paper quotes |

## Main conventions

- One-year notes, USD throughout, before fees (fees are a separate sensitivity
  in the paper).
- Calls are bought in fractional contracts unless a contract size is set in
  the configuration.
- Model B's rewards are paid monthly at the three-month bill rate. A reward is
  kept as cash when the call it would buy costs less than 0.01% of the BTC
  price at issue.
- Monte Carlo: 20,000 paths, 15% expected return and 50% volatility in the
  base case, with a fixed random seed.

## How to cite

> Langer-Monsalve, M. G. (2026). *Structured Products with Crypto: Capital
> Protection with Crypto Exposure* (Working Paper v0.9). F879 LLC.
> https://github.com/michaelglanger/crypto-structured-products

## Disclaimer

This code and the paper are for research and educational purposes only. They
are not investment, legal or tax advice, nor an offer or solicitation to buy
or sell any security or financial product. Options and crypto assets are
risky; past and simulated performance does not guarantee future results.

## License

The code is released under the [MIT License](LICENSE), © 2026 F879 LLC.
