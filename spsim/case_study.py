"""'Building it today': Model A self-built on IBIT options at market quotes.

Quotes are a dated snapshot (data/ibit_quotes_2026-11-12.csv). The safe leg is
a one-year Treasury at the latest one-year yield in the paper's data (FRED
DGS1). Contracts are whole, bought at the ask; unspent budget earns the bond
yield. All amounts in USD.
"""
from dataclasses import dataclass
from math import exp, log, sqrt

import pandas as pd

from .pricing import ncdf

QUOTES = "data/ibit_quotes_2026-11-12.csv"
SPOT = 39.05               # IBIT, pre-market 13 November 2026
BTC_PER_SHARE = 0.000566   # BlackRock (2026)
YIELD = 0.0456             # FRED DGS1, 10 November 2026
TRADE_DATE, EXPIRY = pd.Timestamp("2026-11-13"), pd.Timestamp("2027-12-17")


def bs_call(S, K, sigma, T, r):
    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    return S * ncdf(d1) - K * exp(-r * T) * ncdf(d1 - sigma * sqrt(T))


def implied_vol(price, S, K, T, r):
    lo, hi = 0.01, 3.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bs_call(S, K, mid, T, r) < price else (lo, mid)
    return (lo + hi) / 2


@dataclass
class Leg:
    strike: float
    moneyness: float
    ask: float
    mid: float
    spread_pct: float      # (ask - bid) / mid
    iv: float
    contracts: int
    premium: float
    unspent: float
    btc: float
    participation: float
    participation_mid: float   # fractional, at the mid: no spread, no rounding
    value_up50: float          # value at maturity if IBIT ends 50% higher


def build(N=100_000, p=0.9, quotes=QUOTES, up=0.5):
    q = pd.read_csv(quotes, comment="#")
    T = (EXPIRY - TRADE_DATE).days / 365
    r = log(1 + YIELD)
    bond = p * N / (1 + YIELD)
    budget = N - bond
    legs = []
    for _, row in q.iterrows():
        mid = (row.bid + row.ask) / 2
        n = int(budget / (100 * row.ask))
        premium = n * 100 * row.ask
        unspent = budget - premium
        ST = SPOT * (1 + up)
        value = p * N + unspent * (1 + YIELD) + n * 100 * max(ST - row.strike, 0)
        legs.append(Leg(row.strike, row.strike / SPOT, row.ask, mid, (row.ask - row.bid) / mid,
                        implied_vol(mid, SPOT, row.strike, T, r), n, premium, unspent,
                        n * 100 * BTC_PER_SHARE, n * 100 * SPOT / N,
                        budget / (100 * mid) * 100 * SPOT / N, value))
    return dict(T=T, bond=bond, budget=budget, legs=legs)
