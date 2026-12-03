"""Constant proportion portfolio insurance (CPPI), for comparison with the
option-based structures (Black and Jones, 1987; Black and Perold, 1992).

At each rebalancing date the portfolio holds BTC worth E = min(m * C, V),
where V is the portfolio value, C = max(V - F_t, 0) the cushion over the
floor F_t = pN / (1 + y)^(T - t), and m the multiplier; the rest is held in
a zero-coupon bond of the note's maturity bought at the issue-date yield y.
No leverage, no fees. If BTC falls by more than 1/m between two rebalancing
dates, V drops below the floor and the shortfall is locked in (gap risk).
"""
import numpy as np
import pandas as pd

from .data import YEAR, Market


def _cppi(S, p, mult, y, rebalance, N=1.0):
    """Vectorised CPPI over price paths S, shape (n, YEAR + 1). Returns values."""
    n, steps = S.shape
    tau = (YEAR - np.arange(steps)) / YEAR
    bond = 1.0 / (1 + y) ** tau                       # price of a zero paying 1 at T
    F = p * N * bond
    V = np.full(n, float(N))
    units_btc = np.zeros(n)
    units_bond = np.zeros(n)
    path = np.empty((n, steps))
    for t in range(steps):
        if t > 0:
            V = units_btc * S[:, t] + units_bond * bond[t]
        if t % rebalance == 0 and t < steps - 1:
            E = np.minimum(mult * np.maximum(V - F[t], 0.0), V)
            units_btc = E / S[:, t]
            units_bond = (V - E) / bond[t]
        path[:, t] = V
    return path


def cppi_window(m: Market, t0, p, mult, rebalance=1, N=1.0):
    """CPPI over one historical one-year window. Returns (V_T, daily path)."""
    d = m.frame
    t1 = t0 + pd.Timedelta(days=YEAR)
    S = d["S"].loc[t0:t1].values[None, :]
    path = _cppi(S, p, mult, d.at[t0, "y"], rebalance, N)[0]
    return path[-1], list(path)


def cppi_rolled(m: Market, start, years, p, mult, rebalance=1) -> pd.Series:
    vals, N, t0 = [], 1.0, pd.Timestamp(start)
    for _ in range(years):
        VT, path = cppi_window(m, t0, p, mult, rebalance, N)
        vals += path[:-1]
        N = VT
        t0 = t0 + pd.Timedelta(days=YEAR)
    vals.append(N)
    return pd.Series(vals, index=pd.date_range(start, periods=len(vals), freq="D"))


def cppi_paths(paths, p, mult, rate, rebalance=1):
    """One-year CPPI returns on simulated paths (S_0 = 1)."""
    return _cppi(paths, p, mult, rate, rebalance)[:, -1] - 1
