"""Historical backtest engine: one-year notes, rolled strategies, daily values.

Base-case conventions (Section 7):
  * one-year term, strike set by Design.moneyness (ATM = 1.0), no fees;
  * Model A: 1-year Treasury zero at DGS1, option rate DGS1;
  * Model B: stablecoin at par, rewards at DTB3 (rate of the prior month),
    monthly tranches, final month's reward kept as cash;
  * call priced with Black-76 on F = S exp((r + basis) tau).
"""
import pandas as pd

from .data import YEAR, Market
from .pricing import Pricer
from .structures import Design, Holding, model_a, model_b_initial, model_b_tranche


def _tranche_dates(t0):
    out = []
    for j in range(1, 13):
        tj = t0 + pd.Timedelta(days=round(j * YEAR / 12))
        tprev = t0 + pd.Timedelta(days=round((j - 1) * YEAR / 12))
        out.append((tj, tprev))
    return out


def _value(h: Holding, model, pricer, d, t, t1, N, p, y0):
    tau = (t1 - t).days / YEAR
    S, sig, y = d.at[t, "S"], d.at[t, "sig"], d.at[t, "y"]
    opts = sum(l.value(pricer, S, sig, tau, y) for l in h.legs)
    if model == "A":
        return p * N / (1 + y) ** tau + opts + h.cash / (1 + y) ** tau
    return p * N + h.cash + opts


def run_window(m: Market, t0, design: Design, model: str, N=1.0, pricer=Pricer(), daily=False):
    """One one-year note issued at t0. Returns maturity value, or
    (value, daily path, holding) when daily=True."""
    d = m.frame
    t1 = t0 + pd.Timedelta(days=YEAR)
    S0, y0, s0 = d.at[t0, "S"], d.at[t0, "y"], d.at[t0, "sig"]
    p = design.p
    if model == "A":
        h = model_a(pricer, design, N, S0, y0, s0)
        if not daily:
            return h.maturity_value(d.at[t1, "S"])
        path = [_value(h, "A", pricer, d, t, t1, N, p, y0) for t in pd.date_range(t0, t1, freq="D")]
        return path[-1], path, h

    h, K0, K20 = model_b_initial(pricer, design, N, S0, s0, 1.0, y0)
    buys = {tj: p * N * ((1 + d.at[tp, "rb"]) ** (1 / 12) - 1) for tj, tp in _tranche_dates(t0)}

    def buy(t):
        tau = (t1 - t).days / YEAR
        model_b_tranche(h, pricer, design, buys[t], d.at[t, "S"], K0, K20,
                        d.at[t, "sig"], tau, d.at[t, "y"])

    if not daily:
        for t in buys:
            buy(t)
        return h.maturity_value(d.at[t1, "S"])
    path = []
    for t in pd.date_range(t0, t1, freq="D"):
        if t in buys:
            buy(t)
        path.append(_value(h, "B", pricer, d, t, t1, N, p, y0))
    return path[-1], path, h


def rolled(m: Market, start, years, design: Design, model: str, pricer=Pricer(), N0=1.0) -> pd.Series:
    """Roll one-year notes annually from start; daily value series from N0
    (N0 matters only with whole contracts)."""
    vals, N, t0 = [], N0, pd.Timestamp(start)
    for _ in range(years):
        VT, path, _ = run_window(m, t0, design, model, N, pricer, daily=True)
        vals += path[:-1]
        N = VT
        t0 = t0 + pd.Timedelta(days=YEAR)
    vals.append(N)
    return pd.Series(vals, index=pd.date_range(start, periods=len(vals), freq="D"))


def spot_series(m: Market, start, years) -> pd.Series:
    start = pd.Timestamp(start)
    return m.frame["S"].loc[start:start + pd.Timedelta(days=years * YEAR)]


def tbill_series(m: Market, start, years) -> pd.Series:
    start = pd.Timestamp(start)
    rf = m.frame["rb"].loc[start:start + pd.Timedelta(days=years * YEAR)]
    return (1 + rf / YEAR).cumprod()
