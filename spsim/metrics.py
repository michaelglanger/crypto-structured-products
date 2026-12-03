"""Performance statistics for daily value series."""
from math import sqrt

import numpy as np
import pandas as pd

YEAR = 365


def stats(v: pd.Series, rf: pd.Series) -> dict:
    """CAGR, max drawdown, volatility, Sharpe and Sortino (daily, annualised).

    rf is an annual rate series (DTB3); excess returns use rf / 365 a day.
    """
    r = v.pct_change().dropna()
    ex = r - rf.reindex(r.index).fillna(0) / YEAR
    yrs = (v.index[-1] - v.index[0]).days / YEAR
    down = ex[ex < 0]
    return dict(
        cagr=(v.iloc[-1] / v.iloc[0]) ** (1 / yrs) - 1,
        mdd=(v / v.cummax() - 1).min(),
        vol=r.std() * sqrt(YEAR),
        sharpe=ex.mean() / r.std() * sqrt(YEAR),
        sortino=ex.mean() / sqrt((down ** 2).sum() / len(ex)) * sqrt(YEAR),
        final=v.iloc[-1] / v.iloc[0],
    )


def outcome_stats(returns: np.ndarray, safe: float) -> dict:
    """Distribution of one-year returns (Monte Carlo or historical windows)."""
    q = np.quantile(returns, [0.05, 0.25, 0.5, 0.75, 0.95])
    return dict(
        mean=float(returns.mean()),
        p_loss=float(np.mean(returns < -1e-9)),
        p_beat_safe=float(np.mean(returns > safe + 1e-9)),
        q05=q[0], q25=q[1], median=q[2], q75=q[3], q95=q[4],
    )
