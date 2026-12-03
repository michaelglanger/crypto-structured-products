"""Monte Carlo for one-year notes under three models of BTC prices.

  gbm        geometric Brownian motion;
  jump       Merton jump-diffusion, jumps calibrated to daily BTC history
             (moves beyond `jump_threshold_sd` standard deviations);
  bootstrap  block bootstrap of standardised daily BTC log returns, which
             keeps fat tails and volatility clustering.

All three are scaled to the same volatility (`real_vol`) and drift-corrected
so that the simulated mean of S_T / S_0 equals 1 + mu exactly. They therefore
differ only in the shape of the distribution, which is what the comparison is
meant to isolate. Calls are priced at inception (and, for Model B, at each
monthly tranche) with Black-76 at a flat `implied_vol`, as in the backtest.
"""
from dataclasses import dataclass
from math import erf, log, sqrt

import numpy as np
import pandas as pd

from .cppi import cppi_paths
from .data import YEAR, Market
from .metrics import outcome_stats
from .structures import MIN_PRICE   # a tranche whose call costs less than 0.01% of S_0 is kept as cash

_erf = np.vectorize(erf, otypes=[float])


def b76_vec(F, K, sigma, T, r):
    """Vectorised Black-76 call; F and T broadcast together."""
    F, T = np.broadcast_arrays(np.atleast_1d(np.asarray(F, float)), np.asarray(T, float))
    out = np.maximum(F - K, 0.0)
    live = T > 1e-12
    if np.any(live):
        Fl, Tl = F[live], T[live]
        sd = sigma * np.sqrt(Tl)
        d1 = (np.log(Fl / K) + 0.5 * sd ** 2) / sd
        n = lambda x: 0.5 * (1 + _erf(x / sqrt(2)))
        out[live] = np.exp(-r * Tl) * (Fl * n(d1) - K * n(d1 - sd))
    return out


@dataclass
class Jumps:
    lam: float      # jumps a year
    mean: float     # mean log jump
    sd: float       # sd of log jump
    hist_vol: float # annual volatility of the calibration sample

    def scaled(self, vol):
        """Jumps rescaled so they keep their historical share of variance."""
        k = vol / self.hist_vol
        return Jumps(self.lam, self.mean * k, self.sd * k, vol)


def history_returns(m: Market, start, end) -> np.ndarray:
    S = m.frame["S"].loc[start:end]
    return np.log(S).diff().dropna().values


def calibrate_jumps(x: np.ndarray, threshold_sd=3.0) -> Jumps:
    big = x[np.abs(x - x.mean()) > threshold_sd * x.std()]
    return Jumps(len(big) / (len(x) / YEAR), float(big.mean()), float(big.std()),
                 float(x.std() * sqrt(YEAR)))


def _log_increments(model, n, rng, vol, hist=None, jumps=None, block=30):
    dt = 1 / YEAR
    if model == "gbm":
        return vol * sqrt(dt) * rng.standard_normal((n, YEAR))
    if model == "jump":
        jumps = jumps.scaled(vol)
        jv = jumps.lam * (jumps.mean ** 2 + jumps.sd ** 2)
        if jv >= vol ** 2:
            raise ValueError("jump variance exceeds the target volatility")
        sd_diff = sqrt(vol ** 2 - jv)
        k = rng.poisson(jumps.lam * dt, (n, YEAR))
        jump = jumps.mean * k + jumps.sd * np.sqrt(k) * rng.standard_normal((n, YEAR))
        return sd_diff * sqrt(dt) * rng.standard_normal((n, YEAR)) + jump
    if model == "bootstrap":
        z = (hist - hist.mean()) / hist.std()
        nb = -(-YEAR // block)
        starts = rng.integers(0, len(z), (n, nb))
        idx = (starts[:, :, None] + np.arange(block)) % len(z)
        return vol * sqrt(dt) * z[idx].reshape(n, -1)[:, :YEAR]
    raise ValueError(model)


def simulate_paths(model, n, mu, vol, seed=0, hist=None, jumps=None, block=30):
    """Daily paths of S_t / S_0, shape (n, 366), with mean S_T/S_0 = 1 + mu."""
    rng = np.random.default_rng(seed)
    inc = _log_increments(model, n, rng, vol, hist, jumps, block)
    lp = np.concatenate([np.zeros((n, 1)), np.cumsum(inc, axis=1)], axis=1)
    # drift correction: a constant daily drift a with mean(exp(lp_T + a*365)) = 1 + mu
    a = (log(1 + mu) - log(np.mean(np.exp(lp[:, -1])))) / YEAR
    return np.exp(lp + a * np.arange(YEAR + 1))




def structure_returns(paths, p_a, p_b, sigma, rate, moneyness=1.0):
    """One-year returns for spot, Model A and Model B (S_0 = 1, N = 1)."""
    ST, K, y, r = paths[:, -1], moneyness, rate, rate
    out = {"Spot BTC": ST - 1}
    c0 = float(b76_vec(np.exp(r), K, sigma, 1.0, r)[0])
    for p in p_a:
        alpha = (1 - p / (1 + y)) / c0
        out[f"Model A {round(p * 100)}%"] = p + alpha * np.maximum(ST - K, 0) - 1
    days = [round(j * YEAR / 12) for j in range(13)]
    for p in p_b:
        alpha = np.full(len(ST), (1 - p) / c0)
        cash = np.zeros(len(ST))
        for j in range(1, 13):
            reward = p * ((1 + rate) ** (1 / 12) - 1)
            tau = (YEAR - days[j]) / YEAR
            if tau <= 1e-9:
                cash += reward
                continue
            S = paths[:, days[j]]
            c = b76_vec(S * np.exp(r * tau), K, sigma, tau, r)
            ok = c >= MIN_PRICE
            alpha = alpha + np.where(ok, reward / np.maximum(c, MIN_PRICE), 0.0)
            cash = cash + np.where(ok, 0.0, reward)
        out[f"Model B {round(p * 100)}%"] = p + cash + alpha * np.maximum(ST - K, 0) - 1
    return out


def run(cfg, m: Market) -> dict:
    mc = cfg["montecarlo"]
    hist = history_returns(m, *mc["history"])
    jumps = calibrate_jumps(hist, mc["jump_threshold_sd"])

    def one(model, mu, vol, seed):
        paths = simulate_paths(model, mc["paths"], mu, vol, seed, hist, jumps, mc["block_days"])
        res = structure_returns(paths, mc["protection_a"], mc["protection_b"],
                                mc["implied_vol"], mc["rate"], mc["moneyness"])
        cp = cfg["cppi"]
        for v in cp["variants"]:
            res[v["label"]] = cppi_paths(paths, cp["p"], v["mult"], mc["rate"], v["rebalance"])
        rows = []
        p_worthless = float(np.mean(paths[:, -1] <= mc["moneyness"]))   # calls expire worthless
        for name, r in res.items():
            s = outcome_stats(r, mc["rate"])
            s["p_worthless"] = p_worthless
            floor = cp["p"] - 1 if (name.startswith("CPPI") or name == "Model A 90%") else None
            if floor is not None:
                s["p_breach"] = float(np.mean(r < floor - cp["breach_tol"]))
                s["q01"] = float(np.quantile(r, 0.01))
            rows.append(dict(model=model, mu=mu, vol=vol, structure=name, **s))
        return rows, res

    base, samples = [], {}
    for i, model in enumerate(mc["models"]):
        rows, res = one(model, mc["mu"], mc["real_vol"], mc["seed"] + i)
        base += rows
        samples[model] = res
    grid = []
    for i, model in enumerate(mc["models"]):
        for mu in mc["mu_grid"]:
            for vol in mc["vol_grid"]:
                rows, _ = one(model, mu, vol, mc["seed"] + i)
                grid += [r for r in rows if r["structure"] in ("Spot BTC", "Model A 100%", "Model A 90%", "Model B 90%")]
    base, grid = pd.DataFrame(base), pd.DataFrame(grid)
    out = cfg["results_dir"]
    base.to_csv(f"{out}/results_mc.csv", index=False)
    grid.to_csv(f"{out}/results_mc_grid.csv", index=False)
    pd.DataFrame([jumps.__dict__]).to_csv(f"{out}/results_mc_jumps.csv", index=False)
    np.savez_compressed(f"{out}/results_mc_samples.npz",
                        **{f"{k}|{n}": v.astype(np.float32) for k, d in samples.items() for n, v in d.items()})
    return dict(base=base, grid=grid, jumps=jumps, samples=samples)
