"""Section 6.4: which strike? Model A at 90% protection, strikes from 90% to 150%
of the BTC price at issue, in the backtest and in the simulation.

Outputs results/results_strike.csv (one row per strike and source) and
tables/strike-study.tex.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import simulation as sim
from .data import load
from .engine import rolled, run_window
from .metrics import stats
from .structures import Design

STRIKES = (0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
P = 0.9
GAMMA = 3            # relative risk aversion of the "cautious investor"


def certainty_equivalent(r, gamma=GAMMA):
    """Sure one-year return with the same CRRA expected utility as returns r."""
    w = 1 + np.asarray(r)
    if gamma == 1:
        return float(np.exp(np.log(w).mean()) - 1)
    return float(np.mean(w ** (1 - gamma)) ** (1 / (1 - gamma)) - 1)


def run(cfg):
    m = load(cfg["data_dir"])
    rf = m.frame["rb"]
    bt = cfg["backtest"]
    starts = pd.date_range(*bt["window_starts"], freq="MS")
    rows = []
    for k in STRIKES:
        d = Design(p=P, moneyness=k)
        v = np.array([run_window(m, t, d, "A") for t in starts]) - 1
        s = stats(rolled(m, bt["rolled_start"], bt["rolled_years"], d, "A"), rf)
        rows.append(dict(source="backtest", strike=k, mean=v.mean(), median=float(np.median(v)),
                         p_gain=float(np.mean(v > 1e-9)), cagr=s["cagr"], mdd=s["mdd"], sharpe=s["sharpe"]))
    mc = cfg["montecarlo"]
    hist = sim.history_returns(m, *mc["history"])
    jumps = sim.calibrate_jumps(hist, mc["jump_threshold_sd"])
    for i, model in enumerate(mc["models"]):
        paths = sim.simulate_paths(model, mc["paths"], mc["mu"], mc["real_vol"], mc["seed"] + i,
                                   hist, jumps, mc["block_days"])
        for k in STRIKES:
            r = sim.structure_returns(paths, [P], [], mc["implied_vol"], mc["rate"], k)[f"Model A {round(P * 100)}%"]
            rows.append(dict(source=model, strike=k, mean=float(r.mean()), median=float(np.median(r)),
                             p_gain=float(np.mean(r > 1e-9)), ce=certainty_equivalent(r)))
    # robustness: expected return 0% and 30%; realised volatility below and above the implied
    for label, mu, rv in [("gbm_mu0", 0.0, mc["real_vol"]), ("gbm_mu30", 0.30, mc["real_vol"]),
                          ("gbm_rv35", mc["mu"], 0.35), ("gbm_rv80", mc["mu"], 0.80)]:
        paths = sim.simulate_paths("gbm", mc["paths"], mu, rv, mc["seed"], hist, jumps, mc["block_days"])
        for k in STRIKES:
            r = sim.structure_returns(paths, [P], [], mc["implied_vol"], mc["rate"], k)[f"Model A {round(P * 100)}%"]
            rows.append(dict(source=label, strike=k, mean=float(r.mean()), median=float(np.median(r)),
                             p_gain=float(np.mean(r > 1e-9)), ce=certainty_equivalent(r),
                             ce_log=certainty_equivalent(r, 1)))
    out = pd.DataFrame(rows)
    out.to_csv(f"{cfg['results_dir']}/results_strike.csv", index=False)
    return out


def write_table(tables_dir, results_dir):
    from .report import HEADER, hairlines, pct
    f = Path(results_dir) / "results_strike.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    bt = r[r.source == "backtest"].set_index("strike")
    mc = r[r.source == "gbm"].set_index("strike")
    lines = []
    for k in STRIKES:
        label = f"{k:.0%}" + (" (ATM)" if k == 1.0 else "")
        lines.append(f"    {label.replace('%', chr(92) + '%')} & {pct(bt.at[k, 'cagr'])} & {pct(-bt.at[k, 'mdd'])}"
                     f" & {pct(bt.at[k, 'p_gain'])} & {pct(mc.at[k, 'mean'])} & {pct(mc.at[k, 'p_gain'])}"
                     f" & {pct(mc.at[k, 'ce'], sign=True)} \\\\")
    body = "\n".join(hairlines(lines))
    tex = HEADER + rf"""\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}
\toprule
 & \multicolumn{{3}}{{c}}{{Backtest, 2015--2026}} & \multicolumn{{3}}{{c}}{{Simulation}} \\
\cmidrule(lr){{2-4}}\cmidrule(l){{5-7}}
Strike & \shortstack[r]{{Compounded\\return a year}} & \shortstack[r]{{Maximum\\drawdown}} & \shortstack[r]{{Windows\\with a gain}}
 & \shortstack[r]{{Expected\\return}} & \shortstack[r]{{Chance\\of a gain}} & \shortstack[r]{{Certainty\\equivalent}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    (Path(tables_dir) / "strike-study.tex").write_text(tex)
