"""Section 7 backtest: writes results/*.csv from the YAML configuration."""
from pathlib import Path

import numpy as np
import pandas as pd

from .cppi import cppi_rolled, cppi_window
from .data import YEAR, load
from .engine import rolled, run_window, spot_series, tbill_series
from .metrics import stats
from .pricing import Pricer, VolModel
from .structures import Design


def _design(bt, p):
    return Design(p=p, moneyness=bt["moneyness"], b_strike=bt["b_strike"],
                  contract_btc=bt["contract_btc"])


def run(cfg) -> dict:
    bt, out = cfg["backtest"], Path(cfg["results_dir"])
    m = load(cfg["data_dir"])
    d = m.frame
    pricer = Pricer(VolModel(bt["skew"]), bt["basis"])
    starts = pd.date_range(*bt["window_starts"], freq="MS")
    PA, PB = bt["protection_a"], bt["protection_b"]

    # 1. One-year windows, monthly starts
    rows = []
    for t0 in starts:
        t1 = t0 + pd.Timedelta(days=YEAR)
        r = dict(start=t0.date(), spot=d.at[t1, "S"] / d.at[t0, "S"] - 1,
                 y=d.at[t0, "y"], sig=d.at[t0, "sig"])
        for p in PA:
            r[f"A{round(p * 100)}"] = run_window(m, t0, _design(bt, p), "A", pricer=pricer) - 1
        for p in PB:
            r[f"B{round(p * 100)}"] = run_window(m, t0, _design(bt, p), "B", pricer=pricer) - 1
        rows.append(r)
    windows = pd.DataFrame(rows)
    windows.to_csv(out / "results_windows.csv", index=False)

    # 2. Rolled strategies
    rf = d["rb"]
    start, years = pd.Timestamp(bt["rolled_start"]), bt["rolled_years"]
    series = {"Spot BTC": spot_series(m, start, years)}
    for p in PA:
        series[f"Model A {round(p * 100)}%"] = rolled(m, start, years, _design(bt, p), "A", pricer)
    for p in PB:
        series[f"Model B {round(p * 100)}%"] = rolled(m, start, years, _design(bt, p), "B", pricer)
    st = pd.DataFrame({k: stats(v, rf) for k, v in series.items()}).T
    st.loc["3-month T-bills"] = stats(tbill_series(m, start, years), rf)
    st.to_csv(out / "results_rolled.csv")
    pd.DataFrame(series).to_csv(out / "results_rolled_series.csv")

    # 3. Robustness: rolled from each month of the start year
    rob = []
    for s0 in pd.date_range(start, periods=12, freq="MS"):
        ny = bt["robustness_years"]
        for name, p, model in (("Spot BTC", None, None), ("Model A 90%", 0.9, "A"),
                               ("Model A 100%", 1.0, "A")):
            v = spot_series(m, s0, ny) if p is None else rolled(m, s0, ny, _design(bt, p), model, pricer)
            s = stats(v, rf)
            s.update(name=name, start=s0.date())
            rob.append(s)
    robustness = pd.DataFrame(rob)
    robustness.to_csv(out / "results_robustness.csv", index=False)

    # 4. Participation bought at each issue date
    part = []
    for t0 in starts:
        S0, y, s = d.at[t0, "S"], d.at[t0, "y"], d.at[t0, "sig"]
        c = pricer.call(S0, bt["moneyness"] * S0, s, 1.0, y) / S0
        part.append((t0.date(), y, s, c, (1 - 1 / (1 + y)) / c, (1 - 0.9 / (1 + y)) / c))
    participation = pd.DataFrame(part, columns=["start", "y", "sig", "c_pct", "part100", "part90"])
    participation.to_csv(out / "results_participation.csv", index=False)

    # 5. Sensitivity of rolled Model A to the pricing proxies
    sens = {}
    for case in cfg["sensitivity"]["cases"]:
        mm = m.with_proxy_vol(case["vol_mult"])
        pr = Pricer(VolModel(bt["skew"]), case["basis"])
        for p in cfg["sensitivity"]["protection"]:
            s = stats(rolled(mm, start, years, _design(bt, p), "A", pr), mm.frame["rb"])
            sens[(case["label"], f"Model A {round(p * 100)}%")] = (s["cagr"], s["mdd"])
    sensitivity = pd.DataFrame(sens, index=["cagr", "mdd"]).T
    sensitivity.to_csv(out / "results_sensitivity.csv")

    # 6. Design variants (rolled): call spread, skew, Model B strike reset
    variants = []
    for v in cfg["variants"]:
        des = Design(p=v["p"], moneyness=bt["moneyness"], spread=v.get("spread"),
                     b_strike=v.get("b_strike", "fixed"))
        pr = Pricer(VolModel(v.get("skew", 0.0), v.get("curvature", 0.0)), bt["basis"])
        ser = rolled(m, start, years, des, v["model"], pr)
        s = stats(ser, rf)
        wins = np.array([run_window(m, t0, des, v["model"], pricer=pr) - 1 for t0 in starts])
        variants.append(dict(label=v["label"], group=v["group"], cagr=s["cagr"], mdd=s["mdd"],
                             win_mean=wins.mean(), win_median=np.median(wins),
                             win_loss=(wins < -1e-12).mean()))
    variants = pd.DataFrame(variants)
    variants.to_csv(out / "results_variants.csv", index=False)

    # 7. Whole contracts: one-year windows at a fixed notional
    con = []
    for c in cfg["contracts"]:
        for N in c["notional"]:
            des = Design(p=c["p"], moneyness=bt["moneyness"], contract_btc=c["contract_btc"])
            rets, zero = [], 0
            for t0 in starts:
                VT, _, h = run_window(m, t0, des, "A", N, pricer, daily=True)
                rets.append(VT / N - 1)
                zero += h.btc_covered() < 1e-12
            rets = np.array(rets)
            con.append(dict(route=c["route"], contract_btc=c["contract_btc"] or 0.0, notional=N,
                            p=c["p"], mean=rets.mean(), median=np.median(rets),
                            zero_windows=int(zero), windows=len(starts)))
    contracts = pd.DataFrame(con)
    contracts.to_csv(out / "results_contracts.csv", index=False)

    # 8. CPPI against the option-based structure (Model A), same protection level
    cp = cfg["cppi"]
    tol, p = cp["breach_tol"], cp["p"]
    rows = []
    entries = [dict(label="Model~A, option-based", kind="A")] + [dict(kind="cppi", **v) for v in cp["variants"]]
    for e in entries:
        if e["kind"] == "A":
            r = np.array([run_window(m, t0, _design(bt, p), "A", pricer=pricer) - 1 for t0 in starts])
            ser = rolled(m, start, years, _design(bt, p), "A", pricer)
        else:
            r = np.array([cppi_window(m, t0, p, e["mult"], e["rebalance"])[0] - 1 for t0 in starts])
            ser = cppi_rolled(m, start, years, p, e["mult"], e["rebalance"])
        s = stats(ser, rf)
        below = r < p - 1 - tol
        rows.append(dict(label=e["label"], mean=r.mean(), median=np.median(r), worst=r.min(),
                         breaches=int(below.sum()), worst_shortfall=float(min(0.0, (r - (p - 1)).min())),
                         beat=(r > windows["y"].values).mean(), cagr=s["cagr"], mdd=s["mdd"]))
    cppi_hist = pd.DataFrame(rows)
    cppi_hist.to_csv(out / "results_cppi.csv", index=False)

    return dict(market=m, windows=windows, variants=variants, contracts=contracts, cppi=cppi_hist, rolled=st, robustness=robustness,
                participation=participation, sensitivity=sensitivity)
