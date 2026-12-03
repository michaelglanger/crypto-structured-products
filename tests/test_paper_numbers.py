"""Every number the paper quotes from the model is reproduced here.
Run with `poetry run pytest` (or `python -m pytest`)."""
from math import exp

import numpy as np
import pandas as pd
import pytest

from spsim import report, scenarios as sc
from spsim.config import load_config
from spsim.engine import rolled, run_window
from spsim.metrics import stats
from spsim.pricing import Pricer, black76_call, bs_call
from spsim.simulation import b76_vec, simulate_paths, structure_returns
from spsim.structures import Design

R = lambda x, n=0: round(x, n)


# --- Chapter 4: pricing ------------------------------------------------------

def test_worked_example_call():
    assert black76_call(75_000, 90_000, 0.5, 1.0, 0.04) == pytest.approx(9_446.22, abs=0.005)


def test_black76_equals_bs_on_forward():
    S, r = 75_000, 0.04
    assert black76_call(S * exp(r), 90_000, 0.5, 1, r) == pytest.approx(bs_call(S, 90_000, 0.5, 1, r))


def test_alpha_by_protection():
    got = [(R(b, 2), R(a, 4), R(100 * part)) for _, b, a, part in sc.alpha_by_protection()]
    assert got == [(3846.15, 0.2704, 20), (8653.85, 0.6083, 46), (13461.54, 0.9463, 71),
                   (18269.23, 1.2843, 96), (23076.92, 1.6222, 122)]


def test_worked_example_payoff_and_breakeven():
    assert sc.EX.K == 75_000                                   # at the money
    assert R(sc.EX.call()) == 14_225
    assert R(sc.EX.value_a(0.9, 120_000)) == 132_584
    assert R(sc.EX.K + 10_000 / sc.EX.alpha_a(0.9)) == 85_567
    assert R(sc.EX.K + sc.EX.call() * (1 + sc.EX.y), -2) == 89_800   # crossover


def test_strike_choice():
    got = [(R(c), R(be), R(v)) for _, c, _, _, be, v in sc.strike_choice()]
    assert got == [(14_225, 85_567, 160_973), (11_598, 91_116, 168_343), (9_446, 97_017, 175_504),
                   (7_183, 105_336, 183_710), (5_108, 116_294, 188_834)]


def test_crossover():
    """Every protection level pays N(1+y) at S_T = K + c(1+y)."""
    ST = sc.EX.K + sc.EX.call() * (1 + sc.EX.y)
    for p in sc.PROTECTION:
        assert sc.EX.value_a(p, ST) == pytest.approx(104_000)


# --- Chapter 3: protection dial ---------------------------------------------

def test_protection_dial():
    got = [(R(B, 2), R(b, 2)) for _, B, b, _ in sc.protection_dial()]
    assert got == [(96153.85, 3846.15), (91346.15, 8653.85), (86538.46, 13461.54),
                   (81730.77, 18269.23), (76923.08, 23076.92)]


# --- Chapter 6: scenarios ----------------------------------------------------

def test_protection_sensitivity():
    got = [[R(v) for v in vals] for _, _, vals in sc.protection_sensitivity()]
    assert got == [[100_000, 100_000, 108_111, 120_278], [95_000, 95_000, 113_250, 140_625],
                   [90_000, 90_000, 118_389, 160_973], [85_000, 85_000, 123_528, 181_320],
                   [80_000, 80_000, 128_667, 201_668]]


def test_financing_sensitivity():
    got = [[R(v) for v in vals] for _, vals in sc.financing_sensitivity()]
    assert got == [[90_000, 90_000, 118_389, 160_973], [90_884, 90_295, 116_444, 151_123],
                   [90_446, 90_149, 115_351, 149_874], [90_000, 90_000, 114_238, 148_602]]


def test_volatility_sensitivity():
    got = [(R(c), R(a, 4), R(100 * pt), [R(v) for v in vals])
           for _, _, c, a, pt, vals in sc.volatility_sensitivity()]
    assert got == [(10_010, 1.3447, 101, [90_000, 90_000, 130_342, 190_856]),
                   (14_225, 0.9463, 71, [90_000, 90_000, 118_389, 160_973]),
                   (22_399, 0.601, 45, [90_000, 90_000, 108_030, 135_074])]


# --- Chapter 7: backtest -----------------------------------------------------

@pytest.fixture(scope="module")
def market():
    from spsim.data import load
    cfg = load_config()
    return load(cfg["data_dir"])


def test_proxy_ratio(market):
    assert R(market.ratio, 3) == 1.102


def test_floor_holds_in_every_window(market):
    starts = pd.date_range("2015-01-01", "2025-10-01", freq="MS")
    assert len(starts) == 130
    for p in (1.0, 0.9, 0.8):
        worst = min(run_window(market, t, Design(p=p), "A") for t in starts)
        assert worst >= p - 1e-12


def test_rolled_table(market):
    rf = market.frame["rb"]
    cases = {("A", 1.0): (12.2, -17.9), ("A", 0.9): (50.8, -36.6), ("A", 0.8): (74.2, -46.2),
             ("B", 1.0): (3.6, -5.2), ("B", 0.9): (46.6, -35.9)}
    for (model, p), (cagr, mdd) in cases.items():
        s = stats(rolled(market, "2015-01-01", 11, Design(p=p), model), rf)
        assert (R(100 * s["cagr"], 1), R(100 * s["mdd"], 1)) == (cagr, mdd)


def test_sensitivity_both(market):
    mm = market.with_proxy_vol(1.25)
    s = stats(rolled(mm, "2015-01-01", 11, Design(p=0.9), "A", Pricer(basis=0.05)), mm.frame["rb"])
    assert R(100 * s["cagr"], 1) == 39.3


def test_robustness(market):
    rf = market.frame["rb"]
    res = [stats(rolled(market, m, 10, Design(p=0.9), "A"), rf)
           for m in pd.date_range("2015-01-01", periods=12, freq="MS")]
    cagr = np.array([r["cagr"] for r in res])
    mdd = np.array([r["mdd"] for r in res])
    assert (R(100 * np.median(cagr)), R(100 * cagr.min()), R(100 * cagr.max())) == (44, 32, 59)
    assert (R(-100 * np.median(mdd)), R(-100 * mdd.max()), R(-100 * mdd.min())) == (51, 37, 62)
    full = np.array([stats(rolled(market, m, 10, Design(p=1.0), "A"), rf)["cagr"]
                     for m in pd.date_range("2015-01-01", periods=12, freq="MS")])
    assert (R(100 * np.median(full), 1), R(100 * full.min(), 1), R(100 * full.max(), 1)) == (8.1, 5.4, 13.5)


def test_montecarlo_quoted_numbers():
    """Numbers quoted in sec:montecarlo (needs `python -m spsim montecarlo`)."""
    cfg = load_config()
    b = pd.read_csv(f"{cfg['results_dir']}/results_mc.csv").set_index(["model", "structure"])
    g = pd.read_csv(f"{cfg['results_dir']}/results_mc_grid.csv")
    bs = lambda s, k: R(100 * b.loc[("bootstrap", s), k])
    assert bs("Model A 90%", "p_loss") == 61 and bs("Model A 90%", "q95") == 76
    assert bs("Spot BTC", "q05") == -57 and bs("Model A 90%", "p_beat_safe") == 35
    cell = lambda mu, v, s, k: R(100 * g[(g.model == "bootstrap") & (g.mu == mu) & (g.vol == v)
                                         & (g.structure == s)][k].iloc[0], 1)
    assert cell(0.0, 0.5, "Model A 100%", "mean") == 3.7
    assert cell(0.3, 0.5, "Model A 90%", "mean") == 16.1
    assert R(cell(0.3, 0.5, "Model A 90%", "p_beat_safe")) == 44
    assert (R(cell(0.15, 0.65, "Model A 90%", "mean")), R(cell(0.15, 0.5, "Model A 90%", "mean"))) == (13, 9)
    sp = b.xs("Spot BTC", level="structure")
    assert (sp.p_loss.max() - sp.p_loss.min()) < 0.015


# --- Monte Carlo -------------------------------------------------------------

def test_mc_drift_and_vol_match():
    for model in ("gbm", "bootstrap"):
        hist = np.random.default_rng(1).standard_t(4, 4000) * 0.03
        P = simulate_paths(model, 20_000, 0.15, 0.5, 7, hist=hist)
        assert P[:, -1].mean() == pytest.approx(1.15, abs=1e-9)
        assert np.log(P[:, -1]).std() == pytest.approx(0.5, abs=0.02)


def test_mc_fair_pricing():
    """With drift at the risk-free rate and realised = implied volatility, the
    note's expected value equals what the premium budget is worth at r."""
    r = 0.04
    P = simulate_paths("gbm", 200_000, exp(r) - 1, 0.5, 11)
    res = structure_returns(P, [0.9], [], 0.5, r)
    expected = 0.9 + (1 - 0.9 / 1.04) * exp(r) - 1
    se = res["Model A 90%"].std() / np.sqrt(len(P))
    assert abs(res["Model A 90%"].mean() - expected) < 3 * se


def test_b76_vec_matches_scalar():
    F = np.array([60.0, 100.0, 140.0])
    v = b76_vec(F, 100.0, 0.5, 0.75, 0.04)
    assert v == pytest.approx([black76_call(f, 100.0, 0.5, 0.75, 0.04) for f in F])


# --- Generated tables agree with the paper's formatting ----------------------

def test_pct_format():
    assert report.pct(-0.716) == "$-$71.6\\%"
    assert report.pct(13.42) == "1{,}342\\%"
    assert report.pct(0.114, sign=True) == "$+$11.4\\%"
    assert report.pct(0.0) == "0.0\\%"


def test_design_variants_quoted_numbers():
    """Numbers quoted in sec:design_variants (needs `python -m spsim backtest`)."""
    cfg = load_config()
    v = pd.read_csv(f"{cfg['results_dir']}/results_variants.csv").set_index(["group", "label"])
    g = lambda grp, lab, k: R(100 * v.loc[(grp, lab), k], 1)
    assert (g("Model A, 90\\%", "Call spread capped at 150\\% of $S_0$", "cagr"),
            g("Model A, 90\\%", "Call spread capped at 150\\% of $S_0$", "mdd")) == (20.1, -24.8)
    assert g("Model B, 100\\%", "Strike reset at each tranche", "cagr") == 4.8
    assert R(g("Model B, 100\\%", "Fixed strike, with volatility smile", "mdd")) == -5
    c = pd.read_csv(f"{cfg['results_dir']}/results_contracts.csv")
    z = lambda route, n: int(c[(c.route == route) & (c.notional == n)].zero_windows.iloc[0])
    assert (z("CME Micro, 0.1 BTC", 10000), z("IBIT, about 0.057 BTC", 10000)) == (32, 5)
    assert z("CME Micro, 0.1 BTC", 100000) == 0 and z("Bitnomial, 0.01 BTC", 10000) == 0


def test_cppi_quoted_numbers():
    """Numbers quoted in sec:cppi_comparison (needs `python -m spsim all`)."""
    cfg = load_config()
    c = pd.read_csv(f"{cfg['results_dir']}/results_cppi.csv").set_index("label")
    assert list(c.breaches) == [0, 11, 12, 39]
    assert R(100 * c.loc["CPPI, $m = 3$, daily", "worst_shortfall"]) == -3
    assert R(100 * c.loc["CPPI, $m = 5$, daily", "worst_shortfall"]) == -14
    assert (R(100 * c.mdd.iloc[1:].max()), R(100 * c.mdd.iloc[1:].min())) == (-58, -66)
    b = pd.read_csv(f"{cfg['results_dir']}/results_mc.csv").set_index(["model", "structure"])
    pb = lambda m, s: R(100 * b.loc[(m, s), "p_breach"], 1)
    assert (pb("jump", "CPPI, $m = 5$, daily"), pb("bootstrap", "CPPI, $m = 5$, daily")) == (13.5, 7.3)
    assert pb("gbm", "CPPI, $m = 5$, daily") == 0.0
    assert all(pb(m, "Model A 90%") == 0.0 for m in ("gbm", "jump", "bootstrap"))


def test_issuer_grid():
    g = sc.issuer_grid()
    part = lambda f, s, p: R(100 * g[(f, s, p)][1])
    assert (part(0, 0, 1.0), part(0.01, 0, 1.0), part(0.02, 0, 1.0)) == (20, 15, 10)
    assert (part(0, 0, 0.9), part(0.01, 0, 0.9)) == (71, 66)
    assert R(100 * 0.01 * sc.EX.N / g[(0, 0, 1.0)][0]) == 26
    assert part(0.01, 0.01, 1.0) == 20 and part(0.01, 0.01, 0.9) == 70


def test_self_built_example():
    from dataclasses import replace
    get = lambda n: {r[0]: r for r in sc.self_built(replace(sc.EX, N=n))}
    small, mid, big = get(10_000), get(50_000), get(100_000)
    # $10,000: contract size matters; a CME Micro contract cannot be bought
    assert [R(100 * small[k][6]) for k, _ in sc.ROUTES] == [68, 42, 0]
    # $50,000: CME Micro leaves about a sixth unspent; $100,000: all within 3 points of 71%
    assert [mid[k][2] for k, _ in sc.ROUTES] == [47, 8, 4]
    assert [R(100 * mid[k][6]) for k, _ in sc.ROUTES] == [70, 68, 60]
    assert R(mid["CME Micro (A.2)"][5] / 6_731, 2) == 0.15
    assert [big[k][2] for k, _ in sc.ROUTES] == [94, 16, 9]
    assert [R(100 * big[k][6]) for k, _ in sc.ROUTES] == [70, 68, 68]
    assert R(big["Bitnomial (A.4)"][7]) == 132_393
    assert R(sc.EX.bond(0.9)) == 86_538


def test_montecarlo_floor_versus_loss():
    """The floor is returned in about half of years; a loss occurs in about 61%."""
    cfg = load_config()
    b = pd.read_csv(f"{cfg['results_dir']}/results_mc.csv").set_index(["model", "structure"])
    for mdl in ("gbm", "jump", "bootstrap"):
        assert 0.48 < b.loc[(mdl, "Model A 90%"), "p_worthless"] < 0.51
        assert 0.60 < b.loc[(mdl, "Model A 90%"), "p_loss"] < 0.62


def test_backtest_text_numbers():
    cfg = load_config()
    w = pd.read_csv(f"{cfg['results_dir']}/results_windows.csv")
    assert (w.spot < 0).sum() == 35 and R(100 * w.spot.min()) == -72
    assert R(100 * w.spot[w.spot < 0].mean()) == -37 and R(100 * w.A100.median(), 1) == 2.5
    p = pd.read_csv(f"{cfg['results_dir']}/results_participation.csv")
    assert (R(100 * p.part90.min()), R(100 * p.part90.max())) == (19, 95)


from pathlib import Path as _Path
from spsim.case_study import QUOTES as _QUOTES
needs_quotes = pytest.mark.skipif(not _Path(_QUOTES).exists(), reason="IBIT quotes snapshot not included")


@needs_quotes
def test_case_study_live_quotes():
    from spsim import case_study as cs
    r = cs.build()
    assert (R(r["bond"]), R(r["budget"])) == (86_075, 13_925)
    legs = {l.strike: l for l in r["legs"]}
    assert [legs[k].contracts for k in (39, 43, 47)] == [14, 18, 23]
    assert [R(100 * legs[k].participation) for k in (39, 43, 47)] == [55, 70, 90]
    assert [R(100 * legs[k].participation_mid) for k in (39, 43, 47)] == [59, 74, 93]
    assert [R(100 * legs[k].iv) for k in (39, 43, 47)] == [52, 50, 49]
    assert [R(100 * legs[k].spread_pct) for k in (39, 43, 47)] == [6, 5, 3]
    assert R(legs[47].value_up50) == 116_873


def test_model_b_walkthrough():
    rows, cash = sc.model_b_walkthrough(path=sc.moderate_path())
    assert rows[0][4] == 70 and rows[-1][5] == 86
    assert R(rows[1][1], 2) == 294.64 and R(cash) == 527
    assert R(90_000 + cash + 0.86 * 30_000) == 116_327
    from dataclasses import replace
    exA = replace(sc.EX, N=100_000)
    assert R(exA.value_a(0.9, 105_000)) == 118_389


def test_primer_numbers():
    from spsim.figures.primer import numbers
    n = numbers()
    assert (R(n["c1"]), R(n["c2"]), R(n["net"])) == (14_225, 4_169, 10_056)
    assert R(75_000 + n["c1"]) == 89_225 and R(75_000 + n["net"]) == 85_056
    assert R(120_000 - 75_000 - n["net"]) == 34_944 and R(120_000 + n["c2"]) == 124_169
    assert (R(n["a_call"], 2), R(n["a_spread"], 2)) == (0.95, 1.34)
    assert (R(75 * n["a_call"]), R(75 * n["a_spread"])) == (71, 100)
    assert R(75_000 + n["a_spread"] * 45_000 / n["a_call"], -3) == 139_000


@needs_quotes
def test_case_study_gap_decomposition():
    """Case study vs worked example: 93% at mid -> ~100% with a 12-month expiry
    -> ~117% with the futures price set equal to spot."""
    from math import log
    from spsim import case_study as cs
    from spsim.pricing import black76_call
    S, K, budget, N = cs.SPOT, 47, 13_925, 100_000
    leg = {l.strike: l for l in cs.build()["legs"]}[47]
    part = lambda price: budget / (100 * price) * 100 * S / N
    r = log(1 + cs.YIELD)
    assert R(100 * part(leg.mid)) == 93
    assert R(100 * part(cs.bs_call(S, K, leg.iv, 1.0, r))) == 100
    assert R(100 * part(black76_call(S, K, leg.iv, 1.0, r))) == 117


@needs_quotes
def test_case_study_offsets():
    """The higher yield and lower implied volatility give back about 10 points
    (117% -> 107%): about 5 from volatility and about 4 from the budget."""
    from math import log
    from spsim import case_study as cs
    from spsim.pricing import black76_call
    S, budget, N = cs.SPOT, 13_925, 100_000
    leg = {l.strike: l for l in cs.build()["legs"]}[47]
    part = lambda b, price: b / price * S / N
    r = log(1 + cs.YIELD)
    at_iv = part(budget, black76_call(S, 47, leg.iv, 1.0, r))
    at_50 = part(budget, black76_call(S, 47, 0.5, 1.0, r))
    yield_effect = part(budget, black76_call(S, 1.2 * S, 0.5, 1.0, 0.04)) - part(13_461.54, black76_call(S, 1.2 * S, 0.5, 1.0, 0.04))
    assert R(100 * (at_iv - at_50)) == 5 and R(100 * yield_effect) == 4
    assert R(100 * at_iv) - 107 == 10


def test_model_a_whole_contracts_moderate():
    rows = {r[0]: r for r in sc.self_built(at=105_000)}
    assert R(rows["Bitnomial (A.4)"][7]) == 118_293


def test_model_b_minimum_price_rule(market):
    """Section 6.2: the rule matters in the June 2018 window (366% without it,
    34% with it); the April 2019 tranche is the one it skips."""
    import spsim.structures as st
    cfg = load_config()
    w = pd.read_csv(f"{cfg['results_dir']}/results_windows.csv").set_index("start")
    row = w.loc["2018-06-01"]
    assert (R(100 * row.B100), R(100 * row.spot)) == (34, 14)
    assert (R(100 * w.B100.mean(), 1), R(100 * w.B100.max())) == (5.1, 70)
    t0 = pd.Timestamp("2018-06-01")
    old = st.MIN_PRICE
    try:
        st.MIN_PRICE = 0.0
        assert R(100 * (run_window(market, t0, Design(p=1.0), "B") - 1)) == 366
    finally:
        st.MIN_PRICE = old
    d = market.frame
    t0, tj = pd.Timestamp("2018-06-01"), pd.Timestamp("2019-04-01")
    S0, S = d.at[t0, "S"], d.at[tj, "S"]
    c = Pricer().call(S, S0, d.at[tj, "sig"], (t0 + pd.Timedelta(days=365) - tj).days / 365, d.at[tj, "y"])
    assert R(100 * (S0 / S - 1)) == 82 and c / S0 < 1e-4
    assert R(d.at[t0 + pd.Timedelta(days=365), "S"] / S, 1) == 2.1


def test_cppi_march_2020(market):
    """11 of the 12 windows spanning 12 March 2020 breach; the only other daily
    breach is January 2015 at m = 5."""
    from spsim.cppi import cppi_window
    starts = pd.date_range("2015-01-01", "2025-10-01", freq="MS")
    def breaches(mult):
        return [t for t in starts if cppi_window(market, t, 0.9, mult, 1)[0] < 0.9 * (1 - 1e-4)]
    span = [t for t in starts if t < pd.Timestamp("2020-03-12") <= t + pd.Timedelta(days=365)]
    assert len(span) == 12
    b3, b5 = breaches(3), breaches(5)
    assert len(b3) == 11 and set(b3) <= set(span)
    assert len(b5) == 12 and set(b5) - set(span) == {pd.Timestamp("2015-01-01")}
    assert set(span) - set(b5) == {pd.Timestamp("2019-04-01")}


def test_episode_2022():
    """Section 6.2: notes issued September 2022 to April 2023."""
    from spsim.figures.episode import episode
    cfg = load_config()
    R, _ = episode(cfg["data_dir"], cfg["results_dir"])
    assert len(R) == 8 and (R.a > -0.1).all()
    rr = lambda s: round(100 * s)
    assert (rr(R.a.min()), rr(R.a.max())) == (2, 104)
    assert (rr(-R.past.max()), rr(-R.past.min())) == (39, 70)
    assert (round(100 * R.y.min(), 1), round(100 * R.y.max(), 1)) == (3.5, 5.1)
    assert (rr(R.part.iloc[0]), rr(R.part.max()), rr(R.sig.iloc[0]), rr(R.sig[R.part.idxmax()])) == (41, 68, 78, 47)
    w = pd.read_csv(f"{cfg['results_dir']}/results_windows.csv")
    assert rr(w.A90.median()) == 24


def test_strike_study():
    """Section 6.6: which strike?"""
    cfg = load_config()
    r = pd.read_csv(f"{cfg['results_dir']}/results_strike.csv")
    bt = r[r.source == "backtest"].set_index("strike")
    g = r[r.source == "gbm"].set_index("strike")
    rr = lambda x: round(100 * x)
    assert (rr(bt.at[1.0, "cagr"]), rr(bt.at[1.5, "cagr"])) == (51, 76)
    assert (rr(bt.at[1.0, "p_gain"]), rr(bt.at[1.5, "p_gain"])) == (69, 54)
    assert (rr(-bt.at[1.0, "mdd"]), rr(-bt.at[1.5, "mdd"])) == (37, 49)
    assert (round(bt.sharpe.min(), 2), round(bt.sharpe.max(), 2)) == (1.28, 1.31)
    assert round(g.at[1.0, "p_gain"] / g.at[1.5, "p_gain"]) == 2          # halves
    for src in ("gbm", "jump", "bootstrap", "gbm_mu0", "gbm_mu30", "gbm_rv35", "gbm_rv80"):
        assert r[r.source == src].set_index("strike").ce.idxmax() == 0.9    # cautious investor: lowest strike
    dear, cheap = (r[r.source == s].set_index("strike") for s in ("gbm_rv35", "gbm_rv80"))
    assert dear["mean"].idxmax() == 0.9 and dear.ce_log.idxmax() == 0.9
    assert cheap["mean"].idxmax() == 1.5 and cheap.ce_log.idxmax() == 1.5
