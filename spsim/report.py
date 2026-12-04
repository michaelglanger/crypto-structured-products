"""LaTeX tables for the paper. Each table is written as a bare tabular to
tables/<label>.tex and included by the chapter with \\input, so the caption,
label and notes stay in the chapter text."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import scenarios as sc

# --- number formats ---------------------------------------------------------


def num(x, dp=0):
    """12345.678 -> 12{,}346 (dp=0) or 12{,}345.68 (dp=2)."""
    return f"{x:,.{dp}f}".replace(",", "{,}")


def pct(x, dp=1, sign=False, big=3.0):
    """Percent in the paper's style: a true minus sign (math) before text-font
    digits, so negatives match positives; large values
    (>= big, i.e. 300%) without decimals and with a thousands separator."""
    v = 100 * x
    if abs(x) >= big:
        s = num(v, 0) + r"\%"
    else:
        s = f"{abs(v):.{dp}f}\\%"
        if round(v, dp) == 0:
            return f"{0:.{dp}f}\\%"
        if v < 0:
            return f"$-${s}"
        if sign:
            return f"$+${s}"
        return s
    return f"$-${s}" if v < 0 else s


def plevel(p):
    return f"{round(100 * p)}\\%"


ZEBRA_MIN_ROWS = 7   # tables with more data rows than this threshold minus one get stripes


def _is_data(line):
    """A body line is a data row unless it is a group label, spacing or a rule."""
    t = line.strip()
    return t.endswith("\\\\") and not t.startswith(("\\multicolumn", "\\addlinespace", "\\midrule", "\\cmidrule"))


def stripe(lines):
    """Shade every other data row (restarting after each group label) when the
    table is long; return (lines, long?)."""
    if sum(_is_data(l) for l in lines) < ZEBRA_MIN_ROWS:
        return lines, False
    out, k = [], 0
    for l in lines:
        if _is_data(l):
            out.append(l.replace(l.lstrip(), "\\zebrarow " + l.lstrip(), 1) if k % 2 else l)
            k += 1
        else:
            out.append(l)
            k = 0
    return out, True


def tabular(spec, header, rows, rules=None):
    body, long = stripe([f"  {' & '.join(r)} \\\\" for r in rows])
    out = (["\\zebrastretch"] if long else []) + [f"\\begin{{tabular}}{{{spec}}}", "  \\toprule"]
    out += [f"  {h}" for h in header]
    out.append("  \\midrule")
    out += body
    out.append("  \\bottomrule")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


# --- Chapters 3 and 4 -------------------------------------------------------


def t_protection_dial():
    """Protection level -> safe leg, budget, BTC covered and participation."""
    ab = {p: (a, part) for p, _, a, part in sc.alpha_by_protection()}
    rows = [(plevel(p), num(B), num(b), pct(s, 2), f"{ab[p][0]:.3f}", pct(ab[p][1], 0))
            for p, B, b, s in sc.protection_dial()]
    return tabular("@{}lrrrrr@{}", [
        r"Protection & Safe leg & Premium budget & Budget & BTC covered & Participation \\",
        r"level $p$  & $B$ (USD) & $N - B$ (USD) & (\% of $N$) & $\alpha$ & $\alpha S_0/N$ \\"], rows)


def t_scenarios():
    """All structures across the four BTC scenarios (value of the worked-example note at maturity)."""
    ex = sc.EX
    head = ["& & " + " & ".join(f"{name}" for name, _ in ex.scenarios) + r" \\",
            "Structure & $\\alpha$ (BTC) & " + " & ".join(f"\\${num(st)}" for _, st in ex.scenarios) + r" \\"]
    rows = [(f"Model~A, {plevel(p)}", f"{a:.3f}", *[num(v) for v in vals]) for p, a, vals in sc.protection_sensitivity()]
    rows.append(("Spot BTC", f"{ex.N / ex.S0:.3f}", *[num(ex.N * st / ex.S0) for _, st in ex.scenarios]))
    rows.append(("Safe asset only", "--", *[num(ex.N * (1 + ex.y)) for _ in ex.scenarios]))
    return tabular("@{}lrrrrr@{}", head, rows)


def t_alpha_by_protection():
    rows = [(plevel(p), num(b, 2), f"{a:.3f}", pct(part, 0)) for p, b, a, part in sc.alpha_by_protection()]
    return tabular("@{}lrrr@{}", [
        r"Protection & Premium budget & $\alpha$ & Participation \\",
        r"level $p$  & $\Pi$ (USD)    & (BTC)    & $\alpha S_0/N$ \\"], rows)


def t_strike_choice():
    rows = [(num(K), num(c), f"{a:.3f}", pct(part, 0), num(be), num(v))
            for K, c, a, part, be, v in sc.strike_choice()]
    return tabular("@{}rrrrrr@{}", [
        r"Strike & Call price & $\alpha$ & Participation & Breakeven & Payoff at \\",
        r"$K$ (USD) & $c$ (USD) & (BTC) & $\alpha S_0/N$ & BTC price (USD) & \$150{,}000 (USD) \\"], rows)


# --- Chapter 6 --------------------------------------------------------------


def t_static_scenarios():
    N = sc.EX.N
    rows = [(name, num(a), pct(a / N - 1, sign=True), num(s), pct(s / N - 1, sign=True),
             num(f), pct(f / N - 1, sign=True)) for name, _, a, s, f in sc.static_scenarios()]
    return tabular("@{}lrrrrrr@{}", [
        r"& \multicolumn{2}{c}{Model~A, 90\%} & \multicolumn{2}{c}{Spot BTC}",
        r"& \multicolumn{2}{c}{Safe asset only} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"Scenario & USD & Return & USD & Return & USD & Return \\"], rows)


def t_protection_sensitivity():
    rows = [(plevel(p), f"{a:.3f}", *[num(v) for v in vals]) for p, a, vals in sc.protection_sensitivity()]
    return tabular("@{}lrrrrr@{}", [
        r"Protection & $\alpha$ & Stress & Unfavourable & Moderate & Optimistic \\",
        r"level $p$  & (BTC)    &        &              &          &            \\"], rows)


def t_financing_sensitivity():
    rows = [(label, *[num(v) for v in vals]) for label, vals in sc.financing_sensitivity()]
    return tabular("@{}lrrrr@{}", [r"Structure & Stress & Unfavourable & Moderate & Optimistic \\"], rows)


def t_volatility_sensitivity():
    rows = [(f"{plevel(s)} ({lab})", num(c), f"{a:.3f}", pct(part, 0), *[num(v) for v in vals])
            for s, lab, c, a, part, vals in sc.volatility_sensitivity()]
    return tabular("@{}lrrrrrrr@{}", [
        r"Implied & Call price & $\alpha$ & Participation",
        r"& \multicolumn{4}{c}{Value at maturity (USD)} \\",
        r"\cmidrule(l){5-8}",
        r"volatility & (USD) & (BTC) & $\alpha S_0/N$",
        r"& Stress & Unfav. & Moderate & Optimistic \\"], rows)


def t_issuer_grid():
    """Participation by upfront fee (rows) and issuer funding spread (columns),
    one panel per protection level, highest protection last."""
    g = sc.issuer_grid()
    fees = sorted({k[0] for k in g}); spreads = sorted({k[1] for k in g}); ps = sorted({k[2] for k in g})
    ncol = 1 + len(spreads)
    sp_label = lambda s: "None" if s == 0 else f"+{100 * s:g}\\%"
    head = ["& " + f"\\multicolumn{{{len(spreads)}}}{{c}}{{Issuer pays above the Treasury yield}}" + r" \\",
            f"\\cmidrule(l){{2-{ncol}}}",
            "Upfront fee & " + " & ".join(sp_label(s) for s in spreads) + r" \\"]
    rows = []
    for n, p in enumerate(ps):
        rows.append([("\\addlinespace" if n else "") + f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{Panel {chr(65 + n)}: {plevel(p)} protection}}}}"])
        for f in fees:
            cells = ["None" if f == 0 else f"{100 * f:g}\\%"]
            for s in spreads:
                _, part = g[(f, s, p)]
                c = pct(part, 0) if part is not None else "--"
                cells.append(f"\\textbf{{{c}}}" if f == 0 and s == 0 else c)
            rows.append(cells)
    col = r">{\raggedleft\arraybackslash}p{1.7cm}"
    return tabular("@{}l" + col * len(spreads) + "@{}", head, rows)


def t_self_built(notionals=(50_000, 100_000)):
    """Self-built Model A at 90% with whole contracts, by route and notional."""
    from dataclasses import replace
    exs = [replace(sc.EX, N=n) for n in notionals]
    built = [{r[0]: r for r in sc.self_built(ex)} for ex in exs]
    head = ["& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\${num(n)}}}" for n in notionals) + r" \\",
            "".join(f"\\cmidrule({'lr' if i < len(notionals) - 1 else 'l'}){{{2 + 3 * i}-{4 + 3 * i}}}"
                    for i in range(len(notionals))),
            "Route & " + " & ".join(["Contracts & Unspent (USD) & Participation"] * len(notionals)) + r" \\"]
    rows = []
    for name, _ in sc.ROUTES:
        cells = [name]
        for b in built:
            _, _, n, _, _, unspent, part, _ = b[name]
            cells += [str(n), num(unspent), pct(part, 0)]
        rows.append(cells)
    cells = ["Fractional (issued note)"]
    for ex in exs:
        cells += ["--", "0", pct(ex.alpha_a(0.9) * ex.S0 / ex.N, 0)]
    rows.append(cells)
    return tabular("@{}l" + "rrr" * len(notionals) + "@{}", head, rows)


def case_study_quotes():
    from . import case_study as cs
    return cs.QUOTES


def t_case_study():
    from . import case_study as cs
    r = cs.build()
    rows = [(f"{l.strike:.0f}", pct(l.moneyness, 0), f"{l.ask:.2f}", pct(l.spread_pct, 1), pct(l.iv, 0),
             str(l.contracts), num(l.unspent), pct(l.participation, 0), pct(l.participation_mid, 0),
             num(l.value_up50)) for l in r["legs"]]
    return tabular("@{}rrrrrrrrrr@{}", [
        r"\multicolumn{2}{c}{Strike} & Ask & Bid-ask & Implied & Contracts & Unspent"
        r" & \multicolumn{2}{c}{Participation} & Value if IBIT \\",
        r"\cmidrule(r){1-2}\cmidrule(lr){8-9}",
        r"USD & \% of spot & (USD) & spread & volatility & & (USD) & Built & At mid & rises 50\% \\"], rows)


def t_model_b_walk():
    path = sc.moderate_path()
    rows, _ = sc.model_b_walkthrough(path=path)
    out = []
    for j, reward, avail, price, n, total in rows:
        out.append(("Issue" if j == 0 else str(j), num(path[j]), "--" if j == 0 else num(reward),
                    num(avail), "--" if price is None else num(price, 2),
                    "kept as cash" if price is None else str(n), str(total)))
    return tabular("@{}lrrrrrr@{}", [
        r"Month & BTC price & Reward & Cash to spend & Price per & Contracts & Total \\",
        r"& (USD) & (USD) & (USD) & contract (USD) & bought & contracts \\"], out)


# --- Chapter 7 --------------------------------------------------------------

BT_COLS = ["spot", "A100", "A90", "A80", "B100", "B90"]


def window_summary(w: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for c in BT_COLS:
        r = w[c]
        out[c] = dict(mean=r.mean(), median=r.median(), worst=r.min(), best=r.max(),
                      loss=(r < -1e-12).mean(), beat=(r > w["y"]).mean())
    return pd.DataFrame(out)


def t_bt_windows(w):
    s = window_summary(w)
    labels = [("Mean return", "mean"), ("Median return", "median"), ("Worst window", "worst"),
              ("Best window", "best"), ("Windows with a loss", "loss"),
              ("Windows beating the one-year yield", "beat")]
    rows = [(lab, *[pct(s.at[k, c]) for c in BT_COLS]) for lab, k in labels]
    return tabular("@{}lrrrrrr@{}", [
        r"& Spot BTC & \multicolumn{3}{c}{Model~A} & \multicolumn{2}{c}{Model~B} \\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
        r"& & 100\% & 90\% & 80\% & 100\% & 90\% \\"], rows)


def t_bt_drawdowns(w, dates):
    w = w.assign(start=pd.to_datetime(w["start"])).set_index("start")
    rows = []
    for dt in dates:
        r = w.loc[pd.Timestamp(dt)]
        lab = f"{pd.Timestamp(dt).day} {pd.Timestamp(dt):%B %Y}"
        rows.append((lab, *[pct(r[c]) for c in ("spot", "A100", "A90", "A80", "B90")]))
    return tabular("@{}lrrrrr@{}", [
        r"Window start & Spot BTC & Model~A 100\% & Model~A 90\% & Model~A 80\%",
        r"& Model~B 90\% \\"], rows)


def t_bt_rolled(st: pd.DataFrame):
    rows = []
    for name, r in st.iterrows():
        tb = name == "3-month T-bills"
        rows.append((name.replace("Model A", "Model~A").replace("Model B", "Model~B").replace("%", r"\%"),
                     pct(r.cagr), pct(r.mdd), pct(r.vol),
                     "--" if tb else f"{r.sharpe:.2f}", "--" if tb else f"{r.sortino:.2f}",
                     f"{r.final:.1f}"))
    return tabular("@{}lrrrrrr@{}", [
        r"Strategy & CAGR & Max.\ drawdown & Volatility & Sharpe & Sortino",
        r"& Value of \$1 \\"], rows)


def t_bt_sensitivity(sens: pd.DataFrame):
    sens = sens.copy()
    cols = list(dict.fromkeys(sens.index.get_level_values(1)))
    rows = []
    for label in dict.fromkeys(sens.index.get_level_values(0)):
        rows.append((label, *[f"{pct(sens.loc[(label, c), 'cagr'])} / {pct(sens.loc[(label, c), 'mdd'])}"
                              for c in cols]))
    head = " & ".join(["Assumption"] + [c.replace("Model A", "Model~A").replace("%", r"\%") for c in cols])
    return tabular("@{}l" + "r" * len(cols) + "@{}", [head + r" \\"], rows)


def t_bt_variants(v: pd.DataFrame):
    rows, out = [], []
    for g, grp in v.groupby("group", sort=False):
        out.append(f"  \\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{g}}}}} \\\\")
        for _, r in grp.iterrows():
            out.append("  " + " & ".join([f"\\quad {r.label}", pct(r.cagr), pct(r.mdd), pct(r.win_mean),
                                         pct(r.win_median), pct(r.win_loss)]) + " \\\\")
    head = [r"& \multicolumn{2}{c}{Rolled, 2015--2026} & \multicolumn{3}{c}{130 one-year windows} \\",
            r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
            r"Design & CAGR & Max.\ drawdown & Mean & Median & Windows with a loss \\"]
    out, long = stripe(out)
    return "\n".join((["\\zebrastretch"] if long else []) + ["\\begin{tabular}{@{}lrrrrr@{}}", "  \\toprule"]
                     + [f"  {h}" for h in head] + ["  \\midrule"] + out + ["  \\bottomrule", "\\end{tabular}"]) + "\n"


def t_bt_contracts(c: pd.DataFrame):
    notionals = sorted(c.notional.unique())
    head = ["& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\${num(n)}}}" for n in notionals) + r" \\",
            "".join(f"\\cmidrule({'lr' if i < len(notionals) - 1 else 'l'}){{{2 + 3 * i}-{4 + 3 * i}}}"
                    for i in range(len(notionals))),
            "Route & " + " & ".join(["Mean & Median & No contract"] * len(notionals)) + r" \\"]
    rows = []
    for route, g in c.groupby("route", sort=False):
        cells = [route]
        for n in notionals:
            r = g[g.notional == n].iloc[0]
            cells += [pct(r["mean"]), pct(r["median"]), f"{int(r.zero_windows)}"]
        rows.append(cells)
    return tabular("@{}l" + "rrr" * len(notionals) + "@{}", head, rows)


def t_cppi_hist(c: pd.DataFrame):
    rows = [(r.label, pct(r["mean"]), pct(r["median"]), pct(r.worst), str(int(r.breaches)),
             pct(r.cagr), pct(r.mdd)) for _, r in c.iterrows()]
    return tabular("@{}lrrrrrr@{}", [
        r"& \multicolumn{4}{c}{130 one-year windows} & \multicolumn{2}{c}{Rolled, 2015--2026} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-7}",
        r"Strategy & Mean & Median & Worst & Below floor & CAGR & Max.\ drawdown \\"], rows)


def t_cppi_mc(base: pd.DataFrame, labels):
    models = list(dict.fromkeys(base.model))
    head1 = "& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{MODEL_NAMES[m]}}}" for m in models) + r" \\"
    rule = "".join(f"\\cmidrule({'lr' if i < len(models) - 1 else 'l'}){{{2 + 3 * i}-{4 + 3 * i}}}"
                   for i in range(len(models)))
    head2 = "& " + " & ".join(["Mean & 1st pct. & P(breach)"] * len(models)) + r" \\"
    rows = []
    for s in labels:
        cells = [_tex_name(s) if s.startswith("Model") else s]
        for m in models:
            r = base[(base.model == m) & (base.structure == s)].iloc[0]
            cells += [pct(r["mean"]), pct(r.q01), pct(r.p_breach)]
        rows.append(cells)
    return tabular("@{}l" + "rrr" * len(models) + "@{}", [head1, rule, head2], rows)


def robustness_summary(rob: pd.DataFrame) -> pd.DataFrame:
    """Median and range of CAGR and drawdown across start months (in the text)."""
    g = rob.groupby("name")
    return pd.DataFrame({"cagr_med": g.cagr.median(), "cagr_min": g.cagr.min(), "cagr_max": g.cagr.max(),
                         "mdd_med": g.mdd.median(), "mdd_min": g.mdd.min(), "mdd_max": g.mdd.max()})


def t_data_sources(data_dir):
    from .data import FILES, load
    d = Path(data_dir)
    m = load(data_dir)
    btc = pd.read_csv(d / FILES["btc"], parse_dates=["date"])
    dvol = pd.read_csv(d / FILES["dvol"], parse_dates=["date"])

    def fred(sid):
        f = pd.read_csv(d / FILES[sid], parse_dates=["observation_date"])
        f = f[pd.to_numeric(f[sid], errors="coerce").notna()].observation_date
        return f[(f >= btc.date.min()) & (f <= btc.date.max())]   # the period used
    span = lambda s: f"{s.min():%b %Y}--{s.max():%b %Y}"
    rows = [  # observations in the period used, before filling gaps
        ("BTC/USD daily close", "Bitstamp", span(btc.date), num(len(btc)),
         "Underlying price; realised volatility"),
        ("1-year Treasury yield (DGS1)", "FRED", span(fred("DGS1")), num(len(fred("DGS1"))),
         "Model~A safe leg; option rate $r_f$"),
        ("3-month bill rate (DTB3)", "FRED", span(fred("DTB3")), num(len(fred("DTB3"))),
         "Model~B reward rate; risk-free rate for ratios"),
        ("BTC implied volatility (DVOL)", "Deribit", span(dvol.date), num(len(dvol)),
         f"Implied volatility; proxy ratio {m.ratio:.3f}"),
    ]
    t = tabular(r"@{}>{\raggedright\arraybackslash}p{3.6cm}l"
                r"lr>{\raggedright\arraybackslash}X@{}", [r"Series & Source & Period & Obs. & Use \\"], rows)
    return t.replace("\\begin{tabular}", "\\begin{tabularx}{\\textwidth}").replace("\\end{tabular}", "\\end{tabularx}")


# --- writer -----------------------------------------------------------------


def write_static(tables_dir):
    out = Path(tables_dir)
    for name, f in [("protection-dial", t_protection_dial),
                    ("strike-choice", t_strike_choice), ("scenarios", t_scenarios),
                    ("financing-sensitivity", t_financing_sensitivity),
                    ("volatility-sensitivity", t_volatility_sensitivity),
                    ("issuer-grid", t_issuer_grid), ("self-built", t_self_built),
                    ("case-study", t_case_study), ("model-b-walk", t_model_b_walk)]:
        if name == "case-study" and not Path(case_study_quotes()).exists():
            print(f"  skipping case-study table: {case_study_quotes()} not found")
            continue
        (out / f"{name}.tex").write_text(HEADER + f())


def write_backtest(tables_dir, results_dir, drawdown_dates, data_dir="data"):
    out, res = Path(tables_dir), Path(results_dir)
    (out / "data-sources.tex").write_text(HEADER + t_data_sources(data_dir))
    w = pd.read_csv(res / "results_windows.csv")
    st = pd.read_csv(res / "results_rolled.csv", index_col=0)
    sens = pd.read_csv(res / "results_sensitivity.csv", index_col=[0, 1])
    (out / "bt-windows.tex").write_text(HEADER + t_bt_windows(w))
    (out / "bt-drawdowns.tex").write_text(HEADER + t_bt_drawdowns(w, drawdown_dates))
    (out / "bt-rolled.tex").write_text(HEADER + t_bt_rolled(st))
    (out / "bt-sensitivity.tex").write_text(HEADER + t_bt_sensitivity(sens))
    (out / "cppi-hist.tex").write_text(HEADER + t_cppi_hist(pd.read_csv(res / "results_cppi.csv")))
    (out / "bt-variants.tex").write_text(HEADER + t_bt_variants(pd.read_csv(res / "results_variants.csv")))
    (out / "bt-contracts.tex").write_text(HEADER + t_bt_contracts(pd.read_csv(res / "results_contracts.csv")))


HEADER = "% Generated by spsim (python -m spsim tables). Do not edit by hand.\n"


# --- Chapter 7, Monte Carlo -------------------------------------------------

MODEL_NAMES = {"gbm": "GBM", "jump": "Jump-diffusion", "bootstrap": "Bootstrap"}


def _tex_name(n):
    return n.replace("Model A", "Model~A").replace("Model B", "Model~B").replace("%", r"\%")


def t_mc_outcomes(base, model="bootstrap"):
    b = base[(base.model == model) & ~base.structure.str.startswith("CPPI")]
    rows = [(_tex_name(r.structure), pct(r["mean"]), pct(r.q05), pct(r["median"]), pct(r.q95),
             pct(r.p_loss), pct(r.p_beat_safe)) for _, r in b.iterrows()]
    return tabular("@{}lrrrrrr@{}", [
        r"& Mean & 5th & Median & 95th & Probability & Probability of \\",
        r"& return & percentile & & percentile & of a loss & beating the safe asset \\"], rows)


def t_mc_models(base, structures=("Spot BTC", "Model A 100%", "Model A 90%", "Model B 90%")):
    models = list(dict.fromkeys(base.model))
    head1 = "& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{MODEL_NAMES[m]}}}" for m in models) + r" \\"
    rule = "".join(f"\\cmidrule({'lr' if i < len(models) - 1 else 'l'}){{{2 + 3 * i}-{4 + 3 * i}}}"
                   for i in range(len(models)))
    head2 = "& " + " & ".join(["Median & P(loss) & P(beat)"] * len(models)) + r" \\"
    rows = []
    for s in structures:
        cells = [_tex_name(s)]
        for m in models:
            r = base[(base.model == m) & (base.structure == s)].iloc[0]
            cells += [pct(r["median"]), pct(r.p_loss), pct(r.p_beat_safe)]
        rows.append(cells)
    return tabular("@{}l" + "rrr" * len(models) + "@{}", [head1, rule, head2], rows)


def t_mc_grid(grid, model="bootstrap", structures=("Spot BTC", "Model A 100%", "Model A 90%")):
    g = grid[grid.model == model]
    vols = sorted(g.vol.unique())
    head = ["& & " + " & ".join(f"Realised {plevel(v)}" for v in vols) + r" \\"]
    rows = []
    for mu in sorted(g.mu.unique()):
        for i, s in enumerate(structures):
            cells = [f"$\\mu = {round(100 * mu)}\\%$" if i == 0 else "", _tex_name(s)]
            for v in vols:
                r = g[(g.mu == mu) & (g.vol == v) & (g.structure == s)].iloc[0]
                cells.append(f"{pct(r['mean'])} / {pct(r.p_beat_safe, 0)}")
            rows.append(cells)
    return tabular("@{}ll" + "r" * len(vols) + "@{}", head, rows)


def write_montecarlo(tables_dir, results_dir):
    out, res = Path(tables_dir), Path(results_dir)
    base = pd.read_csv(res / "results_mc.csv")
    grid = pd.read_csv(res / "results_mc_grid.csv")
    (out / "mc-outcomes.tex").write_text(HEADER + t_mc_outcomes(base))
    (out / "mc-models.tex").write_text(HEADER + t_mc_models(base))
    (out / "mc-grid.tex").write_text(HEADER + t_mc_grid(grid))
    labels = ["Model A 90%"] + [s for s in dict.fromkeys(base.structure) if s.startswith("CPPI")]
    (out / "cppi-mc.tex").write_text(HEADER + t_cppi_mc(base, labels))
