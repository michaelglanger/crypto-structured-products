"""Figure for section 6.4: which strike? (SP_strike_study.pdf)."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .style import BLUE, GREY, ORANGE, RED, apply_style


def main(out="images", results="results", **_):
    f = Path(results) / "results_strike.csv"
    if not f.exists():
        return
    apply_style()
    r = pd.read_csv(f)
    bt = r[r.source == "backtest"].sort_values("strike")
    mc = r[r.source == "gbm"].sort_values("strike")
    k = (bt.strike * 100).round().astype(int).tolist()
    pct = FuncFormatter(lambda v, _: f"{v:.0f}%".replace("-", "−"))

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax in (a, b):
        ax.set_xticks(k)
        ax.set_xticklabels([f"{x}%" for x in k])
        ax.set_xlabel("Strike (% of BTC price at issue)")
        ax.yaxis.set_major_formatter(pct)
        ax.axvspan(97, 103, color=GREY, alpha=0.12)

    a.plot(k, bt.cagr * 100, "o-", color=BLUE, label="Compounded return a year (rolled)")
    a.plot(k, bt.p_gain * 100, "s--", color=ORANGE, label="Windows with a gain")
    a.set_ylim(0, 90)
    a.legend(loc="lower left", fontsize=8.5)
    a.set_title("A. Backtest 2015–2026: more return, fewer winning years", fontsize=10)

    b.plot(k, mc.p_gain * 100, "s--", color=ORANGE, label="Chance of a gain")
    b2 = b.twinx()
    b2.grid(False)
    b2.plot(k, mc["mean"] * 100, "o-", color=BLUE, label="Expected return")
    b2.plot(k, mc.ce * 100, "^-", color=RED, label="Certainty equivalent, cautious investor")
    b2.axhline(0, color=GREY, lw=0.8)
    b2.yaxis.set_major_formatter(pct)
    b2.set_ylim(-5, 12)
    b.set_ylim(0, 60)
    b.set_ylabel("Chance of a gain")
    b2.set_ylabel("Return")
    h1, l1 = b.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.5)
    b.set_title("B. Simulation: the cautious investor prefers ATM or lower", fontsize=10)

    fig.tight_layout()
    fig.savefig(f"{out}/SP_strike_study.pdf")
    plt.close(fig)
