"""Figure for section 6.2: notes issued after the 2022 fall (SP_bt_2022.pdf)."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from ..data import load
from ..pricing import Pricer
from .style import BLUE, GREY, ORANGE, RED, apply_style

FIRST, LAST = "2022-09-01", "2023-04-01"   # issue months shown
P = 0.9                                     # protection level


def episode(data="data", results="results"):
    """One row per issue month: participation and implied vol at issue,
    one-year returns of BTC and of Model A at 90% protection."""
    d = load(data).frame
    w = pd.read_csv(f"{results}/results_windows.csv").set_index("start")
    pr, rows = Pricer(), []
    for t in pd.date_range(FIRST, LAST, freq="MS"):
        S, y, sig = d.at[t, "S"], d.at[t, "y"], d.at[t, "sig"]
        rows.append(dict(t=t, past=S / d["S"].asof(t - pd.Timedelta(days=365)) - 1, y=y, sig=sig,
                         part=(1 - P / (1 + y)) / pr.call(S, S, sig, 1.0, y) * S,
                         btc=w.at[str(t.date()), "spot"], a=w.at[str(t.date()), "A90"]))
    return pd.DataFrame(rows), d


def main(out="images", results="results", data="data", **_):
    apply_style()
    R, d = episode(data, results)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.15, 1]))

    p = d.loc["2021-06-01":"2024-05-01"]
    ax.plot(p.index, p.S / 1e3, color=BLUE, lw=1.3, label="BTC price")
    ax.axvspan(R.t.iloc[0], R.t.iloc[-1], color=ORANGE, alpha=0.15)
    ax.text(R.t.iloc[0] + pd.Timedelta(days=5), 45, "Notes issued\nSep 2022–Apr 2023", fontsize=8.5,
            color="#8a4a10", va="top")
    ax.set_ylabel("BTC price (USD thousands)"); ax.set_ylim(0, 72)
    a2 = ax.twinx()
    a2.plot(p.index, p.y * 100, color=GREY, lw=1.2, ls="--", label="1-year Treasury yield")
    a2.set_ylabel("Yield (%)"); a2.set_ylim(0, 6); a2.grid(False)
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
    ax.set_title("A. BTC fell as rates rose; notes were issued near the low", fontsize=10)

    x = range(len(R))
    bx.bar([i - 0.2 for i in x], R.btc * 100, 0.4, color=BLUE, alpha=0.35, label="BTC")
    bx.bar([i + 0.2 for i in x], R.a * 100, 0.4, color=BLUE, label="Structure, 90% protection")
    bx.axhline(-10, color=RED, lw=1, ls=":")
    bx.text(7.45, -14, "Floor −10%", color=RED, fontsize=8, ha="right", va="top")
    bx.set_xticks(list(x))
    bx.set_xticklabels([f"{t:%b}\n{pt:.0%}\n{sg:.0%}" for t, pt, sg in zip(R.t, R.part, R.sig)], fontsize=8.5)
    bx.set_ylim(-25, 180)
    bx.text(-0.06, -0.115, "Participation", transform=bx.transAxes, ha="right", fontsize=8.5)
    bx.text(-0.06, -0.175, "Implied vol.", transform=bx.transAxes, ha="right", fontsize=8.5)
    bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if v else "0%"))
    bx.set_ylabel("Return over one year"); bx.legend(loc="upper left", fontsize=8.5)
    bx.set_title("B. One-year return of each note, by issue month", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/SP_bt_2022.pdf")
    plt.close(fig)
