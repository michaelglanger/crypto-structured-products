"""Figures for Section 7 (SP_bt_rolled, _drawdown, _windows, _participation).
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter


def main(out="images", results="results", data="data"):
    BLUE, ORANGE, RED, GREY = "#2F5D9E", "#D9822B", "#C0392B", "#6E6E6E"
    BLUES = ["#1B3A66", "#5B84BF", "#8EAAD6"]
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 10, "mathtext.fontset": "dejavuserif",
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.grid": True, "grid.color": "#E3E3E3",
        "grid.linewidth": 0.6, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "legend.fontsize": 9, "legend.frameon": False,
    })
    ser = pd.read_csv(f"{results}/results_rolled_series.csv", index_col=0, parse_dates=True)
    ser = ser / ser.iloc[0]
    rb = pd.read_csv(f"{data}/fred_DTB3.csv", parse_dates=["observation_date"]).set_index("observation_date")["DTB3"]
    rb = pd.to_numeric(rb, errors="coerce").reindex(ser.index).ffill().bfill() / 100
    ser["3-month T-bills"] = (1 + rb / 365).cumprod()
    STYLE = {"Spot BTC": (GREY, "--", 1.4), "3-month T-bills": ("#999999", ":", 1.4),
             "Model A 100%": (BLUES[0], "-", 2.0), "Model A 90%": (BLUE, "-", 2.0),
             "Model A 80%": (BLUES[2], "-", 2.0), "Model B 90%": (ORANGE, "-", 1.6)}


    def shade(ax):
        for y in (2018, 2022):
            ax.axvspan(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"), color="#F2D7D5", alpha=0.6, lw=0)
            ax.text(pd.Timestamp(f"{y}-07-01"), 0.02, f"{y}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8.5, color=RED)


    # 1. Rolled value paths
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    shade(ax)
    for name, (c, ls, lw) in STYLE.items():
        ax.plot(ser.index, ser[name], color=c, ls=ls, lw=lw, label=name)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("Growth of \\$1 rolled annually, January 2015 to January 2026 (log scale)")
    ax.set_ylabel("Value of \\$1 invested")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(f"{out}/SP_bt_rolled.pdf"); plt.close(fig)

    # 2. Drawdowns
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    shade(ax)
    for name in ("Spot BTC", "Model A 90%", "Model A 100%"):
        c, ls, lw = STYLE[name]
        dd = ser[name] / ser[name].cummax() - 1
        ax.plot(dd.index, dd, color=c, ls=ls, lw=lw, label=f"{name} (max {dd.min():.0%})".replace("-", "\u2212"))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Drawdown from previous peak, rolled strategies")
    ax.set_ylabel("Drawdown")
    ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(f"{out}/SP_bt_drawdown.pdf"); plt.close(fig)

    # 3. One-year windows: structure vs BTC
    w = pd.read_csv(f"{results}/results_windows.csv", parse_dates=["start"])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(1 + w["spot"], 1 + w["spot"], color=GREY, ls="--", lw=1.0, label="Spot BTC (45° line)")
    for col, c, m, lab in (("A100", BLUES[0], "s", "Model A 100%"), ("A90", BLUE, "o", "Model A 90%"), ("B90", ORANGE, "^", "Model B 90%")):
        ax.scatter(1 + w["spot"], 1 + w[col], s=16, color=c, marker=m, alpha=0.75, label=lab, edgecolor="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    fmt = FuncFormatter(lambda v, _: "0%" if abs(v - 1) < 1e-9 else f"{v - 1:+.0%}".replace("-", "\u2212"))
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.set_xticks([0.3, 0.5, 1, 2, 4, 8, 16]); ax.set_yticks([0.3, 0.5, 1, 2, 4, 8, 16])
    ax.set_xlim(0.25, 18); ax.set_ylim(0.25, 22)
    ax.set_title("One-year returns: structure against BTC, 130 windows starting monthly 2015–2025")
    ax.set_xlabel("BTC return over the window (log scale)")
    ax.set_ylabel("Structure return (log scale)")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(f"{out}/SP_bt_windows.pdf"); plt.close(fig)

    # 4. Participation at issuance over time
    pt = pd.read_csv(f"{results}/results_participation.csv", parse_dates=["start"])
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.plot(pt.start, pt.part90, color=BLUE, lw=2.0, label="Participation at 90% protection")
    ax.plot(pt.start, pt.part100, color=BLUES[0], lw=2.0, ls="-.", label="Participation at 100% protection")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Participation, $\\alpha S_0/N$")
    ax2 = ax.twinx()
    ax2.plot(pt.start, pt.y, color=ORANGE, lw=1.4, label="1-year Treasury yield (right)")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(0, 0.08); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    ax.set_ylim(0, 1.1)
    ax.set_title("Participation the premium budget bought at each issue date (at-the-money call)")
    fig.tight_layout(); fig.savefig(f"{out}/SP_bt_participation.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
