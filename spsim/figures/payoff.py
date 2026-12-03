"""Payoff diagrams for Section 3 (SP_payoff_vanilla, SP_payoff_spread).

Illustrative inputs: N = $1,000,000, 100% protection, r = 4%, T = 1 year,
F = K1 = $100k, K2 = $130k, sigma = 50%, Black-76 premiums, no fees.
"""
from math import erf, exp, log, sqrt
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def main(out="images", results="results", data="data"):
    # --- style (matches SP_box_calls.pdf) ---------------------------------------
    BLUE, ORANGE, RED, GREY = "#2F5D9E", "#D9822B", "#C0392B", "#6E6E6E"
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 10, "mathtext.fontset": "dejavuserif",
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.grid": True, "grid.color": "#E3E3E3",
        "grid.linewidth": 0.6, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "legend.fontsize": 9, "legend.frameon": False,
    })

    # --- inputs -----------------------------------------------------------------
    N, p, r, T, sigma = 1_000_000, 1.00, 0.04, 1.0, 0.50
    F = S0 = K1 = 100_000
    K2 = 130_000


    def ncdf(x):
        return 0.5 * (1 + erf(x / sqrt(2)))


    def black76_call(F, K, sigma, T, r):
        d1 = (log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)
        return exp(-r * T) * (F * ncdf(d1) - K * ncdf(d2))


    c1 = black76_call(F, K1, sigma, T, r)
    c2 = black76_call(F, K2, sigma, T, r)
    budget = N - p * N / (1 + r) ** T          # option budget, no fees
    a_call = budget / c1                        # BTC covered by long calls
    a_spread = budget / (c1 - c2)               # BTC covered by spreads
    cross = K1 + a_spread * (K2 - K1) / a_call  # where long calls overtake
    floor = p * N

    S = np.linspace(40_000, 220_000, 1801)
    v_call = floor + a_call * np.maximum(S - K1, 0)
    v_spread = floor + a_spread * (np.maximum(S - K1, 0) - np.maximum(S - K2, 0))
    v_hold = N * S / S0

    kfmt = FuncFormatter(lambda x, _: f"{x/1e3:.0f}k")
    mfmt = FuncFormatter(lambda x, _: f"{x/1e6:.2f}M")


    def strike_line(ax, x, label, ytop):
        ax.axvline(x, color=GREY, lw=0.8, ls=":")
        ax.text(x + 1200, ytop, label, color=GREY, fontsize=9, va="top")


    # --- Figure: vanilla call vs buy-and-hold -------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.plot(S, v_hold, color=GREY, lw=1.4, ls="--",
            label=f"Buy-and-hold BTC ({N/S0:.0f} BTC)")
    ax.plot(S, v_call, color=BLUE, lw=2.5,
            label=f"Capital-protected note, vanilla call ($\\alpha$ = {a_call:.2f} BTC)")
    ax.fill_between(S, v_hold, v_call, where=S <= S0, color=BLUE, alpha=0.10, lw=0)
    ax.set_ylim(300_000, 1_450_000)
    strike_line(ax, K1, "$K = S_0$", 1_440_000)
    ax.annotate(f"Floor $pN$ = \\${floor:,.0f}", xy=(60_000, floor), xytext=(48_000, 1_120_000),
                color=BLUE, fontsize=9, arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.text(62_000, 820_000, "Loss avoided\nby the floor", color=BLUE, fontsize=9,
            ha="center", style="italic")
    ax.annotate(f"Slope $\\alpha$ = {a_call:.2f} BTC\n(participation {a_call*S0/N:.0%})",
                xy=(185_000, floor + a_call * (185_000 - K1)), xytext=(160_000, 1_330_000),
                color=BLUE, fontsize=9, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.annotate(f"Slope {N/S0:.0f} BTC\n(full exposure)", xy=(125_000, N * 125_000 / S0),
                xytext=(128_000, 720_000), color=GREY, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8))
    ax.set_title(f"Vanilla call: floor plus upside (\\${N:,.0f} note, {p:.0%} protection)")
    ax.set_xlabel("BTC price at maturity, $S_T$ (USD)")
    ax.set_ylabel("Value at maturity (USD)")
    ax.xaxis.set_major_formatter(kfmt)
    ax.yaxis.set_major_formatter(mfmt)
    ax.set_xlim(S[0], S[-1])
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_payoff_vanilla.pdf")
    plt.close(fig)

    # --- Figure: vanilla call vs call spread, same budget -----------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.plot(S, v_call, color=BLUE, lw=2.5,
            label=f"Long calls ($\\alpha$ = {a_call:.2f} BTC)")
    ax.plot(S, v_spread, color=ORANGE, lw=2.5,
            label=f"Call spreads ($\\alpha$ = {a_spread:.2f} BTC)")
    ax.fill_between(S, v_call, v_spread, where=(S >= K1) & (S <= cross),
                    color=ORANGE, alpha=0.13, lw=0)
    ax.fill_between(S, v_spread, v_call, where=S >= cross, color=BLUE, alpha=0.13, lw=0)
    ax.set_ylim(950_000, 1_250_000)
    strike_line(ax, K1, "$K_1$", 1_245_000)
    strike_line(ax, K2, "$K_2$", 1_245_000)
    cap = floor + a_spread * (K2 - K1)
    ax.plot([cross], [cap], "s", color="black", ms=5, zorder=5)
    ax.annotate(f"Crossover {cross/1e3:.0f}k", xy=(cross, cap), xytext=(cross + 6_000, cap - 45_000),
                fontsize=9, arrowprops=dict(arrowstyle="-", color="black", lw=0.7))
    ax.annotate(f"Cap $pN + \\alpha(K_2-K_1)$ = \\${cap:,.0f}", xy=(147_000, cap),
                xytext=(102_000, 1_205_000), color=ORANGE, fontsize=9, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    ax.text(60_000, floor + 8_000, f"Floor $pN$ = \\${floor:,.0f}", fontsize=9)
    ax.annotate("Spread pays more\nin moderate rallies", xy=(124_000, 1_080_000),
                xytext=(136_000, 1_000_000), color=ORANGE, fontsize=9, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    ax.annotate("Long call pays more\nin strong rallies", xy=(200_000, 1_160_000),
                xytext=(183_000, 1_060_000), color=BLUE, fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.set_title(f"Same option budget (\\${budget:,.0f}): vanilla call vs. call spread")
    ax.set_xlabel("BTC price at maturity, $S_T$ (USD)")
    ax.set_ylabel("Value at maturity (USD)")
    ax.xaxis.set_major_formatter(kfmt)
    ax.yaxis.set_major_formatter(mfmt)
    ax.set_xlim(S[0], S[-1])
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_payoff_spread.pdf")
    plt.close(fig)

    print(f"c1={c1:,.0f} c2={c2:,.0f} budget={budget:,.0f} a_call={a_call:.3f} "
          f"a_spread={a_spread:.3f} cap={cap:,.0f} cross={cross:,.0f}")


if __name__ == "__main__":
    main()
