"""Options-primer figures (Box 1): long call versus bull call spread.

  SP_primer_payoff.pdf  profit or loss at expiry per 1 BTC (fig:box-calls)
  SP_primer_note.pdf    value of a $100,000 note at 90% protection when the same
                        budget buys calls or spreads (fig:primer-note)

Box 1 inputs: F = $75,000, K1 = $75,000 (at the money), K2 = $120,000, sigma = 50%,
r = 4%, T = 1 year, Black-76, no fees.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from ..scenarios import EX
from .style import BLUE, GREY, ORANGE, RED, apply_style, kfmt

K1, K2, N, P = 75_000, 120_000, 100_000, 0.9


def numbers():
    c1, c2 = EX.call(K1), EX.call(K2)
    budget = N - P * N / (1 + EX.y)
    return dict(c1=c1, c2=c2, net=c1 - c2, budget=budget,
                a_call=budget / c1, a_spread=budget / (c1 - c2))


def main(out="images", **_):
    apply_style()
    n = numbers()
    S = np.linspace(50_000, 170_000, 1201)

    # 1. Profit or loss per 1 BTC
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    call = np.maximum(S - K1, 0) - n["c1"]
    spread = np.minimum(np.maximum(S - K1, 0), K2 - K1) - n["net"]
    for ax, y, colour, title in ((axes[0], call, BLUE, "A. Long call"),
                                 (axes[1], spread, ORANGE, "B. Bull call spread")):
        ax.axhline(0, color="#444444", lw=0.8)
        ax.fill_between(S, y, 0, where=y < 0, color=RED, alpha=0.12, lw=0)
        ax.fill_between(S, y, 0, where=y > 0, color=colour, alpha=0.12, lw=0)
        ax.plot(S, y, color=colour, lw=2.2)
        ax.axvline(K1, color=GREY, lw=0.8, ls=":")
        ax.text(K1 + 1_000, 46_000, "$K_1$", fontsize=8.5, color=GREY)
        ax.set_title(title)
        ax.set_xlabel("BTC futures price at expiry (USD)")
        ax.xaxis.set_major_formatter(kfmt)
        ax.yaxis.set_major_formatter(kfmt)
        ax.set_xlim(S[0], S[-1])
    axes[1].axvline(K2, color=GREY, lw=0.8, ls=":")
    axes[1].text(K2 + 1_000, 46_000, "$K_2$", fontsize=8.5, color=GREY)
    axes[0].text(52_000, -n["c1"] - 4_500, f"Premium \\${n['c1']:,.0f}", fontsize=8.5, color=RED)
    axes[1].text(52_000, -n["net"] - 4_500, f"Net premium \\${n['net']:,.0f}", fontsize=8.5, color=RED)
    axes[1].text(K2 + 3_000, K2 - K1 - n["net"] + 2_500, f"Capped at \\${K2 - K1 - n['net']:,.0f}",
                 fontsize=8.5, color=ORANGE)
    axes[0].set_ylabel("Profit or loss per 1 BTC (USD)")
    axes[0].set_ylim(-24_000, 55_000)
    fig.tight_layout()
    fig.savefig(f"{out}/SP_primer_payoff.pdf")
    plt.close(fig)

    # 2. The same budget inside a $100,000 note at 90% protection
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    v_call = P * N + n["a_call"] * np.maximum(S - K1, 0)
    v_spread = P * N + n["a_spread"] * np.minimum(np.maximum(S - K1, 0), K2 - K1)
    ax.plot(S, N * S / EX.S0, color=GREY, ls="--", lw=1.4, label="Spot BTC")
    ax.plot(S, v_call, color=BLUE, lw=2.2,
            label=f"Note with calls ({n['a_call']:.2f} BTC, participation {n['a_call'] * EX.S0 / N:.0%})")
    ax.plot(S, v_spread, color=ORANGE, lw=2.2,
            label=f"Note with spreads ({n['a_spread']:.2f} BTC, participation {n['a_spread'] * EX.S0 / N:.0%})")
    cross = K1 + n["a_spread"] * (K2 - K1) / n["a_call"]
    ax.plot([cross], [P * N + n["a_call"] * (cross - K1)], "o", color=BLUE, ms=5, zorder=5)
    ax.annotate(f"Calls catch up at \\${cross / 1e3:,.0f}k", xy=(cross, P * N + n["a_call"] * (cross - K1)),
                xytext=(cross + 4_000, 120_000), fontsize=8.5, color="#444444",
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8, shrinkA=0, shrinkB=0))
    ax.axhline(P * N, color=BLUE, lw=0.8, ls=":")
    ax.text(51_000, P * N + 2_000, "Floor \\$90,000", fontsize=8.5, color=BLUE)
    ax.set_xlim(S[0], S[-1])
    ax.set_ylim(60_000, 270_000)
    ax.xaxis.set_major_formatter(kfmt)
    ax.yaxis.set_major_formatter(kfmt)
    ax.set_xlabel("BTC price at maturity (USD)")
    ax.set_ylabel("Value at maturity (USD)")
    ax.set_title("\\$100,000 note at 90% protection: the same \\$13,462 budget in calls or in spreads")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_primer_note.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
