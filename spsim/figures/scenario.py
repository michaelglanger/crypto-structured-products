"""Figures for Section 6 (SP_scen_protection, _volatility, _model_b, _frontier).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from ..pricing import black76_call
from ..scenarios import EX
from .style import kfmt


def main(out="images", results="results", data="data"):
    K, N, S0, SCENARIOS, Y = EX.K, EX.N, EX.S0, EX.scenarios, EX.y
    alpha_a = lambda p, s=0.5: EX.alpha_a(p, sigma=s)
    b76 = lambda f, k, s, t, r=EX.rf: black76_call(f, k, s, t, r)
    BLUE, ORANGE, RED, GREY = "#2F5D9E", "#D9822B", "#C0392B", "#6E6E6E"
    BLUES = ["#1B3A66", "#2F5D9E", "#5B84BF", "#8EAAD6", "#BFD0EA"]
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 10, "mathtext.fontset": "dejavuserif",
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.grid": True, "grid.color": "#E3E3E3",
        "grid.linewidth": 0.6, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "legend.fontsize": 9, "legend.frameon": False,
    })
    U = N / 10_000            # layout coordinates below are drawn for N = $10,000
    S = np.linspace(20_000, 170_000, 1501)
    spot = N * S / S0


    def scenario_marks(ax, ytop):
        for name, st in SCENARIOS:
            ax.axvline(st, color=GREY, lw=0.7, ls=":")
            ax.text(st + 1200, ytop, name, color=GREY, fontsize=8, va="top", rotation=90)


    # --- 1. Protection level ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.plot(S, spot, color=GREY, lw=1.4, ls="--", label="Spot BTC")
    for colour, p in zip(BLUES, (1.0, 0.95, 0.9, 0.85, 0.8)):
        a = alpha_a(p)
        ax.plot(S, p * N + a * np.maximum(S - K, 0), color=colour, lw=2.2,
                label=f"{p:.0%} protection ($\\alpha$ = {a:.3f} BTC)")
    ax.axvline(K, color="#444444", lw=0.8, ls="-.")
    ax.text(K + 1200, 3_300 * U, "Strike $K$", fontsize=8.5, color="#444444")
    scenario_marks(ax, 28_500 * U)
    ax.set_ylim(2_000 * U, 29_000 * U)
    ax.set_xlim(S[0], S[-1])
    ax.set_title(f"Payoff at maturity of \\${N:,.0f} under Model A, by protection level")
    ax.set_xlabel("BTC price at maturity, $S_T$ (USD)")
    ax.set_ylabel("Value at maturity (USD)")
    ax.xaxis.set_major_formatter(kfmt)
    ax.yaxis.set_major_formatter(kfmt)
    cross = K + 0.05 * N / (alpha_a(0.95) - alpha_a(1.0))
    ax.annotate(f"Same value at\nabout \\${cross/1e3:,.1f}k", xy=(cross, N + alpha_a(1.0) * (cross - K)),
                xytext=(101_000, 5_200 * U), fontsize=8.5, color="#444444",
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.72), framealpha=1.0, frameon=True, edgecolor="none")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_scen_protection.pdf")
    plt.close(fig)

    # --- 2. Volatility regimes --------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.plot(S, spot, color=GREY, lw=1.4, ls="--", label="Spot BTC")
    for colour, s, tag in ((BLUE, 0.35, "low"), (ORANGE, 0.5, "medium"), (RED, 0.8, "high")):
        a = alpha_a(0.9, s)
        ax.plot(S, 0.9 * N + a * np.maximum(S - K, 0), color=colour, lw=2.2,
                label=f"$\\sigma$ = {s:.0%}, {tag} (participation {a * S0 / N:.0%})")
    ax.axvline(K, color="#444444", lw=0.8, ls="-.")
    ax.text(K + 1200, 3_300 * U, "Strike $K$", fontsize=8.5, color="#444444")
    ax.annotate(f"Same floor in every regime: \\${0.9 * N:,.0f}", xy=(50_000, 0.9 * N),
                xytext=(26_000, 12_500 * U), fontsize=9, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    scenario_marks(ax, 23_500 * U)
    ax.set_ylim(2_000 * U, 24_000 * U)
    ax.set_xlim(S[0], S[-1])
    ax.set_title("Model A at 90% protection under three volatility regimes")
    ax.set_xlabel("BTC price at maturity, $S_T$ (USD)")
    ax.set_ylabel("Value at maturity (USD)")
    ax.xaxis.set_major_formatter(kfmt)
    ax.yaxis.set_major_formatter(kfmt)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_scen_volatility.pdf")
    plt.close(fig)

    # --- 3. Model B tranches along three paths ----------------------------------
    months = np.arange(0, 13)
    paths = (("BTC to 150k (optimistic)", 150_000, BLUE),
             ("BTC to 105k (moderate)", 105_000, ORANGE),
             ("BTC to 60k (unfavourable)", 60_000, RED))
    p = 0.9
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for label, st, colour in paths:
        path = S0 * (st / S0) ** (months / 12)
        ax1.plot(months, path, color=colour, lw=2.0, marker="o", ms=3, label=label)
        alpha, cum = (1 - p) * N / b76(S0, K, 0.5, 1.0), []
        cum.append(alpha)
        for j in range(1, 12):
            reward = p * N * ((1 + Y) ** (1 / 12) - 1)
            alpha += reward / b76(path[j], K, 0.5, 1 - j / 12)
            cum.append(alpha)
        ax2.plot(months[:12], cum, color=colour, lw=2.0, marker="o", ms=3)
    ax1.axhline(K, color="#444444", lw=0.8, ls="-.")
    ax1.text(0.2, K + 2_000, "Strike $K$", fontsize=8.5, color="#444444")
    ax1.set_title("A. BTC paths")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("BTC price (USD)")
    ax1.yaxis.set_major_formatter(kfmt)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax2.axhline(alpha_a(p), color=GREY, lw=1.6, ls="--")
    ax2.text(0.3, alpha_a(p) * 1.12, f"Model A: {alpha_a(p):.3f} BTC, fixed at inception",
             fontsize=8.5, color=GREY)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if round(v / U, 6) in (0.2, 0.5, 2) else ""))
    ax2.annotate("After a fall, rewards buy many\ncheap calls, worthless unless\nBTC recovers above $K$",
                 xy=(10, 0.35 * U), xytext=(2.2, 0.9 * U), fontsize=8.5, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax2.set_ylim(0.075 * U, 3.8 * U)
    ax2.text(11.4, 0.08 * U, "After a rally: fewer calls than Model A", fontsize=8.5, color=BLUE,
             ha="right", va="bottom")
    ax2.set_title("B. BTC covered by Model B's calls")
    ax2.set_xlabel("Month of purchase")
    ax2.set_ylabel("Cumulative $\\alpha$ (BTC, log scale)")
    for a in (ax1, ax2):
        a.set_xticks(range(0, 13, 2))
    fig.suptitle("Model B at 90% protection: monthly reward tranches at the same strike and expiry",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_scen_model_b.pdf")
    plt.close(fig)

    # --- 4. Trade-off frontier ---------------------------------------------------
    stress, optimistic = SCENARIOS[0][1], SCENARIOS[3][1]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for colour, s, tag in ((BLUE, 0.35, "low"), (ORANGE, 0.5, "medium"), (RED, 0.8, "high")):
        ps = np.linspace(1.0, 0.8, 41)
        down = [100 * (pp - 1) for pp in ps]
        up = [100 * ((pp * N + alpha_a(pp, s) * (optimistic - K)) / N - 1) for pp in ps]
        ax.plot(down, up, color=colour, lw=2.2, label=f"Model A, $\\sigma$ = {s:.0%} ({tag})")
        for pp in (1.0, 0.9, 0.8):
            x = 100 * (pp - 1)
            yv = 100 * ((pp * N + alpha_a(pp, s) * (optimistic - K)) / N - 1)
            ax.plot(x, yv, "o", color=colour, ms=5)
            if colour == RED:
                ax.text(x, yv - 9, f"{pp:.0%}", ha="center", va="top", fontsize=8.5, color="#444444")
    ax.plot(100 * (stress / S0 - 1), 100 * (optimistic / S0 - 1), "s", color="black", ms=6)
    ax.text(-58.5, 100, "Spot BTC", va="center", fontsize=9)
    ax.plot(100 * Y, 100 * Y, "D", color=GREY, ms=6)
    ax.text(4, -6, "Safe asset\nonly", ha="center", va="top", fontsize=9, color=GREY)
    ax.set_xlim(-65, 10)
    ax.set_ylim(-25, 260)
    ax.set_title("Downside against upside: return in the Stress and Optimistic scenarios")
    ax.set_xlabel("Return if BTC falls 60% (Stress scenario, %)")
    ax.set_ylabel("Return if BTC doubles (Optimistic, %)")
    ax.text(-35, 240, "Point labels: protection level", fontsize=8.5, color="#444444", style="italic")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_scen_frontier.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
