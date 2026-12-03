"""Figure for the Monte Carlo part of Section 7 (SP_mc_distributions)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .style import BLUE, BLUES, GREY, ORANGE, RED, apply_style


def main(out="images", results="results", data="data", model="bootstrap"):
    apply_style()
    smp = np.load(f"{results}/results_mc_samples.npz")
    base = pd.read_csv(f"{results}/results_mc.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    style = {"Spot BTC": (GREY, "--"), "Model A 100%": (BLUES[0], "-"),
             "Model A 90%": (BLUE, "-"), "Model B 90%": (ORANGE, "-")}
    for name, (c, ls) in style.items():
        r = np.sort(smp[f"{model}|{name}"])
        ax1.plot(r, np.linspace(0, 1, len(r)), color=c, ls=ls, lw=2.0 if ls == "-" else 1.4, label=name)
    ax1.axvline(0.04, color="#444444", lw=0.8, ls="-.")
    ax1.text(0.06, 0.04, "Safe asset, 4%", fontsize=8.5, color="#444444")
    ax1.set_xlim(-0.75, 1.5)
    ax1.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax1.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax1.set_xlabel("One-year return")
    ax1.set_ylabel("Probability of a lower return")
    ax1.set_title("A. Distribution of one-year returns (bootstrap)")
    ax1.legend(loc="lower right")

    names = list(style)
    models = list(dict.fromkeys(base.model))
    labels = {"gbm": "GBM", "jump": "Jump-diffusion", "bootstrap": "Bootstrap"}
    colours = {"gbm": BLUES[2], "jump": BLUE, "bootstrap": BLUES[0]}
    x = np.arange(len(names))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        v = [base[(base.model == m) & (base.structure == n)].p_beat_safe.iloc[0] for n in names]
        ax2.bar(x + (i - (len(models) - 1) / 2) * w, v, w, color=colours[m], label=labels[m])
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.replace("Model ", "").replace(" ", "\n") if n != "Spot BTC" else "Spot\nBTC"
                         for n in names])
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(0, 0.6)
    ax2.set_ylabel("Probability of beating the safe asset")
    ax2.set_title("B. Same result under all three models")
    ax2.legend(loc="upper right")
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(f"{out}/SP_mc_distributions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
