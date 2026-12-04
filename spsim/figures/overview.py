"""Overview figures of the structure.

  SP_structure_flow.pdf     flow diagram, Executive Summary (fig:sp_structure_basic)
  SP_structure_payoff.pdf   split at issue and payoff at maturity, Chapter 3
  (option_a, a to-scale column chart, is kept as an alternative: SP_structure_scale.pdf)

Every arrow and connector is drawn between coordinates computed from the
boxes or points it joins, with shrinkA = shrinkB = 0, so arrows land exactly
on the edge or point they refer to. Numbers are the worked example of
Chapter 4 (N = $100,000, p = 90%, y = 4%, K = $75,000, alpha = 0.946 BTC).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter

from ..scenarios import EX
from .style import BLUE, GREY, ORANGE, RED, apply_style, kfmt

DARK = "#444444"
LIGHT_BLUE, LIGHT_ORANGE = "#DCE6F4", "#F8E6D3"
P = 0.9
N, K, Y = EX.N, EX.K, EX.y
B = EX.bond(P)
PREM = N - B
ALPHA = EX.alpha_a(P)
S_UP = 120_000
PAY_UP = ALPHA * (S_UP - K)
BREAKEVEN = K + (1 - P) * N / ALPHA
usd = lambda v: f"\\${v:,.0f}"
U = N / 10_000            # layout coordinates below are drawn for N = $10,000


def arrow(ax, start, end, color=DARK, lw=1.0, style="-|>", ls="-", rad=0.0, z=5):
    """Arrow from start to end with no shrinkage: the tip sits exactly on `end`."""
    ax.annotate("", xy=end, xytext=start, zorder=z,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=11, connectionstyle=f"arc3,rad={rad}"))


class Box:
    """A rectangle that knows its anchor points (data coordinates)."""

    def __init__(self, ax, x, y, w, h, fc, ec=None, ls="-", round_=False, lw=0.0, z=2):
        self.x, self.y, self.w, self.h = x, y, w, h
        if round_:
            p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                               fc=fc, ec=ec or fc, lw=lw or 1.0, ls=ls, zorder=z)
        else:
            p = Rectangle((x, y), w, h, fc=fc, ec=ec or fc, lw=lw, ls=ls, zorder=z)
        ax.add_patch(p)

    def anchor(self, side, f=0.5):
        x, y, w, h = self.x, self.y, self.w, self.h
        return {"left": (x, y + f * h), "right": (x + w, y + f * h),
                "top": (x + f * w, y + h), "bottom": (x + f * w, y)}[side]

    @property
    def c(self):
        return self.x + self.w / 2, self.y + self.h / 2

    def text(self, ax, s, color="white", size=9, weight="normal", dy=0.0, **kw):
        ax.text(self.c[0], self.c[1] + dy, s, color=color, ha="center", va="center",
                fontsize=size, fontweight=weight, zorder=6, linespacing=1.35, **kw)


# --- Option A: to-scale stacked columns, issue and two maturity outcomes -----

def option_a(out):
    apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    w, gap = 1.6, 1.25
    xs = [0.0, w + gap, 2 * (w + gap)]
    # issue
    b0 = Box(ax, xs[0], 0, w, B, BLUE)
    c0 = Box(ax, xs[0], B, w, PREM, ORANGE)
    # maturity, BTC <= K
    b1 = Box(ax, xs[1], 0, w, P * N, BLUE)
    Box(ax, xs[1], P * N, w, 650, "none", ec=ORANGE, ls="--", lw=1.0)
    # maturity, BTC at 120k
    b2 = Box(ax, xs[2], 0, w, P * N, BLUE)
    c2 = Box(ax, xs[2], P * N, w, PAY_UP, ORANGE)

    b0.text(ax, f"Safe leg\n$B = pN/(1+y)^T$\n{usd(B)}", weight="bold")
    c0.text(ax, f"Calls: {usd(PREM)}\n($\\alpha$ = {ALPHA:.4f} BTC)", size=8.5, weight="bold")
    b1.text(ax, f"Floor $pN$\n{usd(P * N)}", weight="bold")
    ax.text(xs[1] + w / 2, P * N + 325, "calls expire worthless", ha="center", va="center",
            fontsize=8, color=ORANGE, zorder=6)
    b2.text(ax, f"Floor $pN$\n{usd(P * N)}", weight="bold")
    c2.text(ax, f"Call payoff\n$\\alpha\\,(S_T - K)$\n{usd(PAY_UP)}", weight="bold")

    # connectors between the exact tops of the blocks
    arrow(ax, b0.anchor("right", B / B), b1.anchor("left", 1.0), color=BLUE, lw=1.2)
    ax.text((xs[0] + w + xs[1]) / 2, (B + P * N) / 2 - 250, f"accretes at $y$ = {Y:.0%}",
            ha="center", va="top", fontsize=8.5, color=BLUE)
    ax.plot([xs[1] + w, xs[2]], [P * N, P * N], color=BLUE, lw=0.8, ls=":", zorder=1)
    # initial-investment reference line
    ax.plot([xs[0] - 0.25, xs[2] + w + 0.25], [N, N], color=GREY, lw=0.8, ls="--", zorder=1)
    ax.text(xs[0] - 0.25, N + 250, f"Initial investment $N$ = {usd(N)}", va="bottom", fontsize=8.5, color=GREY)
    ax.text(xs[1] + w / 2, N + 250, f"Total {usd(P * N)}", ha="center", va="bottom",
            fontsize=9, color=DARK, fontweight="bold")
    ax.text(xs[2] + w / 2, P * N + PAY_UP + 250, f"Total {usd(P * N + PAY_UP)}", ha="center",
            va="bottom", fontsize=9, color=DARK, fontweight="bold")
    for x, lab in zip(xs, ["Issue, $T = 0$", "Maturity, BTC at or below $K$",
                           f"Maturity, BTC at {usd(S_UP)}"]):
        ax.text(x + w / 2, -500, lab, ha="center", va="top", fontsize=9.5)
    ax.set_xlim(-0.4, xs[2] + w + 0.4)
    ax.set_ylim(-1_400, 14_200)
    ax.axis("off")
    ax.set_title(f"How \\$10,000 is split at issue and what it pays at maturity "
                 f"(Model A, {P:.0%} protection, drawn to scale)", loc="left")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_structure_scale.pdf")
    plt.close(fig)


# --- Option B: flow diagram with orthogonal connectors -----------------------

def option_b(out):
    apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    h, w = 1.05, 2.5
    inv = Box(ax, 0.0, 1.55, 1.8, 1.3, LIGHT_BLUE, ec=BLUE, round_=True, lw=1.0)
    safe = Box(ax, 3.0, 2.85, w, h, BLUE, round_=True)
    call = Box(ax, 3.0, 0.5, w, h, ORANGE, round_=True)
    floor = Box(ax, 6.9, 2.85, w, h, BLUE, round_=True)
    pay = Box(ax, 6.9, 0.5, w, h, ORANGE, round_=True)
    res = Box(ax, 10.6, 1.55, 2.0, 1.3, LIGHT_ORANGE, ec=ORANGE, round_=True, lw=1.0)

    inv.text(ax, "Investor\ninvests $N$", color=DARK, weight="bold")
    safe.text(ax, "Safe leg\nbond (A) or stablecoin (B)", weight="bold", size=8.5)
    call.text(ax, "BTC calls\n$\\alpha$ BTC at strike $K$", weight="bold", size=8.5)
    floor.text(ax, "Floor repaid\n$pN$", weight="bold")
    pay.text(ax, "Call payoff\n$\\alpha \\max(S_T - K,\\, 0)$", weight="bold", size=8.5)
    res.text(ax, "Investor\nreceives\n$pN + \\alpha \\max(S_T - K, 0)$", color=DARK, size=8.5, weight="bold")

    def elbow(a, b, color, label=None, lx=None, ly=None):
        (x0, y0), (x1, y1) = a, b
        xm = (x0 + x1) / 2
        ax.plot([x0, xm, xm], [y0, y0, y1], color=color, lw=1.2, zorder=4, solid_capstyle="butt")
        arrow(ax, (xm, y1), (x1, y1), color=color, lw=1.2)

    elbow(inv.anchor("right", 0.75), safe.anchor("left"), BLUE)
    elbow(inv.anchor("right", 0.25), call.anchor("left"), ORANGE)
    arrow(ax, safe.anchor("right"), floor.anchor("left"), color=BLUE, lw=1.2)
    arrow(ax, call.anchor("right"), pay.anchor("left"), color=ORANGE, lw=1.2)
    elbow(floor.anchor("right"), res.anchor("left", 0.75), BLUE)
    elbow(pay.anchor("right"), res.anchor("left", 0.25), ORANGE)
    # yield funds the calls: vertical arrow between the two middle boxes
    arrow(ax, safe.anchor("bottom"), call.anchor("top"), color=DARK, lw=1.0, ls="--")
    ax.text(safe.c[0] + 0.08, (safe.y + call.y + call.h) / 2, "yield and any unprotected\nshare fund the calls",
            fontsize=8, color=DARK, va="center", ha="left")
    ax.text(floor.c[0] + 0.08, (floor.y + pay.y + pay.h) / 2,
            "paid only if $S_T > K$;\nthe floor is paid in any case", fontsize=8, color=DARK, va="center", ha="left")
    for x, lab in ((1.6 + 3.0, "At issue, $T = 0$"), (8.15, "At maturity, $T$")):
        ax.text(x - 0.35, 4.3, lab, ha="center", fontsize=9.5, fontweight="bold", color=DARK)
    ax.text(4.25, 0.12, "Model A: bond bought at $pN/(1+y)^T$, budget spent at issue.\n"
            "Model B: stablecoin held at par, rewards buy further calls monthly.",
            ha="center", va="top", fontsize=8, color=GREY, style="italic")
    ax.set_xlim(-0.1, 12.7)
    ax.set_ylim(-0.45, 4.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("The structure in one picture: what the investor's money buys, and what it pays",
                 loc="left")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_structure_flow.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# --- Option C: allocation bar plus payoff at maturity ------------------------

def option_c(out):
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.3), gridspec_kw=dict(width_ratios=[0.8, 2.2]))
    # A. allocation
    b = Box(ax1, 0.2, 0, 1.0, B, BLUE)
    c = Box(ax1, 0.2, B, 1.0, PREM, ORANGE)
    b.text(ax1, f"Safe leg\n{usd(B)}\n({B / N:.1%})", weight="bold")
    c.text(ax1, f"Calls {usd(PREM)}", size=8.5, weight="bold")
    ax1.text(0.7, N + 250 * U, f"$\\alpha$ = {ALPHA:.3f} BTC", ha="center", va="bottom", fontsize=8.5,
             color=ORANGE, fontweight="bold")
    ax1.set_xlim(0, 1.4)
    ax1.set_ylim(0, 11_000 * U)
    ax1.set_xticks([])
    ax1.yaxis.set_major_formatter(kfmt)
    ax1.set_ylabel("USD")
    ax1.set_title("A. At issue")
    ax1.grid(axis="x", visible=False)
    # B. payoff at maturity
    S = np.linspace(40_000, 160_000, 600)
    V = P * N + ALPHA * np.maximum(S - K, 0)
    ax2.plot(S, N * S / EX.S0, color=GREY, ls="--", lw=1.4, label="Spot BTC")
    ax2.axhline(N * (1 + Y), color=GREY, ls=":", lw=1.2, label="Safe asset only")
    ax2.fill_between(S, 0, P * N, color=BLUE, alpha=0.12, lw=0)
    ax2.fill_between(S, P * N, V, color=ORANGE, alpha=0.18, lw=0)
    ax2.plot(S, V, color=BLUE, lw=2.4, label=f"Structure, {P:.0%} protection")
    ax2.axvline(K, color=DARK, lw=0.8, ls="-.")
    ax2.text(K + 1_000, 2_600 * U, f"Strike $K$ = {usd(K)}", fontsize=8.5, color=DARK)
    ax2.text(52_000, P * N / 2, f"Floor $pN$ = {usd(P * N)}\npaid in any outcome", fontsize=9,
             color=BLUE, va="center", fontweight="bold")
    ax2.text(140_000, P * N + ALPHA * (140_000 - K) * 0.45, f"Calls: slope\n$\\alpha$ = {ALPHA:.3f} BTC",
             fontsize=9, color=ORANGE, fontweight="bold", ha="center")
    # precise point annotations
    ax2.plot([BREAKEVEN], [N], "o", color=BLUE, ms=5, zorder=6)
    arrow(ax2, (BREAKEVEN - 27_000, 15_200 * U), (BREAKEVEN, N), color=DARK)
    ax2.text(BREAKEVEN - 27_000, 15_400 * U, f"Breakeven: BTC at {usd(BREAKEVEN)}\npays back the {usd(N)}", ha="center",
             va="bottom", fontsize=8.5, color=DARK)
    ax2.plot([S_UP], [P * N + PAY_UP], "o", color=BLUE, ms=5, zorder=6)
    arrow(ax2, (S_UP + 9_000, 9_600 * U), (S_UP, P * N + PAY_UP), color=DARK)
    ax2.text(S_UP + 9_000, 9_400 * U, f"At {usd(S_UP)}: {usd(P * N + PAY_UP)}", ha="left", va="top",
             fontsize=8.5, color=DARK)
    ax2.set_xlim(S[0], S[-1])
    ax2.set_ylim(0, 22_000 * U)
    ax2.xaxis.set_major_formatter(kfmt)
    ax2.yaxis.set_major_formatter(kfmt)
    ax2.set_xlabel("BTC price at maturity, $S_T$ (USD)")
    ax2.set_ylabel("Value at maturity (USD)")
    ax2.set_title("B. At maturity")
    ax2.legend(loc="upper left")
    fig.suptitle(f"{usd(N)} in the structure: the split at issue and the payoff at maturity (Model A)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out}/SP_structure_payoff.pdf")
    plt.close(fig)


def main(out="images", **_):
    option_b(out)
    option_c(out)


if __name__ == "__main__":
    main()
