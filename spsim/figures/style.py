"""Shared figure style (matches images/SP_box_calls.pdf)."""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, RED, GREY = "#2F5D9E", "#D9822B", "#C0392B", "#6E6E6E"
BLUES = ["#1B3A66", "#5B84BF", "#8EAAD6"]

# Thousands with no rounding of half-steps: 17,500 -> "17.5k", 20,000 -> "20k".
kfmt = FuncFormatter(lambda v, _: f"{v / 1e3 + 0.0:,.6g}k".replace("-", "\u2212") if abs(v) > 1e-9 else "0k")


def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 10, "mathtext.fontset": "dejavuserif",
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.grid": True, "grid.color": "#E3E3E3",
        "grid.linewidth": 0.6, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "legend.fontsize": 9, "legend.frameon": False,
    })
