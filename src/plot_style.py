"""Matplotlib defaults I use across the notebooks so charts look consistent."""
import matplotlib.pyplot as plt
from cycler import cycler

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, VIOLET, RED = PALETTE
GREY = "#9a9a9a"
TEXT = "#191919"
MUTED = "#666666"


def apply():
    plt.rcParams.update({
        "figure.figsize": (9, 4.8),
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.prop_cycle": cycler(color=PALETTE),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "font.size": 10.5,
    })
