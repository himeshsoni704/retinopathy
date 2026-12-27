"""Shared look for the figures: colour-blind-checked hues, light axes, three output formats."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
FAMILY = {"defocus": "#257de0", "motion": "#f47230", "contrast": "#00b894"}
SEED_MARK = {11: "o", 17: "s", 29: "D"}
SEEDS = (11, 17, 29)
FAMILIES = ("defocus", "motion", "contrast")
NAMES = {"defocus": "Defocus", "motion": "Motion", "contrast": "Contrast"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "figures",
})


def save(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for kind in ("png", "svg", "pdf"):
        fig.savefig(folder / f"{name}.{kind}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def marker(ax, x, y, color, shape="o", filled=True, size=6, **kw):
    ax.plot(x, y, shape, color=color, ms=size, mfc=color if filled else "white", mec="white" if filled else color,
            mew=0.8 if filled else 1.4, ls="none", zorder=4, **kw)
