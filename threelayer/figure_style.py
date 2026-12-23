"""Common style of the figures: fonts, line widths, and colors.

Every figure is drawn at its printed size, so the widths below are the printed ones. A curve is
kept thinner than the strokes of the 10 pt letters around it.
"""
import logging
import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np

# Two harmless messages about the Computer Modern fonts that come with Matplotlib.
warnings.filterwarnings("ignore", message="cmr10 font should ideally be used with mathtext")
logging.getLogger("fontTools").setLevel(logging.ERROR)

FIGURES_FOLDER = Path(__file__).resolve().parents[1] / "figures"
TEXT_WIDTH = 372.0 / 72.27     # inches

# Line widths, in points.
CURVE = 0.6
SECONDARY = 0.4
DENSE = 0.25        # many curves on top of each other
FRAME = 0.35

BLUE, MAGENTA, RED = "#1238b0", "#c2149c", "#c01a2c"
ORANGE, GREEN, TEAL = "#d8661c", "#14733a", "#0b7f86"
PURPLE, INK = "#6c2a8a", "0.12"

# One color per layer in every figure.
LAYER_COLORS = {"Surface": ORANGE, "Thermocline": GREEN, "Deep": BLUE}

DASHED = (0, (5, 3))
FINE_DASHED = (0, (6, 4))


def use_style(width, aspect):
    """Set the default style for a figure of the given width (inches) and height/width ratio."""
    mpl.rcdefaults()
    mpl.rcParams.update({
        "figure.figsize": (width, width * aspect), "figure.dpi": 150,
        # Computer Modern, the font of the article, for text and for mathematics.
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False,
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        # Ticks inside, on the four sides of the frame.
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8, "xtick.major.width": FRAME, "ytick.major.width": FRAME,
        "xtick.minor.width": 0.25, "ytick.minor.width": 0.25,
        "axes.linewidth": FRAME, "axes.axisbelow": True, "patch.linewidth": FRAME,
        "lines.linewidth": CURVE, "lines.markersize": 3, "lines.markeredgewidth": FRAME,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.fancybox": False, "legend.edgecolor": "0.15", "legend.framealpha": 1.0,
        "legend.borderpad": 0.4, "legend.handlelength": 1.8,
        # Embed the fonts as TrueType, and keep thin curves smooth.
        "pdf.fonttype": 42, "ps.fonttype": 42, "path.simplify_threshold": 0.004,
    })


def panel_tag(axes, text, x=0.0):
    """Write (a), (b), ... above the upper left corner of a panel."""
    axes.text(x, 1.025, text, transform=axes.transAxes, ha="left", va="bottom")


def nearest_point(curve, x, y, axes):
    """Point of a plotted polyline closest to (x, y), with the distance measured on the page.

    Special points of a bifurcation diagram are published with a few digits. This function puts
    their markers exactly on the curve they belong to.
    """
    axes.figure.canvas.draw()
    to_page = axes.transData
    vertices = to_page.transform(curve)
    point = to_page.transform([x, y])
    start, step = vertices[:-1], np.diff(vertices, axis=0)
    length = np.maximum((step**2).sum(1), 1e-300)
    fraction = np.clip(((point - start) * step).sum(1) / length, 0, 1)
    projections = start + fraction[:, None] * step
    closest = projections[np.argmin(((projections - point)**2).sum(1))]
    return to_page.inverted().transform(closest)


def save_figure(figure, name):
    """Write figures/<name>.pdf at the exact size of the figure."""
    FIGURES_FOLDER.mkdir(exist_ok=True)
    for _ in range(3):              # the automatic layout settles after a few passes
        figure.canvas.draw()
    path = FIGURES_FOLDER / f"{name}.pdf"
    figure.savefig(path)
    print(f"{name}: {path}")
