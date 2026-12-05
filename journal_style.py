"""
journal_style.py
The look of every figure in the project, kept in one place so they all match.
The coast maps set the look first and everything else follows them (white paper, grey ink, titles on the left that say the finding).

    import journal_style as js
    js.apply()
    fig, ax = js.figure(w=180, h=85)        # width and height in mm, 180 is a journal's double column
    js.title_block(fig, "What the figure shows", "a quiet grey line with the details")
    ax.plot(...)
    js.despine(ax)
    js.save(fig, "m3_coastal_correction")   # writes a png into figures/

The palettes matter most. Each station group and each pixel class gets one colour, used the same way in every figure, so a reader only has to learn them once.
"""

import os
import matplotlib as mpl
import matplotlib.pyplot as plt

# the ink and paper greys, text and lines use these instead of pure black so the figures read softer
INK = "#16202e"
INK_2 = "#45505f"
MUTED = "#8a8f98"
HAIRLINE = "#c9cdd4"
GRID = "#e8e9ec"

# one colour per station group, used everywhere a group appears
# vermillion, teal and navy differ in lightness and not only in hue, so they stay apart for the three common kinds of colour blindness
# (checked in cvd_check.py, the smallest CIELAB gap between them is 38.9, the safest set I tried, Color Oracle is a good second check)
GROUP = {"port": "#D55E00", "coastal": "#2a9d8f", "inland": "#273b6b"}

# one colour per pixel class by land fraction, the same palette the coast maps use
CLASS = {"ocean": "#2a78d6", "mixed": "#eb6834", "land": "#1baf7a"}

# the four wind regimes as a red to blue ramp that's safe for colour blindness, sea breeze is the hot end
REGIME = {"sea breeze": "#b2182b", "synoptic onshore": "#ef8a62", "calm or alongshore": "#67a9cf", "offshore": "#2166ac"}

# one accent colour for whatever the figure is arguing, kept clear of the group colours and used sparingly
ACCENT = "#8f1f6b"

# journal column widths in mm, and the factor that turns mm into the inches matplotlib wants
COL1_MM = 90
COL2_MM = 180
MM = 1 / 25.4


def apply():
    """Set matplotlib's defaults to the project look. Call it once at the top of a script."""
    # print quality when saving, a quicker 120 dpi on screen
    mpl.rcParams["figure.dpi"] = 120
    mpl.rcParams["savefig.dpi"] = 400
    mpl.rcParams["savefig.bbox"] = "tight"
    mpl.rcParams["savefig.facecolor"] = "white"
    mpl.rcParams["savefig.pad_inches"] = 0.03

    # Helvetica where the machine has it, with fallbacks so other machines still get something close
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    mpl.rcParams["mathtext.default"] = "regular"
    mpl.rcParams["font.size"] = 9.5

    # panel titles sit on the left in semibold, since they carry the point of the panel
    mpl.rcParams["axes.titlesize"] = 10.5
    mpl.rcParams["axes.titleweight"] = "semibold"
    mpl.rcParams["axes.titlelocation"] = "left"
    mpl.rcParams["axes.titlecolor"] = INK
    mpl.rcParams["axes.titlepad"] = 7

    # thin grey axes with only the left and bottom spines, and no grid unless despine adds one
    mpl.rcParams["axes.labelsize"] = 9.5
    mpl.rcParams["axes.labelcolor"] = INK_2
    mpl.rcParams["axes.edgecolor"] = HAIRLINE
    mpl.rcParams["axes.linewidth"] = 0.8
    mpl.rcParams["axes.spines.top"] = False
    mpl.rcParams["axes.spines.right"] = False
    mpl.rcParams["axes.axisbelow"] = True
    mpl.rcParams["axes.grid"] = False
    mpl.rcParams["grid.color"] = GRID
    mpl.rcParams["grid.linewidth"] = 0.8

    # small ticks in the softer grey
    mpl.rcParams["xtick.color"] = INK_2
    mpl.rcParams["ytick.color"] = INK_2
    mpl.rcParams["xtick.labelcolor"] = INK_2
    mpl.rcParams["ytick.labelcolor"] = INK_2
    mpl.rcParams["xtick.labelsize"] = 8.5
    mpl.rcParams["ytick.labelsize"] = 8.5
    mpl.rcParams["xtick.major.size"] = 3
    mpl.rcParams["ytick.major.size"] = 3
    mpl.rcParams["xtick.major.width"] = 0.8
    mpl.rcParams["ytick.major.width"] = 0.8

    # legends without a box, so they read as part of the panel
    mpl.rcParams["legend.frameon"] = False
    mpl.rcParams["legend.fontsize"] = 8.5
    mpl.rcParams["legend.handlelength"] = 1.3
    mpl.rcParams["legend.columnspacing"] = 1.4
    mpl.rcParams["legend.labelcolor"] = INK_2
    mpl.rcParams["lines.solid_capstyle"] = "round"


def figure(w=COL2_MM, h=90, **kw):
    """A figure sized in mm, double column by default. Extra keywords go to plt.subplots."""
    return plt.subplots(figsize=(w * MM, h * MM), **kw)


def title_block(fig, title, subtitle=None, x=0.0, top=0.985):
    """
    The big title on the left with a grey subtitle under it, across the top of the figure.
    Leave room for it with fig.subplots_adjust(top=...), or the panel titles run into it.
    """
    # the subtitle sits 0.3 inches under the title whatever the figure's height
    h = fig.get_figheight()
    fig.text(x, top, title, ha="left", va="top", fontsize=12.5, fontweight="semibold", color=INK)
    if subtitle:
        fig.text(x, top - 0.30 / h, subtitle, ha="left", va="top", fontsize=8.5, color=MUTED)


def panel_tag(ax, letter, dx=-0.01, dy=1.0):
    """The a, b, c panel letter, just outside the top left corner of the panel."""
    ax.text(dx, dy, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, fontweight="semibold", color=INK)


def despine(ax, left=True, bottom=True, grid="y"):
    """Keep only the spines that carry a scale, and add a faint grid on one axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if grid in ("y", "both"):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    if grid in ("x", "both"):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def zero_line(ax, y=0.0, horizontal=True):
    """A thin reference line at zero (or at y) that sits under the data."""
    if horizontal:
        ax.axhline(y, color=INK, linewidth=0.9, zorder=1)
    else:
        ax.axvline(y, color=INK, linewidth=0.9, zorder=1)


def dotwhisker(ax, x, y, lo, hi, color, horizontal=False, size=58, lw=1.6, z=5):
    """One dot with its 95% whisker, the project's way of showing any estimate with a CI."""
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=z)
        ax.scatter([x], [y], s=size, color=color, edgecolor="white", linewidths=1.1, zorder=z + 1)
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=lw, solid_capstyle="round", zorder=z)
        ax.scatter([x], [y], s=size, color=color, edgecolor="white", linewidths=1.1, zorder=z + 1)


def label_value(ax, x, y, text, dx=0, dy=0, color=INK, weight="semibold", size=9, ha="left", va="center", **kw):
    """A value written next to a point, nudged by dx and dy in points. Extra keywords go to ax.annotate, for example bbox=LABEL_BOX."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size, fontweight=weight, color=color, **kw)


# a white backing for labels that sit near a line, so the line never runs through the text
LABEL_BOX = {"boxstyle": "square,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.9}


def save(fig, name, outdir="figures", formats=("png",)):
    """Write the figure as a png at the print dpi and close it, the project keeps png only."""
    os.makedirs(outdir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    plt.close(fig)
