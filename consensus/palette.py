"""Colour roles for the figures, so every panel reads as one system.

Validated reference palette. Three rules are load-bearing here:

* **Sequential = one hue, light to dark.** Residue overlap is a magnitude, so
  it gets the blue ramp, not a rainbow.
* **Diverging = two hues with a neutral grey midpoint.** Both deltas are
  polar (tighter / no change / weaker), so they get blue<->red through grey.
  Blue is *tighter binding*; the midpoint is exactly zero.
* **Scatter caps at three categorical hues.** With every pair of series on
  screen at once, the first three slots are the ones that stay separable
  under colour-vision deficiency.
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
NEUTRAL = "#efefef"

# Categorical slots, in fixed order. Never cycled, never reordered.
CATEGORICAL = [
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]

# Scatter, bubble and small multiples put all pairs on screen at once; past
# three slots no ordering of these hues stays separable.
SCATTER_MAX_SERIES = 3

SEQUENTIAL_BLUE = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1",
    "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
    "#1757ac", "#0f4a96", "#0e3d7e",
]

# Diverging poles. Blue = negative delta = the mutant binds more tightly.
DIVERGING_TIGHTER = "#0e3d7e"
DIVERGING_WEAKER = "#b32326"

sequential = LinearSegmentedColormap.from_list("overlap", SEQUENTIAL_BLUE)

diverging = LinearSegmentedColormap.from_list(
    "delta",
    [DIVERGING_TIGHTER, "#338ced", NEUTRAL, "#ec4647", DIVERGING_WEAKER],
)
# Missing cells are drawn transparent so a hatched ground shows through;
# a grey fill here would sit next to the pale grey midpoint and read as
# "no change" rather than "no score".
diverging.set_bad(alpha=0.0)


def centred_norm(values) -> TwoSlopeNorm:
    """A diverging norm pinned at zero, which is the only meaningful centre.

    Both deltas are differences against the wild type, so zero means "the
    mutation changed nothing". Centring anywhere else would paint a neutral
    pair as a direction.
    """
    finite = [v for v in values if v == v]  # drop NaN without importing numpy
    if not finite:
        return TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    low, high = min(finite), max(finite)
    # Keep both arms present even when the data is one-sided, so the midpoint
    # still reads as zero rather than as the edge of the ramp.
    span = max(abs(low), abs(high), 1e-6)
    return TwoSlopeNorm(vmin=-span, vcenter=0.0, vmax=span)


def apply_axis_style(ax) -> None:
    """Recessive grid and axes; the data carries the ink."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=3)
    ax.xaxis.label.set_color(TEXT_PRIMARY)
    ax.yaxis.label.set_color(TEXT_PRIMARY)
    ax.title.set_color(TEXT_PRIMARY)
