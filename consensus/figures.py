"""The three figures worth looking at.

1. :func:`plot_agreement_scatter` -- one delta against the other, shaded by the
   residue evidence MIVIDIA matched the pocket on. The quadrants do the work:
   off-diagonal points are the pairs the two pipelines disagree about.
2. :func:`plot_paired_heatmaps` -- the mutation x drug heatmap you already
   have, beside the same cells scored by Boltz-2, in the same order.
3. :func:`plot_correlation_by_gene` -- Spearman per gene, so the global number
   has to show its working.

Every figure is a static image, so there is no hover layer and one colour mode
is enough; axis and direct labels stand in for a table view.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from . import palette  # noqa: E402
from .build import comparable_mask  # noqa: E402

PLANTS_LABEL = "Δ PLANTS score (mutant − WT)"
PRED_LABEL = "Δ Boltz-2 log₁₀(IC50 / µM)  (mutant − WT)"
TIGHTER_NOTE = "negative = mutant binds more tightly"


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=palette.SURFACE)
    plt.close(fig)
    return path


def plot_agreement_scatter(frame: pd.DataFrame, path: Path) -> Path | None:
    """Δ vs Δ, coloured by residue overlap.

    The two axes are in different units and are *not* interchangeable, so
    there is no identity line here -- only the zero lines, which are the
    comparable feature. Points in the lower-left and upper-right quadrants are
    pairs where both pipelines agree on direction.
    """
    sub = frame[comparable_mask(frame)].dropna(subset=["delta_plants", "delta_pred"])
    if sub.empty:
        return None

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    palette.apply_axis_style(ax)

    has_overlap = sub["residue_overlap"].notna().any()
    if has_overlap:
        scatter = ax.scatter(
            sub["delta_plants"],
            sub["delta_pred"],
            c=sub["residue_overlap"],
            cmap=palette.sequential,
            vmin=0.0,
            vmax=1.0,
            s=26,
            linewidths=0.5,
            edgecolors=palette.SURFACE,  # 2px-equivalent surface ring
            alpha=0.9,
        )
        bar = fig.colorbar(scatter, ax=ax, pad=0.02)
        bar.set_label(
            "Residue overlap of the matched pocket (Jaccard)",
            color=palette.TEXT_PRIMARY,
            fontsize=9,
        )
        bar.ax.tick_params(colors=palette.TEXT_SECONDARY, labelsize=8)
        bar.outline.set_visible(False)
    else:
        ax.scatter(
            sub["delta_plants"],
            sub["delta_pred"],
            s=26,
            color=palette.CATEGORICAL[0],
            linewidths=0.5,
            edgecolors=palette.SURFACE,
            alpha=0.9,
        )

    ax.axhline(0, color=palette.GRID, linewidth=2, zorder=0)
    ax.axvline(0, color=palette.GRID, linewidth=2, zorder=0)

    ax.set_xlabel(f"{PLANTS_LABEL}\n{TIGHTER_NOTE}", fontsize=10)
    ax.set_ylabel(f"{PRED_LABEL}\n{TIGHTER_NOTE}", fontsize=10)
    ax.set_title(
        f"Docking and co-folding compared on {len(sub)} pairs",
        fontsize=12,
        loc="left",
        pad=12,
    )

    # Breathing room, so a point sitting at an extreme cannot collide with
    # the quadrant label in that corner.
    ax.margins(0.14)

    # Name the quadrants once, in the corners, rather than labelling points.
    corners = [
        (0.02, 0.03, "both tighter", "left", "bottom"),
        (0.98, 0.97, "both weaker", "right", "top"),
        (0.02, 0.97, "disagree", "left", "top"),
        (0.98, 0.03, "disagree", "right", "bottom"),
    ]
    for x, y, text, ha, va in corners:
        ax.text(
            x, y, text,
            transform=ax.transAxes,
            fontsize=8,
            color=palette.TEXT_SECONDARY,
            ha=ha, va=va,
        )

    return _save(fig, path)


def _matrix(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    return frame.pivot_table(
        index="mutation", columns="drug", values=value, aggfunc="first"
    )


def plot_paired_heatmaps(frame: pd.DataFrame, gene: str, path: Path) -> Path | None:
    """One gene, both pipelines, identical row and column order.

    Each panel carries **its own colourbar**: the units are not the same and a
    shared scale would claim a correspondence that does not exist. What is
    shared is the cell layout, which is what makes the comparison readable.
    Grey cells are pairs that pipeline has no score for.
    """
    sub = frame[frame["gene"] == gene]
    if sub.empty:
        return None

    plants = _matrix(sub, "delta_plants")
    pred = _matrix(sub, "delta_pred")

    # Union of both, so a cell missing from one side still shows as a gap
    # in the right place instead of shifting the grid.
    rows = sorted(set(plants.index) | set(pred.index))
    cols = sorted(set(plants.columns) | set(pred.columns))
    plants = plants.reindex(index=rows, columns=cols)
    pred = pred.reindex(index=rows, columns=cols)

    if plants.isna().all().all() and pred.isna().all().all():
        return None

    width = max(6.0, 0.34 * len(cols) * 2)
    height = max(3.0, 0.32 * len(rows) + 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(width, height), sharey=True)

    panels = [
        (axes[0], plants, "MIVIDIA — Δ PLANTS", "Δ PLANTS score"),
        (axes[1], pred, "Boltz-2 — Δ log₁₀(IC50/µM)", "Δ log₁₀(IC50/µM)"),
    ]

    for ax, matrix, title, bar_label in panels:
        palette.apply_axis_style(ax)
        values = matrix.to_numpy(dtype=float)

        # "Not scored" must not look like "no change". The diverging midpoint
        # is a pale grey, so a plain grey for missing cells would read as a
        # near-zero delta -- the most consequential misreading this figure
        # could invite, since an unscored pair is usually one whose pocket the
        # mutation destroyed. Missing cells are left transparent over a
        # hatched ground instead, which also survives greyscale printing and
        # colour-vision deficiency.
        ax.add_patch(
            Rectangle(
                (0, 0), 1, 1,
                transform=ax.transAxes,
                facecolor=palette.SURFACE,
                edgecolor=palette.GRID,
                hatch="////",
                linewidth=0,
                zorder=0,
            )
        )

        image = ax.imshow(
            np.ma.masked_invalid(values),
            cmap=palette.diverging,
            norm=palette.centred_norm(values.ravel()),
            aspect="auto",
            zorder=1,
        )
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=90, fontsize=7)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r.split("-", 1)[-1] for r in rows], fontsize=7)
        ax.set_title(title, fontsize=10, loc="left", pad=8)
        ax.grid(False)

        bar = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.046)
        bar.set_label(
            f"{bar_label}\n{TIGHTER_NOTE}",
            color=palette.TEXT_PRIMARY,
            fontsize=8,
        )
        bar.ax.tick_params(colors=palette.TEXT_SECONDARY, labelsize=7)
        bar.outline.set_visible(False)

    fig.suptitle(gene, fontsize=13, color=palette.TEXT_PRIMARY, x=0.02, ha="left")
    fig.text(
        0.02, 0.005, "hatched = not scored by that pipeline",
        fontsize=8, color=palette.TEXT_SECONDARY, ha="left",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_correlation_by_gene(by_gene: pd.DataFrame, path: Path) -> Path | None:
    """Spearman per gene, signed, with the n that produced each estimate.

    Diverging colour because the sign is the point: a gene where the two
    pipelines anti-correlate is a different statement from a weak one.
    """
    sub = by_gene.dropna(subset=["rho"])
    if sub.empty:
        return None

    sub = sub.sort_values("rho")
    fig, ax = plt.subplots(figsize=(7.0, max(3.0, 0.28 * len(sub) + 1.5)))
    palette.apply_axis_style(ax)

    colours = [
        palette.DIVERGING_TIGHTER if r >= 0 else palette.DIVERGING_WEAKER
        for r in sub["rho"]
    ]
    positions = np.arange(len(sub))
    ax.barh(positions, sub["rho"], color=colours, height=0.62, linewidth=0)

    ax.set_yticks(positions)
    ax.set_yticklabels(sub["gene"], fontsize=8)
    ax.axvline(0, color=palette.GRID, linewidth=2, zorder=0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Spearman ρ between Δ PLANTS and Δ Boltz-2", fontsize=10)
    ax.set_title(
        "Agreement per gene", fontsize=12, loc="left", pad=12
    )

    # Direct-label n on each bar rather than adding a second axis for it.
    for y, (rho, n) in enumerate(zip(sub["rho"], sub["n"])):
        offset = 0.03 if rho >= 0 else -0.03
        ax.text(
            rho + offset, y, f"n={int(n)}",
            va="center",
            ha="left" if rho >= 0 else "right",
            fontsize=7,
            color=palette.TEXT_SECONDARY,
        )

    fig.tight_layout()
    return _save(fig, path)
