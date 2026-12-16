#!/usr/bin/env python3
"""Render the consensus figures.

    python scripts/make_figures.py --consensus Results/consensus.csv --out Results/Figures

Produces ``agreement_scatter.png``, ``correlation_by_gene.png`` and one
``heatmaps/<GENE>.png`` per gene.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus.figures import (  # noqa: E402
    plot_agreement_scatter,
    plot_correlation_by_gene,
    plot_paired_heatmaps,
)
from consensus.stats import correlation_by  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--consensus", type=Path, default=Path("Results/consensus.csv"))
    parser.add_argument("--out", type=Path, default=Path("Results/Figures"))
    parser.add_argument("--gene", action="append",
                        help="only this gene; repeatable")
    args = parser.parse_args()

    frame = pd.read_csv(args.consensus)
    args.out.mkdir(parents=True, exist_ok=True)

    written = []

    path = plot_agreement_scatter(frame, args.out / "agreement_scatter.png")
    if path:
        written.append(path)

    by_gene = correlation_by(frame, "gene")
    if not by_gene.empty:
        path = plot_correlation_by_gene(by_gene, args.out / "correlation_by_gene.png")
        if path:
            written.append(path)

    genes = args.gene or sorted(frame["gene"].dropna().unique())
    for gene in genes:
        path = plot_paired_heatmaps(
            frame, gene, args.out / "heatmaps" / f"{gene}.png"
        )
        if path:
            written.append(path)

    for path in written:
        print(f"wrote {path}")
    if not written:
        print("nothing to plot -- no comparable pairs in the consensus table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
