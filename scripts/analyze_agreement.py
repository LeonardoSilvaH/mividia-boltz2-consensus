#!/usr/bin/env python3
"""Report how far the two pipelines agree, and where they do not.

    python scripts/analyze_agreement.py --consensus Results/consensus.csv --out Results

Writes ``correlation_by_gene.csv``, ``overlap_vs_agreement.csv``,
``disagreements.csv`` and ``pocket_lost_but_predicted.csv``, and prints the
headline numbers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus.stats import (  # noqa: E402
    agreement_counts,
    correlation,
    correlation_by,
    disagreements,
    overlap_vs_agreement,
    pocket_lost_but_predicted,
    sign_concordance,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--consensus", type=Path, default=Path("Results/consensus.csv"))
    parser.add_argument("--out", type=Path, default=Path("Results"))
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    frame = pd.read_csv(args.consensus)
    args.out.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("Agreement between MIVIDIA (docking) and Boltz-2 (co-folding)")
    print("=" * 68)

    counts = agreement_counts(frame)
    counts.to_csv(args.out / "agreement_counts.csv", index=False)
    print("\nPairs by category")
    for _, row in counts.iterrows():
        print(f"  {row['agreement']:<20} {row['pairs']:>6}  {row['share']:6.1%}")

    overall = correlation(frame)
    print("\nRank correlation (comparable pairs only)")
    print(f"  n            {overall['n']}")
    print(f"  Spearman rho {overall['rho']:.3f}")
    print(f"  p            {overall['p_value']:.3g}")

    concordance = sign_concordance(frame)
    print("\nDirection agreement (neutral pairs excluded)")
    print(f"  n            {concordance['n']}")
    if concordance["n"]:
        print(f"  agree        {concordance['agree']}  ({concordance['rate']:.1%})")
        print(f"  kappa        {concordance['kappa']:.3f}")
        print(f"  p vs chance  {concordance['p_value']:.3g}")
        print()
        print(concordance["table"].to_string())

    by_gene = correlation_by(frame, "gene")
    if not by_gene.empty:
        by_gene.to_csv(args.out / "correlation_by_gene.csv", index=False)
        print(f"\nPer gene (written to {args.out / 'correlation_by_gene.csv'})")
        print(by_gene.to_string(index=False))

    overlap = overlap_vs_agreement(frame)
    if not overlap.empty:
        overlap.to_csv(args.out / "overlap_vs_agreement.csv", index=False)
        print("\nAgreement by MIVIDIA's residue overlap")
        print("(independent evidence on where MIN_RESIDUE_OVERLAP belongs)")
        print(overlap.to_string(index=False))

    conflicts = disagreements(frame, top=args.top)
    if not conflicts.empty:
        conflicts.to_csv(args.out / "disagreements.csv", index=False)
        print(f"\nStrongest disagreements (top {len(conflicts)})")
        print(conflicts.to_string(index=False))

    lost = pocket_lost_but_predicted(frame, top=args.top)
    if not lost.empty:
        lost.to_csv(args.out / "pocket_lost_but_predicted.csv", index=False)
        print(f"\nBoltz-2 predicts tighter binding in a pocket MIVIDIA lost "
              f"(top {len(lost)})")
        print(lost.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
