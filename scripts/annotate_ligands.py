#!/usr/bin/env python3
"""Count heavy atoms per ligand, so extrapolated affinities can be flagged.

Boltz-2's affinity head was trained on ligands up to 56 heavy atoms and
accepts up to 128. A delta predicted for a larger ligand is extrapolation, and
a disagreement there is much weaker evidence than one inside the trained
range -- so it should not be read the same way, and the consensus table needs
to know which is which.

    python scripts/annotate_ligands.py \
        --root ../boltz2-mutation-screening/data/consolidated_projects \
        --out  Results/ligand_atoms.csv

Needs RDKit; everything else in this repository does not, which is why this is
a separate optional step rather than part of the join.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus.keys import normalize_drug, normalize_gene  # noqa: E402

RECOMMENDED = 56
LIMIT = 128


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, required=True,
                        help="consolidated_projects directory")
    parser.add_argument("--out", type=Path, default=Path("Results/ligand_atoms.csv"))
    args = parser.parse_args()

    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        print("RDKit is required for this step: pip install rdkit", file=sys.stderr)
        return 2

    RDLogger.DisableLog("rdApp.*")

    rows = []
    unreadable = []
    for gene_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
        for sdf in sorted(gene_dir.glob("*.sdf")):
            molecule = next(
                iter(Chem.SDMolSupplier(str(sdf), removeHs=True)), None
            )
            if molecule is None:
                unreadable.append(f"{gene_dir.name}/{sdf.name}")
                continue
            rows.append(
                {
                    "gene": normalize_gene(gene_dir.name),
                    "drug": normalize_drug(sdf.stem),
                    "heavy_atoms": molecule.GetNumHeavyAtoms(),
                }
            )

    if not rows:
        print(f"no ligands found under {args.root}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["gene", "drug", "heavy_atoms"])
        writer.writeheader()
        writer.writerows(rows)

    over = sum(1 for r in rows if r["heavy_atoms"] > RECOMMENDED)
    blocked = sum(1 for r in rows if r["heavy_atoms"] > LIMIT)

    print(f"wrote {len(rows)} gene/drug rows to {args.out}")
    print(f"  {over} above the {RECOMMENDED}-atom training range (extrapolation)")
    print(f"  {blocked} above the {LIMIT}-atom affinity limit")
    if unreadable:
        print(f"  {len(unreadable)} unreadable: {', '.join(unreadable[:5])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
