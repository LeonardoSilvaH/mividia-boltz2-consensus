#!/usr/bin/env python3
"""Check that the two pipelines are describing the same binding site.

The join matches pairs by (gene, mutation, drug) and then compares two
deltas. Nothing in it checks that those deltas refer to the same place on the
protein -- MIVIDIA's belongs to a named pocket, Boltz-2's to wherever the
model put the ligand. Agreement between numbers about different sites is
worth nothing, and looks identical to the real thing.

This recovers Boltz-2's site from the structure it predicted (the protein
residues its ligand touches) and measures it against MIVIDIA's pocket-lining
residues for the same pair.

    python scripts/compare_sites.py \
        --results        ../boltz2-mutation-screening/boltz2_work/results.csv \
        --pocket-residues ../MIVIDIA-project/Analysis/02_matched_pockets/02_pocket_residues.csv \
        --models-root    ../boltz2-mutation-screening/data/consolidated_projects \
        --matched        ../MIVIDIA-project/Analysis/02_matched_pockets/02_matched_pockets.csv \
        --out            Results/site_overlap.csv

``--models-root`` is not optional in practice: Boltz-2 numbers its output
1..N over the sequence it folded, while MIVIDIA's pockets carry the AlphaFold
model's numbering. The models are what maps one to the other, and without
them every comparison would come back near zero -- which would read as "the
two pipelines disagree about the site" rather than as a units error.

Feed the result back with ``build_consensus.py --site-overlap``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus.keys import normalize_drug, normalize_gene, normalize_variant  # noqa: E402
from consensus.sites import (  # noqa: E402
    DEFAULT_CUTOFF,
    StructureError,
    StructureResolver,
    centre_distance,
    contact_residues,
    numbering_from_model,
    overlap,
    read_structure,
    renumber,
    superpose,
)

# A contact shell is tighter than a detected pocket, so the overlap
# coefficient (shared / smaller set) is the fair measure and Jaccard is kept
# for reference. Half the smaller set is a deliberately forgiving default.
DEFAULT_MIN_OVERLAP = 0.5


def find_model(root: Path, gene: str, variant: str) -> Path | None:
    directory = root / gene / variant
    if not directory.is_dir():
        return None
    pdbs = sorted(directory.glob("*.pdb"))
    if not pdbs:
        return None
    return next((p for p in pdbs if p.stem == "ranked_0"), pdbs[0])


def mividia_pocket_residues(path: Path) -> pd.DataFrame:
    """Mutant-side pocket residues per (gene, mutation, drug, pocket).

    Role is Shared / WTOnly / MutantOnly, so the residues lining the *mutant*
    pocket -- the one Boltz-2's mutant structure should be compared against
    -- are Shared plus MutantOnly. Using every role would quietly compare the
    mutant's ligand against the wild type's pocket.
    """
    frame = pd.read_csv(path)
    required = {"Protein", "Drug", "Mutation", "Residue", "Role"}
    if missing := required - set(frame.columns):
        raise SystemExit(
            f"{path} is missing column(s): {', '.join(sorted(missing))}"
        )

    frame = frame[frame["Role"].isin(["Shared", "MutantOnly"])].copy()
    frame["gene"] = frame["Protein"].map(normalize_gene)
    frame["mutation"] = [
        normalize_variant(g, m) for g, m in zip(frame["gene"], frame["Mutation"])
    ]
    frame["drug"] = frame["Drug"].map(normalize_drug)
    frame = frame[frame["mutation"].notna()]

    rank = "WT_PocketRank" if "WT_PocketRank" in frame.columns else None
    keys = ["gene", "mutation", "drug"] + ([rank] if rank else [])
    grouped = frame.groupby(keys)["Residue"].apply(lambda s: set(s.astype(int)))
    return grouped.reset_index(name="residues")


def pocket_centres(path: Path) -> dict:
    frame = pd.read_csv(path)
    if not {"WT_X", "WT_Y", "WT_Z"} <= set(frame.columns):
        return {}
    out = {}
    for _, row in frame.iterrows():
        gene = normalize_gene(row["Protein"])
        mutation = normalize_variant(gene, row["Mutation"])
        if mutation is None:
            continue
        key = (gene, mutation, normalize_drug(row["Drug"]),
               row.get("WT_PocketRank"))
        out[key] = np.array([row["WT_X"], row["WT_Y"], row["WT_Z"]], dtype=float)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", type=Path, required=True,
                        help="boltz2 results.csv (needs the 'model' column)")
    parser.add_argument("--pocket-residues", type=Path, required=True,
                        help="MIVIDIA 02_pocket_residues.csv")
    parser.add_argument("--models-root", type=Path, required=True,
                        help="consolidated_projects, for residue numbering")
    parser.add_argument("--matched", type=Path,
                        help="02_matched_pockets.csv, for pocket centres")
    parser.add_argument("--out", type=Path, default=Path("Results/site_overlap.csv"))
    parser.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF,
                        help=f"contact distance in A (default {DEFAULT_CUTOFF})")
    parser.add_argument("--min-overlap", type=float, default=DEFAULT_MIN_OVERLAP,
                        help="overlap coefficient at or above which the two "
                             f"sites count as the same (default {DEFAULT_MIN_OVERLAP})")
    args = parser.parse_args()

    results = pd.read_csv(args.results)
    if "model" not in results.columns:
        raise SystemExit(
            f"{args.results} has no 'model' column, so there are no structures "
            "to read. Re-run boltz2/collect_results.py."
        )

    pockets = mividia_pocket_residues(args.pocket_residues)
    centres = pocket_centres(args.matched) if args.matched else {}
    rank_column = next(
        (c for c in pockets.columns if c.endswith("PocketRank")), None
    )

    # One AlphaFold model per variant, read once: the numbering map and the
    # reference frame are both per-variant, not per-drug.
    numbering_cache: dict[tuple[str, str], list[int] | None] = {}
    frame_cache: dict[tuple[str, str], dict] = {}

    resolve = StructureResolver(args.results)

    rows, skipped = [], {}

    for _, result in results.iterrows():
        gene = normalize_gene(result["gene"])
        mutation = normalize_variant(gene, result["variant"])
        if mutation is None:          # wild type: no MIVIDIA delta to match
            continue
        drug = normalize_drug(result["drug"])

        model_path = resolve(result.get("model"))
        if model_path is None:
            skipped["no predicted structure"] = skipped.get(
                "no predicted structure", 0) + 1
            continue

        candidates = pockets[
            (pockets["gene"] == gene)
            & (pockets["mutation"] == mutation)
            & (pockets["drug"] == drug)
        ]
        if candidates.empty:
            skipped["no MIVIDIA pocket"] = skipped.get("no MIVIDIA pocket", 0) + 1
            continue

        cache_key = (gene, str(result["variant"]))
        if cache_key not in numbering_cache:
            model = find_model(args.models_root, gene, str(result["variant"]))
            if model is None:
                numbering_cache[cache_key] = None
                frame_cache[cache_key] = {}
            else:
                try:
                    numbering_cache[cache_key] = numbering_from_model(model)
                    frame_cache[cache_key] = read_structure(model, ligand_chain="").ca
                except StructureError:
                    numbering_cache[cache_key] = None
                    frame_cache[cache_key] = {}

        mapping = numbering_cache[cache_key]
        if mapping is None:
            skipped["no AlphaFold model for numbering"] = skipped.get(
                "no AlphaFold model for numbering", 0) + 1
            continue

        try:
            predicted = read_structure(model_path)
            boltz_residues = renumber(
                contact_residues(predicted, args.cutoff), mapping
            )
        except StructureError as error:
            skipped[str(error)] = skipped.get(str(error), 0) + 1
            continue

        # Coordinates, as a second opinion: put the predicted ligand into the
        # AlphaFold frame and measure to the pocket centre.
        distance_to_centre, rmsd = float("nan"), float("nan")
        reference = frame_cache.get(cache_key) or {}
        if centres and reference:
            try:
                rotation, translation, rmsd = superpose(
                    predicted.ca, reference, mapping
                )
                centroid = predicted.ligand_centroid()
                if centroid is not None:
                    centroid = centroid @ rotation + translation
            except StructureError:
                centroid = None
        else:
            centroid = None

        for _, pocket in candidates.iterrows():
            rank = pocket[rank_column] if rank_column else None
            measures = overlap(boltz_residues, pocket["residues"])

            if centroid is not None:
                distance_to_centre = centre_distance(
                    centroid, centres.get((gene, mutation, drug, rank))
                )

            rows.append(
                {
                    "gene": gene,
                    "mutation": mutation,
                    "drug": drug,
                    "wt_pocket_rank": rank,
                    **measures,
                    "ligand_centre_distance": distance_to_centre,
                    "superposition_rmsd": rmsd,
                }
            )

    if not rows:
        print("no pairs could be compared.", file=sys.stderr)
        for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print(f"  {count:>6}  {reason}", file=sys.stderr)
        return 1

    frame = pd.DataFrame(rows)
    frame["same_site"] = frame["overlap_coefficient"] >= args.min_overlap

    # One row per pair: the best-matching pocket is the one that decides
    # whether Boltz-2 found a site MIVIDIA also scored.
    best = (
        frame.sort_values("overlap_coefficient", ascending=False)
        .groupby(["gene", "mutation", "drug"], as_index=False)
        .first()
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best.to_csv(args.out, index=False)
    per_pocket = args.out.with_name(args.out.stem + "_per_pocket.csv")
    frame.to_csv(per_pocket, index=False)

    print(f"wrote {len(best)} pairs to {args.out}")
    print(f"wrote {len(frame)} pair-pocket rows to {per_pocket}\n")

    agree = int(best["same_site"].sum())
    print(f"  same site      {agree:>6}  {agree / len(best):6.1%}  "
          f"(overlap coefficient >= {args.min_overlap})")
    print(f"  different site {len(best) - agree:>6}  "
          f"{1 - agree / len(best):6.1%}")
    print(f"\n  median overlap coefficient : {best['overlap_coefficient'].median():.2f}")
    print(f"  median Jaccard             : {best['jaccard'].median():.2f}")
    print(f"  median shared residues     : {best['n_shared'].median():.0f}"
          f"  (of {best['n_boltz'].median():.0f} contact, "
          f"{best['n_mividia'].median():.0f} pocket)")

    finite = best["ligand_centre_distance"].dropna()
    if not finite.empty:
        print(f"  median centroid-to-pocket  : {finite.median():.1f} A"
              f"  ({len(finite)} pairs)")

    if skipped:
        print("\nnot compared:")
        for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print(f"  {count:>6}  {reason}")

    if agree == 0:
        print(
            "\nWARNING: no pair shares a site. Before reading that as "
            "disagreement,\ncheck the numbering: it is what a broken "
            "residue mapping looks like.",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
