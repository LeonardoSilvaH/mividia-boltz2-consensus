#!/usr/bin/env python3
"""Join MIVIDIA and boltz2 into one consensus table.

    python scripts/build_consensus.py \
        --mividia  ../MIVIDIA-project/Analysis/03_compute_delta_scores/docking_summary.csv \
        --boltz2   ../boltz2-mutation-screening/boltz2_work/deltas.csv \
        --matched  ../MIVIDIA-project/Analysis/02_matched_pockets/02_matched_pockets.csv \
        --out      Results

Writes ``Results/consensus.csv``, one row per (gene, mutation, drug), and
prints the agreement breakdown. Exits non-zero if the two inputs share no
pairs at all, which almost always means a key convention drifted rather than
that the pipelines disagree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus import (  # noqa: E402
    DEFAULT_SELECTION,
    SELECTION_NOTES,
    SELECTIONS,
    Thresholds,
    build,
    load_boltz2,
    load_ligand_atoms,
    load_mividia,
    load_mividia_matched,
    load_mividia_per_pocket,
    load_site_overlap,
    order_columns,
)
from consensus.build import build_per_pocket  # noqa: E402
from consensus.build import DEFAULT_PLANTS_EPS, DEFAULT_PRED_EPS  # noqa: E402
from consensus.stats import agreement_counts  # noqa: E402


# Each input, and what has to have happened for it to exist. A missing file
# here is almost always "that pipeline has not been run on this machine yet"
# rather than a typo, and the two look identical in a FileNotFoundError.
PRODUCED_BY = {
    "mividia": (
        "MIVIDIA docking_summary.csv",
        "MIVIDIA-project: python Scripts/03_compute_delta_scores.py\n"
        "      which needs 01_align_structures.py and 02_match_pockets.py first,\n"
        "      and those need a CoBDock results folder ($MIVIDIA_RESULTS).",
    ),
    "boltz2": (
        "boltz2 deltas.csv",
        "boltz2-mutation-screening: python boltz2/collect_results.py\n"
        "      which needs a completed GPU run (bash boltz2/run_boltz.sh).",
    ),
    "matched": (
        "MIVIDIA 02_matched_pockets.csv",
        "MIVIDIA-project: python Scripts/02_match_pockets.py",
    ),
    "ligand_atoms": (
        "ligand atom counts",
        "this repository: python scripts/annotate_ligands.py",
    ),
    "site_overlap": (
        "binding-site overlap",
        "this repository: python scripts/compare_sites.py, or\n"
        "        scripts/compare_centroids.py",
    ),
}

# Neither pipeline commits its outputs -- MIVIDIA gitignores the CoBDock
# result folders, boltz2 gitignores boltz2_work/ and boltz2_out/. So cloning
# both repositories onto a new machine never brings the inputs this script
# needs, which is the single most likely reason to land here.
NOT_IN_GIT = """
Note: neither pipeline keeps its outputs in git (MIVIDIA gitignores the
CoBDock result folders; boltz2 gitignores boltz2_work/ and boltz2_out/), so a
fresh clone never carries them. They have to be produced on this machine or
copied to it.

MIVIDIA's steps 02 and 03 read only four files out of the CoBDock folder:

    pocket_locations/top_3_pockets.json
    pocket_locations/pose_data.json
    docking/fpocket_data.json
    docking/p2rank_data.json

That is about 10 MB, against ~7 GB for the whole folder -- so copying just
those four is usually the fastest way to get the pipeline running here:

    rsync -av --relative \\
      <source>/./pocket_locations/top_3_pockets.json \\
      <source>/./pocket_locations/pose_data.json \\
      <source>/./docking/fpocket_data.json \\
      <source>/./docking/p2rank_data.json \\
      <dest>/cobdock_results/

then point MIVIDIA at it:  export MIVIDIA_RESULTS=<dest>/cobdock_results
"""


def check_inputs(args) -> str:
    """Report every missing input at once, with what produces each.

    Checked up front rather than on open, so one run tells you everything
    that is missing instead of one file per attempt.
    """
    problems = []
    for name, (label, producer) in PRODUCED_BY.items():
        path = getattr(args, name, None)
        if path is None or path.exists():
            continue
        problems.append(f"  {label}\n    not found: {path}\n    produced by: {producer}")

    if not problems:
        return ""

    return (
        "ERROR: missing input file(s).\n\n"
        + "\n\n".join(problems)
        + "\n"
        + NOT_IN_GIT
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mividia", type=Path, required=True,
                        help="MIVIDIA docking_summary.csv")
    parser.add_argument("--boltz2", type=Path, required=True,
                        help="boltz2 deltas.csv")
    parser.add_argument("--matched", type=Path,
                        help="MIVIDIA 02_matched_pockets.csv, to label the "
                             "pairs step 03 declined to score")
    parser.add_argument("--ligand-atoms", type=Path,
                        help="ligand_atoms.csv from annotate_ligands.py")
    parser.add_argument("--site-overlap", type=Path,
                        help="site_overlap.csv from compare_sites.py, or "
                             "centroid_distance.csv from compare_centroids.py. "
                             "Without it, nothing checks that the two deltas "
                             "describe the same place on the protein.")
    parser.add_argument("--out", type=Path, default=Path("Results"))
    parser.add_argument(
        "--pocket-selection", choices=sorted(SELECTIONS),
        default=DEFAULT_SELECTION,
        help="which matched pocket represents a pair, when the MIVIDIA file "
             "holds more than one. Only applies to "
             "matched_pockets_scored.csv; docking_summary.csv is already "
             f"reduced. Default: {DEFAULT_SELECTION}",
    )
    parser.add_argument("--plants-eps", type=float, default=DEFAULT_PLANTS_EPS,
                        help="below this, a Δ PLANTS score is called neutral "
                             f"(default {DEFAULT_PLANTS_EPS})")
    parser.add_argument("--pred-eps", type=float, default=DEFAULT_PRED_EPS,
                        help="below this, a Δ log10(IC50) is called neutral "
                             f"(default {DEFAULT_PRED_EPS})")
    args = parser.parse_args()

    if missing := check_inputs(args):
        print(missing, file=sys.stderr)
        return 2

    mividia = load_mividia(args.mividia, selection=args.pocket_selection)
    boltz2 = load_boltz2(args.boltz2)
    matched = load_mividia_matched(args.matched) if args.matched else None
    atoms = load_ligand_atoms(args.ligand_atoms) if args.ligand_atoms else None
    sites = load_site_overlap(args.site_overlap) if args.site_overlap else None

    print(f"MIVIDIA : {len(mividia):>6} scored pairs   {args.mividia}")
    print(f"boltz2  : {len(boltz2):>6} scored pairs   {args.boltz2}")
    if matched is not None:
        print(f"pockets : {len(matched):>6} pairs with an outcome")

    # Say out loud which pocket each delta came from, because the choice
    # moves the numbers and is invisible in the output otherwise.
    multi = mividia["n_matched_pockets"] > 1
    if multi.any():
        print(f"\npocket  : {args.pocket_selection} -- "
              f"{SELECTION_NOTES[args.pocket_selection]}")
        print(f"          {int(multi.sum())} of {len(mividia)} pairs had more "
              "than one matched pocket to choose from")
    else:
        print("\npocket  : one matched pocket per pair, so the selection "
              "rule changes nothing here.")
        print("          (if this is docking_summary.csv, the choice was "
              "already made upstream by MIVIDIA's own 'mutant-best' rule;\n"
              "           pass matched_pockets_scored.csv to choose here)")

    shared = mividia.index.intersection(boltz2.index)
    print(f"shared  : {len(shared):>6} pairs in both")

    if len(shared) == 0:
        print(
            "\nERROR: the two tables share no (gene, mutation, drug) at all.\n"
            "That is a key mismatch, not a scientific result. Check a few "
            "keys on each side:\n"
            f"  MIVIDIA: {list(mividia.index[:3])}\n"
            f"  boltz2 : {list(boltz2.index[:3])}",
            file=sys.stderr,
        )
        return 1

    frame = order_columns(
        build(
            mividia,
            boltz2,
            matched=matched,
            ligand_atoms=atoms,
            sites=sites,
            thresholds=Thresholds(
                plants_eps=args.plants_eps, pred_eps=args.pred_eps
            ),
        )
    )

    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "consensus.csv"
    frame.to_csv(destination, index=False)

    print(f"\nwrote {len(frame)} rows to {destination}\n")
    counts = agreement_counts(frame)
    for _, row in counts.iterrows():
        print(f"  {row['agreement']:<20} {row['pairs']:>6}  {row['share']:6.1%}")

    if sites is None:
        print("\nsite    : not checked. Nothing here verifies the two deltas "
              "describe the\n          same site; run scripts/compare_sites.py or "
              "scripts/compare_centroids.py "
              "and pass --site-overlap.")
    else:
        known = frame["same_site"].notna()
        same = (frame["same_site"] == True).sum()  # noqa: E712
        print(f"\nsite    : {same} of {int(known.sum())} checked pairs put the "
              "ligand in the same site")
        differing = int(known.sum()) - int(same)
        if differing:
            print(f"          {differing} pairs disagree about the site and are "
                  "excluded from 'comparable'")

    suspect = frame["suspect_model"].notna().sum()
    if suspect:
        print(f"\n{suspect} rows come from a mutant model qc_structures.py "
              "flags as not a clean single substitution; they are labelled in "
              "suspect_model and excluded from 'comparable'.")

    # When every pocket was available, also keep the unreduced view, so the
    # question "how much did the selection rule decide?" has an answer
    # without rerunning anything.
    if multi.any():
        per_pocket = build_per_pocket(
            load_mividia_per_pocket(args.mividia),
            boltz2,
            thresholds=Thresholds(
                plants_eps=args.plants_eps, pred_eps=args.pred_eps
            ),
        )
        pocket_path = args.out / "consensus_per_pocket.csv"
        per_pocket.to_csv(pocket_path, index=False)
        print(f"\nwrote {len(per_pocket)} pocket rows to {pocket_path}")

        split = (
            per_pocket.drop_duplicates(subset=["gene", "mutation", "drug"])
            ["pockets_disagree"]
            .fillna(False)
        )
        if split.any():
            print(f"  {int(split.sum())} of {len(split)} pairs have matched "
                  "pockets that point in OPPOSITE directions.")
            print("  For those, no single-pocket delta represents the pair, "
                  "whichever rule picked it.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
