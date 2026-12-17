#!/usr/bin/env python3
"""How far apart are the two pipelines' ligands?

``compare_sites.py`` asks whether Boltz-2 put the drug among the residues
MIVIDIA's pocket is made of. This asks the sharper question: how many
angstroms separate Boltz-2's ligand from the PLANTS pose whose score became
MIVIDIA's delta. Both sides are then a ligand, not a ligand against a pocket
definition.

The MIVIDIA side costs nothing extra -- CoBDock already records every pose's
centroid in ``pose_data.json``, the same file steps 02 and 03 read.

    python scripts/compare_centroids.py \
        --pose-data   <cobdock results>/pocket_locations/pose_data.json \
        --results     ../boltz2-mutation-screening/boltz2_work/results.csv \
        --matched     ../MIVIDIA-project/Analysis/02_matched_pockets/02_matched_pockets.csv \
        --models-root ../boltz2-mutation-screening/data/consolidated_projects \
        --out         Results/centroid_distance.csv

The two structures live in unrelated frames -- CoBDock docks into the
AlphaFold model, Boltz-2 folds its own -- so the comparison is only
meaningful after superposing one onto the other. That is what
``--models-root`` is for, and why ``superposition_rmsd`` is reported beside
every distance: a bad superposition and a genuinely different site both
produce a large number, and only the RMSD tells them apart.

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
from consensus.poses import (  # noqa: E402
    PoseDataError,
    load_pose_centroids,
    nearest_pose,
    top_poses,
)
from consensus.sites import (  # noqa: E402
    DEFAULT_LOCAL_RADIUS,
    StructureError,
    StructureResolver,
    numbering_from_model,
    read_structure,
    superpose_local,
)

# Exploratory, and deliberately loose. A drug-sized ligand is itself ~5-10 A
# across, so two centroids within 6 A overlap substantially -- but this is a
# threshold for looking, not a claim about what counts as the same pose.
DEFAULT_MAX_DISTANCE = 6.0

MIN_SUPERPOSED = 20

# Above this, the two structures were never brought into register and no
# distance below it means anything.
SUSPECT_RMSD = 5.0

DEFAULT_TOP_POSES = 3


def find_model(root: Path, gene: str, variant: str) -> Path | None:
    directory = root / gene / variant
    if not directory.is_dir():
        return None
    pdbs = sorted(directory.glob("*.pdb"))
    if not pdbs:
        return None
    return next((p for p in pdbs if p.stem == "ranked_0"), pdbs[0])


def mutant_pocket_ranks(path: Path) -> dict:
    """``(gene, mutation, drug) -> [Mut_PocketRank, ...]``, best rank first.

    *Every* matched pocket, not one. Step 02 can match more than one pocket
    per pair, and reducing that to a single rank by keeping whichever row
    came last picks arbitrarily and says nothing about having done so.

    Mutant ranks, because a mutant Boltz-2 prediction belongs beside the
    mutant's pose. Using the WT rank would compare across arms of the delta.
    """
    frame = pd.read_csv(path)
    required = {"Protein", "Drug", "Mutation", "Mut_PocketRank"}
    if missing := required - set(frame.columns):
        raise SystemExit(
            f"{path} is missing column(s): {', '.join(sorted(missing))}"
        )

    out: dict[tuple[str, str, str], set[int]] = {}
    for _, row in frame.iterrows():
        gene = normalize_gene(row["Protein"])
        mutation = normalize_variant(gene, row["Mutation"])
        if mutation is None:
            continue
        try:
            rank = int(row["Mut_PocketRank"])
        except (TypeError, ValueError):
            continue
        out.setdefault((gene, mutation, normalize_drug(row["Drug"])),
                       set()).add(rank)
    return {key: sorted(ranks) for key, ranks in out.items()}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pose-data", type=Path, required=True,
                        help="CoBDock pocket_locations/pose_data.json")
    parser.add_argument("--results", type=Path, required=True,
                        help="boltz2 results.csv (needs the 'model' column)")
    parser.add_argument("--matched", type=Path, required=True,
                        help="02_matched_pockets.csv, for Mut_PocketRank")
    parser.add_argument("--models-root", type=Path, required=True,
                        help="consolidated_projects, for the reference frame")
    parser.add_argument("--out", type=Path,
                        default=Path("Results/centroid_distance.csv"))
    parser.add_argument("--top-poses", type=int, default=DEFAULT_TOP_POSES,
                        help="how many of the best-scoring poses in the "
                             "pocket count as MIVIDIA's answer "
                             f"(default {DEFAULT_TOP_POSES})")
    parser.add_argument("--radius", type=float, default=DEFAULT_LOCAL_RADIUS,
                        help="superpose on residues within this many A of "
                             f"the pocket (default {DEFAULT_LOCAL_RADIUS:g}); "
                             "0 superposes globally")
    parser.add_argument("--max-distance", type=float,
                        default=DEFAULT_MAX_DISTANCE,
                        help="angstroms at or below which the two ligands "
                             f"count as the same site (default {DEFAULT_MAX_DISTANCE})")
    args = parser.parse_args()

    for path in (args.pose_data, args.results, args.matched):
        if not path.exists():
            raise SystemExit(f"missing input: {path}")
    if not args.models_root.is_dir():
        raise SystemExit(f"missing models root: {args.models_root}")

    results = pd.read_csv(args.results)
    if "model" not in results.columns:
        raise SystemExit(
            f"{args.results} has no 'model' column, so there are no "
            "structures to read. Re-run boltz2/collect_results.py."
        )

    try:
        centroids = load_pose_centroids(args.pose_data)
    except PoseDataError as error:
        raise SystemExit(str(error))

    ranks = mutant_pocket_ranks(args.matched)
    resolve = StructureResolver(args.results)

    frame_cache: dict[tuple[str, str], tuple] = {}
    rows, skipped = [], {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for _, result in results.iterrows():
        gene = normalize_gene(result["gene"])
        mutation = normalize_variant(gene, result["variant"])
        if mutation is None:           # wild type: no MIVIDIA delta to match
            continue
        drug = normalize_drug(result["drug"])
        key = (gene, mutation, drug)

        pocket_ranks = ranks.get(key)
        if not pocket_ranks:
            skip("no matched mutant pocket")
            continue

        available = [
            rank for rank in pocket_ranks
            if centroids.get((gene, mutation, drug, rank))
        ]
        if not available:
            skip("pocket absent from pose_data.json")
            continue

        model_path = resolve(result.get("model"))
        if model_path is None:
            skip("no predicted structure")
            continue

        cache_key = (gene, str(result["variant"]))
        if cache_key not in frame_cache:
            model = find_model(args.models_root, gene, str(result["variant"]))
            if model is None:
                frame_cache[cache_key] = (None, None)
            else:
                try:
                    frame_cache[cache_key] = (
                        numbering_from_model(model),
                        read_structure(model, ligand_chain="").ca,
                    )
                except StructureError:
                    frame_cache[cache_key] = (None, None)

        mapping, reference = frame_cache[cache_key]
        if mapping is None:
            skip("no AlphaFold model for the reference frame")
            continue

        try:
            predicted = read_structure(model_path)
        except StructureError:
            skip("unreadable predicted structure")
            continue

        centroid = predicted.ligand_centroid()
        if centroid is None:
            skip("no ligand in the predicted structure")
            continue

        # Every matched pocket, each judged in its own local frame: the
        # superposition is centred on the pocket, so it cannot be shared.
        produced = 0
        for pocket_rank in available:
            poses = centroids[(gene, mutation, drug, pocket_rank)]
            top = top_poses(poses, args.top_poses)
            if not top:
                continue
            best = top[0]

            try:
                rotation, translation, rmsd, n_core, n_shared = superpose_local(
                    predicted.ca, reference, mapping=mapping,
                    centre=best.centre if args.radius > 0 else None,
                    radius=args.radius or DEFAULT_LOCAL_RADIUS,
                )
            except StructureError:
                continue

            moved = centroid @ rotation + translation
            distance = float(np.linalg.norm(moved - best.centre))
            top_pose, top_distance = nearest_pose(top, moved)
            near, near_distance = nearest_pose(poses, moved)

            produced += 1
            rows.append({
                "gene": gene,
                "mutation": mutation,
                "drug": drug,
                "pocket_rank": pocket_rank,
                "n_pockets": len(available),
                "pose": best.pose,
                "plants_score": best.score,
                "n_poses": len(poses),
                "centroid_distance": distance,
                "top_pose": top_pose.pose if top_pose else None,
                "top_distance": top_distance,
                "n_top": len(top),
                "nearest_pose": near.pose if near else None,
                "nearest_distance": near_distance,
                "superposition_rmsd": rmsd,
                "n_core": n_core,
                "n_superposed": n_shared,
                "same_site": top_distance <= args.max_distance,
            })

        if not produced:
            skip("could not superpose onto the model")

    if not rows:
        print("No pair could be compared.", file=sys.stderr)
        for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print(f"  {count:>6}  {reason}", file=sys.stderr)
        if skipped.get("no predicted structure") and resolve.misses:
            print(resolve.explain(), file=sys.stderr)
        return 1

    per_pocket = pd.DataFrame(rows).sort_values(
        ["gene", "mutation", "drug", "pocket_rank"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    per_pocket_path = args.out.with_name(f"{args.out.stem}_per_pocket.csv")
    per_pocket.to_csv(per_pocket_path, index=False)

    key = ["gene", "mutation", "drug"]

    # The pair-level answer: whichever matched pocket Boltz-2 came closest
    # to. This is selection on the outcome being measured -- the same
    # winner's curse as choosing a pocket by Mut_BestDockingScore -- so the
    # top-ranked pocket is reported beside it as the unselected baseline.
    out = (
        per_pocket.loc[per_pocket.groupby(key)["top_distance"].idxmin()]
        .sort_values(key)
        .reset_index(drop=True)
    )
    out.to_csv(args.out, index=False)

    first = (
        per_pocket.loc[per_pocket.groupby(key)["pocket_rank"].idxmin()]
        .reset_index(drop=True)
    )

    same = int(out["same_site"].sum())
    total = len(out)
    median_rmsd = out["superposition_rmsd"].median()

    print(f"Wrote {args.out} ({total} pairs)")
    print(f"  and  {per_pocket_path} ({len(per_pocket)} pocket comparisons).")
    multi = int((out["n_pockets"] > 1).sum())
    print(
        f"  {multi} of {total} pairs had more than one matched pocket "
        f"(up to {int(per_pocket['n_pockets'].max())})."
    )
    print(
        f"  {same} of {total} put the ligand within {args.max_distance:g} A "
        f"of one of MIVIDIA's top {args.top_poses} poses, in any matched "
        f"pocket ({total - same} further away, excluded from 'comparable')."
    )
    print(
        f"  {int(first['same_site'].sum())} of {total} do so in the "
        f"top-ranked pocket alone -- the number not selected on the answer."
    )
    print(f"  median distance, best pose   {out['centroid_distance'].median():.2f} A")
    print(f"  median distance, top {args.top_poses:<2d}      {out['top_distance'].median():.2f} A")
    print(f"  median distance, any pose    {out['nearest_distance'].median():.2f} A")
    print(f"  median superposition RMSD    {median_rmsd:.2f} A"
          f"   (on {out['n_core'].median():.0f} of {out['n_superposed'].median():.0f} residues)")

    # Read this before anything else. A fit this poor means the two
    # structures were never in register, and every distance above is a
    # measure of that failure rather than of the biology.
    if median_rmsd > SUSPECT_RMSD:
        print(
            f"\n  WARNING: median superposition RMSD is {median_rmsd:.1f} A. "
            f"The two structures are not in register, so the distances above "
            f"say nothing about the sites. Try a smaller --radius, and check "
            f"that --models-root holds the models CoBDock docked into.",
            file=sys.stderr,
        )

    poor = out[out["n_core"] < MIN_SUPERPOSED]
    if len(poor):
        print(
            f"  WARNING: {len(poor)} pair(s) superposed on fewer than "
            f"{MIN_SUPERPOSED} residues; their distances mean little.",
            file=sys.stderr,
        )
    if same == 0:
        print(
            "  WARNING: no pair agreed. Before concluding the pipelines "
            "disagree, check that --models-root holds the same models "
            "CoBDock docked into -- a frame mismatch looks exactly like this.",
            file=sys.stderr,
        )
    if skipped:
        print("Skipped:", file=sys.stderr)
        for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print(f"  {count:>6}  {reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
