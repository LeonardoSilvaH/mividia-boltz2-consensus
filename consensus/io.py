"""Readers for the two pipelines' output CSVs.

Each reader validates the columns it needs, normalizes the join keys, and
returns a frame keyed on ``(gene, mutation, drug)``. Nothing here reaches into
either repository: the CSVs are the whole interface.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .keys import (
    is_wild_type,
    normalize_drug,
    normalize_gene,
    normalize_variant,
)

KEY = ["gene", "mutation", "drug"]

# MIVIDIA Analysis/03_compute_delta_scores/docking_summary.csv
MIVIDIA_REQUIRED = [
    "Protein",
    "Drug",
    "Mutation",
    "DeltaDockingScore",
]

MIVIDIA_OPTIONAL = [
    "WT_BestDockingScore",
    "Mut_BestDockingScore",
    "MatchStatus",
    "MatchMethod",
    "ResidueOverlap",
    "OverlapCoefficient",
    "SharedResidues",
    "SameProgram",
    "Distance",
    "WT_PocketRank",
    "Mut_PocketRank",
]

# boltz2 boltz2_work/deltas.csv
BOLTZ2_REQUIRED = [
    "gene",
    "variant",
    "drug",
    "delta_pred",
]

BOLTZ2_OPTIONAL = [
    "mut_pred",
    "wt_pred",
    "delta_kcal_per_mol",
    "mut_prob",
    "wt_prob",
    "delta_prob",
    "mut_confidence",
    "wt_confidence",
]

# How to get from "every matched pocket" to one row per triple.
#
# This is not a formatting choice. Delta = mutant - WT, so a rule that picks
# the pocket by one of those two terms selects on an arm of its own
# difference, and the surviving delta is biased away from zero in that arm's
# direction -- a winner's curse, with up to three candidate pockets per
# triple. MIVIDIA's docking_summary.csv is built with "mutant-best", so its
# deltas lean toward "the mutant binds more tightly" by construction.
#
# "wt-rank1" avoids this: the pocket detector's ranking is computed from the
# structure before any docking, so it cannot know either score. "median" also
# avoids it, by not optimising anything.
SELECTIONS = {"wt-rank1", "mutant-best", "wt-best", "median", "as-is"}

DEFAULT_SELECTION = "wt-rank1"

SELECTION_NOTES = {
    "wt-rank1": "the WT's top-ranked pocket (fpocket/p2rank), blind to both "
                "docking scores -- unbiased",
    "median":   "the pocket whose delta is the median for that triple -- "
                "unbiased, but mixes sites",
    "mutant-best": "the pocket where the MUTANT scored best; MIVIDIA's own "
                   "rule, and BIASED toward 'mutant binds tighter'",
    "wt-best":  "the pocket where the WILD TYPE scored best; the mirror "
                "bias, toward 'mutant binds weaker'",
    "as-is":    "no reduction; only valid for an already-unique table",
}

# MIVIDIA Analysis/02_matched_pockets/02_matched_pockets.csv, optional.
# One row per WT pocket, so a triple appears several times; the outcome that
# matters for the join is the best one the triple achieved.
STATUS_PRECEDENCE = ["Matched", "NotDocked", "Lost", "Unresolved"]


class SchemaError(ValueError):
    """A CSV is missing a column this layer cannot work without."""


def _require(frame: pd.DataFrame, columns: list[str], path: Path, what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise SchemaError(
            f"{what} at {path} is missing required column(s): "
            f"{', '.join(missing)}.\nFound: {', '.join(frame.columns)}"
        )


def _keep(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [c for c in columns if c in frame.columns]


def _normalize_mividia(path: Path) -> pd.DataFrame:
    """Shared reader for both of step 03's tables."""
    frame = pd.read_csv(path)
    _require(frame, MIVIDIA_REQUIRED, path, "MIVIDIA scores")

    out = frame[_keep(frame, MIVIDIA_REQUIRED + MIVIDIA_OPTIONAL)].copy()
    out["gene"] = out["Protein"].map(normalize_gene)
    out["mutation"] = [
        normalize_variant(g, m) for g, m in zip(out["gene"], out["Mutation"])
    ]
    out["drug"] = out["Drug"].map(normalize_drug)

    # A wild-type row here would mean step 03 compared the reference against
    # itself; it is not an error, but it has no place in a mutant-vs-WT join.
    out = out[out["mutation"].notna()].copy()

    out = out.drop(columns=["Protein", "Drug", "Mutation"])
    out = out.rename(
        columns={
            "DeltaDockingScore": "delta_plants",
            "WT_BestDockingScore": "wt_plants",
            "Mut_BestDockingScore": "mut_plants",
            "MatchStatus": "match_status",
            "MatchMethod": "match_method",
            "ResidueOverlap": "residue_overlap",
            "OverlapCoefficient": "overlap_coefficient",
            "SharedResidues": "shared_residues",
            "SameProgram": "same_program",
            "Distance": "pocket_distance",
            "WT_PocketRank": "wt_pocket_rank",
            "Mut_PocketRank": "mut_pocket_rank",
        }
    )
    return out


def load_mividia(path: Path, selection: str = DEFAULT_SELECTION) -> pd.DataFrame:
    """Load MIVIDIA scores, reduced to one row per (gene, mutation, drug).

    Step 03 writes two tables and they are not interchangeable:

    ``matched_pockets_scored.csv``
        every matched pocket, so a triple appears once per surviving pocket.
    ``docking_summary.csv``
        one row per triple, already reduced -- by the pocket where the
        **mutant** scored best.

    That reduction is a selection on one arm of the difference it feeds, so
    it is not neutral; see :data:`SELECTION_NOTES`. Pass the full table and a
    *selection* to choose a different rule. A file that is already unique per
    triple is returned untouched whatever *selection* says, because the
    choice was made before this repository saw it.
    """
    if selection not in SELECTIONS:
        raise ValueError(
            f"unknown pocket selection {selection!r}; "
            f"choose from {', '.join(sorted(SELECTIONS))}"
        )

    out = _normalize_mividia(path)
    out["n_matched_pockets"] = out.groupby(KEY)["delta_plants"].transform("size")

    if selection != "as-is" and out.duplicated(subset=KEY).any():
        out = _reduce_pockets(out, selection)

    _check_unique(out, path, "MIVIDIA scores")
    return out.set_index(KEY).sort_index()


def _reduce_pockets(out: pd.DataFrame, selection: str) -> pd.DataFrame:
    """Pick one pocket per triple. Every rule returns a real row, never a
    blend, so the pocket columns keep describing an actual pocket."""
    if selection == "mutant-best":
        ordered = out.sort_values("mut_plants")

    elif selection == "wt-best":
        ordered = out.sort_values("wt_plants")

    elif selection == "wt-rank1":
        # The pocket detector's own ranking (fpocket / p2rank confidence),
        # which knows nothing about either docking score.
        by = ["wt_pocket_rank"]
        ascending = [True]
        if "residue_overlap" in out.columns:
            by.append("residue_overlap")
            ascending.append(False)
        ordered = out.sort_values(by, ascending=ascending)

    elif selection == "median":
        middle = out.groupby(KEY)["delta_plants"].transform("median")
        ordered = out.assign(
            _distance=(out["delta_plants"] - middle).abs()
        ).sort_values("_distance")

    else:  # pragma: no cover -- guarded by the caller
        raise ValueError(selection)

    reduced = ordered.groupby(KEY, as_index=False).first()
    return reduced.drop(columns=[c for c in ("_distance",) if c in reduced])


def load_mividia_per_pocket(path: Path) -> pd.DataFrame:
    """Every matched pocket, keyed by (gene, mutation, drug, wt_pocket_rank).

    A different grain from the joined table: boltz2 has one number per
    triple, so this view broadcasts it across that triple's pockets. Useful
    for asking "does the co-folding delta match *any* matched pocket", and
    for seeing how much the answer depends on which pocket is chosen.
    """
    out = _normalize_mividia(path)
    if "wt_pocket_rank" not in out.columns:
        raise SchemaError(
            f"{path} has no WT_PocketRank, so it cannot be read per pocket. "
            "This is probably docking_summary.csv; pass "
            "matched_pockets_scored.csv instead."
        )
    out["n_matched_pockets"] = out.groupby(KEY)["delta_plants"].transform("size")
    return out.set_index(KEY + ["wt_pocket_rank"]).sort_index()


def load_boltz2(path: Path) -> pd.DataFrame:
    """Load boltz2's ``deltas.csv``.

    One row per (gene, variant, drug); wild-type rows are already excluded
    upstream, since the wild type is the subtrahend.
    """
    frame = pd.read_csv(path)
    _require(frame, BOLTZ2_REQUIRED, path, "boltz2 deltas")

    out = frame[_keep(frame, BOLTZ2_REQUIRED + BOLTZ2_OPTIONAL)].copy()
    out["gene"] = out["gene"].map(normalize_gene)
    out["mutation"] = [
        normalize_variant(g, v) for g, v in zip(out["gene"], out["variant"])
    ]
    out["drug"] = out["drug"].map(normalize_drug)
    out = out[out["mutation"].notna()].copy()
    out = out.drop(columns=["variant"])

    _check_unique(out, path, "boltz2 deltas")
    return out.set_index(KEY).sort_index()


def load_mividia_matched(path: Path) -> pd.DataFrame:
    """Load MIVIDIA's ``02_matched_pockets.csv`` and reduce it to one row.

    This file holds every WT pocket and its outcome, including the Lost and
    NotDocked ones that step 03 declines to score. Joining it back is what
    lets a missing docking score be reported as "the pocket is gone" rather
    than as "no data".
    """
    frame = pd.read_csv(path)
    _require(frame, ["Protein", "Drug", "Mutation", "MatchStatus"], path,
             "MIVIDIA matched pockets")

    out = frame.copy()
    out["gene"] = out["Protein"].map(normalize_gene)
    out["mutation"] = [
        normalize_variant(g, m) for g, m in zip(out["gene"], out["Mutation"])
    ]
    out["drug"] = out["Drug"].map(normalize_drug)
    out = out[out["mutation"].notna()].copy()

    rank = {s: i for i, s in enumerate(STATUS_PRECEDENCE)}
    out["_rank"] = out["MatchStatus"].map(rank).fillna(len(rank))

    best = (
        out.sort_values("_rank")
        .groupby(KEY, as_index=False)
        .first()
    )

    keep = {"MatchStatus": "pocket_outcome"}
    if "ResidueOverlap" in best.columns:
        keep["ResidueOverlap"] = "best_residue_overlap"

    best = best[KEY + list(keep)].rename(columns=keep)
    return best.set_index(KEY).sort_index()


def _check_unique(frame: pd.DataFrame, path: Path, what: str) -> None:
    duplicated = frame.duplicated(subset=KEY, keep=False)
    if not duplicated.any():
        return
    sample = (
        frame.loc[duplicated, KEY]
        .drop_duplicates()
        .head(5)
        .to_string(index=False)
    )
    raise SchemaError(
        f"{what} at {path} has more than one row for the same "
        f"(gene, mutation, drug). The join needs one.\nFirst few:\n{sample}"
    )


def load_ligand_atoms(path: Path) -> pd.DataFrame:
    """Optional heavy-atom counts per (gene, drug), from annotate_ligands.py.

    Boltz-2's affinity head was trained on ligands up to 56 heavy atoms and
    accepts up to 128. A delta from a ligand above that range is extrapolation
    and is much weaker evidence, so a disagreement there should not be read
    the same way as one inside the trained range.
    """
    frame = pd.read_csv(path)
    _require(frame, ["gene", "drug", "heavy_atoms"], path, "ligand atom counts")
    out = frame.copy()
    out["gene"] = out["gene"].map(normalize_gene)
    out["drug"] = out["drug"].map(normalize_drug)
    return (
        out[["gene", "drug", "heavy_atoms"]]
        .drop_duplicates(subset=["gene", "drug"])
        .set_index(["gene", "drug"])
        .sort_index()
    )


def load_site_overlap(path: Path) -> pd.DataFrame:
    """Optional site agreement per pair, from scripts/compare_sites.py.

    Answers the question the main join cannot: do the two deltas describe the
    same place on the protein? Without it, ``comparable`` means only that
    both pipelines produced a number for the same (gene, mutation, drug).

    Takes either evidence: residue overlap from ``compare_sites.py``, or
    ligand-centroid distance from ``compare_centroids.py``. They answer the
    same question from different directions, so a file carrying either (or
    both) is accepted, and the ``same_site`` column each writes is what
    ``build`` actually gates on.
    """
    frame = pd.read_csv(path)
    _require(frame, ["gene", "mutation", "drug"], path, "site overlap")

    evidence = {"overlap_coefficient", "centroid_distance", "same_site"}
    if not evidence & set(frame.columns):
        raise SchemaError(
            f"{path} has none of {', '.join(sorted(evidence))}, so it says "
            "nothing about whether the two pipelines mean the same site. "
            "Produce it with scripts/compare_sites.py or "
            "scripts/compare_centroids.py."
        )

    out = frame.copy()
    out["gene"] = out["gene"].map(normalize_gene)
    out["drug"] = out["drug"].map(normalize_drug)
    out["mutation"] = [
        normalize_variant(g, m) for g, m in zip(out["gene"], out["mutation"])
    ]
    out = out[out["mutation"].notna()]

    renames = {
        "overlap_coefficient": "site_overlap",
        "jaccard": "site_jaccard",
        "n_shared": "site_shared_residues",
        "n_boltz": "site_contact_residues",
        "n_mividia": "site_pocket_residues",
        "centroid_distance": "ligand_centroid_distance",
        "nearest_distance": "nearest_pose_distance",
        "plants_score": "site_pose_score",
    }
    out = out.rename(columns={k: v for k, v in renames.items() if k in out})

    keep = KEY + [
        c for c in (
            "same_site", "site_overlap", "site_jaccard",
            "site_shared_residues", "site_contact_residues",
            "site_pocket_residues", "ligand_centre_distance",
            "ligand_centroid_distance", "nearest_pose_distance",
            "site_pose_score", "pocket_rank", "pose",
            "superposition_rmsd", "n_superposed",
        ) if c in out.columns
    ]
    out = out[keep].drop_duplicates(subset=KEY)
    return out.set_index(KEY).sort_index()
