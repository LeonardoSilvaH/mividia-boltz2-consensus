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


def load_mividia(path: Path) -> pd.DataFrame:
    """Load MIVIDIA's ``docking_summary.csv``.

    One row per (protein, drug, mutation): step 03 already reduced to the
    best-scoring matched pocket. Only Matched pockets reach this file at all,
    which is the point of the pipeline rather than a gap -- see
    :func:`load_mividia_matched` to recover the pockets it dropped.
    """
    frame = pd.read_csv(path)
    _require(frame, MIVIDIA_REQUIRED, path, "MIVIDIA docking summary")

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

    _check_unique(out, path, "MIVIDIA docking summary")
    return out.set_index(KEY).sort_index()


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
