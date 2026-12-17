"""Join the two pipelines and classify where they agree.

The join is an outer join on (gene, mutation, drug), deliberately: the rows
that fail to join are the interesting ones. boltz2 returns a number for every
pair it folds, while MIVIDIA refuses to score a pair whose pocket it could not
match between wild type and mutant. So a pair present on one side only is not
missing data -- it is one pipeline declining to answer, and which one declined
says something different in each direction.

Agreement is reported as a **category, not a combined score**. The two deltas
are not commensurable: PLANTS CHEMPLP is in arbitrary scoring-function units,
Boltz-2's is log10(IC50/uM). They can be rank-correlated and their signs can be
compared, but averaging them would invent a quantity that does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .io import KEY
from .keys import looks_like_substitution, suspect_reason

# Both pipelines use the same sign convention, which is lucky and load-bearing:
#   PLANTS CHEMPLP  -- more negative is a better pose
#   Boltz-2         -- log10(IC50 in uM), lower is tighter
# so in both columns a NEGATIVE delta means the mutant binds MORE TIGHTLY than
# the wild type. Nothing is flipped anywhere in this repository. If either
# upstream ever changes convention, every category below inverts silently --
# which is why this comment is here and why test_build.py pins the signs.
TIGHTER = "tighter"
WEAKER = "weaker"
NEUTRAL = "neutral"

# Deadbands: below these, a delta is not called a direction. Both are
# overridable on the command line, because the right value is a property of
# the run rather than of this code.
#
# PLANTS, measured from CoBDock's own pose_data.json across the two results
# sets in MIVIDIA-project (11,400 poses, 1,140 pockets each):
#
#   total_score          -40 to -115, median -68
#   |delta| median       7.8 (results_semifinal) / 3.8 (KRAS_MYC_results)
#   eps = 1.0 silences   6.9%                    / 15.3%  of pairs
#
# So 1.0 is a light touch against a score that ranges over ~75 units -- it
# removes only the smallest differences, and both runs agree it is well
# inside the bulk of the distribution. Those deltas were taken by lining up
# pocket *ids*, not by MIVIDIA's residue matching, so they size the scale;
# they are not themselves a result.
#
# Boltz-2: 0.1 log10 units is a ~26% change in IC50 (10**0.1 = 1.26).
#
# Neither number is a noise floor in the strict sense -- that would need
# replicate runs of the same complex, which neither pipeline currently does.
DEFAULT_PLANTS_EPS = 1.0
DEFAULT_PRED_EPS = 0.1

# Boltz-2's affinity head: trained to 56 heavy atoms, accepts up to 128.
AFFINITY_RECOMMENDED_ATOMS = 56


@dataclass(frozen=True)
class Thresholds:
    plants_eps: float = DEFAULT_PLANTS_EPS
    pred_eps: float = DEFAULT_PRED_EPS
    low_confidence: float = 0.5


def _direction(values: pd.Series, eps: float) -> pd.Series:
    out = pd.Series(NEUTRAL, index=values.index, dtype=object)
    out[values < -eps] = TIGHTER
    out[values > eps] = WEAKER
    out[values.isna()] = None
    return out


def classify(row: pd.Series) -> str:
    """One agreement label per joined row.

    ``no_*`` labels mean one pipeline has no number at all; ``pocket_*`` means
    MIVIDIA has a number's worth of information but deliberately withheld the
    score, because the pocket did not survive the mutation.
    """
    plants, pred = row["dir_plants"], row["dir_pred"]

    if pred is None and plants is None:
        return "no_data"

    if pred is None:
        return "mividia_only"

    if plants is None:
        outcome = row.get("pocket_outcome")
        if isinstance(outcome, str) and outcome != "Matched":
            return f"pocket_{outcome.lower()}"
        return "boltz2_only"

    if plants == NEUTRAL and pred == NEUTRAL:
        return "both_neutral"

    if plants == NEUTRAL or pred == NEUTRAL:
        return "one_neutral"

    return "agree_" + plants if plants == pred else "disagree"


AGREEMENT_ORDER = [
    "agree_tighter",
    "agree_weaker",
    "disagree",
    "one_neutral",
    "both_neutral",
    "pocket_lost",
    "pocket_notdocked",
    "pocket_unresolved",
    "boltz2_only",
    "mividia_only",
    "no_data",
]


def build(
    mividia: pd.DataFrame,
    boltz2: pd.DataFrame,
    matched: pd.DataFrame | None = None,
    ligand_atoms: pd.DataFrame | None = None,
    sites: pd.DataFrame | None = None,
    thresholds: Thresholds | None = None,
) -> pd.DataFrame:
    """Return the consensus table, one row per (gene, mutation, drug)."""
    thresholds = thresholds or Thresholds()

    joined = mividia.join(boltz2, how="outer")

    if matched is not None:
        joined = joined.join(matched, how="left")
    if sites is not None:
        joined = joined.join(sites, how="left")
    if "pocket_outcome" not in joined.columns:
        joined["pocket_outcome"] = pd.NA

    # MIVIDIA's own rows are Matched by construction; fill that in so the
    # column means the same thing everywhere.
    scored = joined["delta_plants"].notna()
    joined.loc[scored & joined["pocket_outcome"].isna(), "pocket_outcome"] = "Matched"

    joined["dir_plants"] = _direction(joined["delta_plants"], thresholds.plants_eps)
    joined["dir_pred"] = _direction(joined["delta_pred"], thresholds.pred_eps)
    joined["agreement"] = joined.apply(classify, axis=1)

    frame = joined.reset_index()

    frame["suspect_model"] = [
        suspect_reason(g, m) for g, m in zip(frame["gene"], frame["mutation"])
    ]
    frame["is_substitution"] = frame["mutation"].map(looks_like_substitution)

    if ligand_atoms is not None:
        frame = frame.merge(
            ligand_atoms.reset_index(), on=["gene", "drug"], how="left"
        )
        frame["affinity_extrapolated"] = (
            frame["heavy_atoms"] > AFFINITY_RECOMMENDED_ATOMS
        )
    else:
        frame["heavy_atoms"] = np.nan
        frame["affinity_extrapolated"] = pd.NA

    if "mut_confidence" in frame.columns:
        frame["low_confidence"] = frame["mut_confidence"] < thresholds.low_confidence
    else:
        frame["low_confidence"] = pd.NA

    # A row is only usable as evidence of agreement when both pipelines
    # answered, the model is not known-broken, and the affinity is not an
    # extrapolation. Everything else stays in the table, labelled.
    if "same_site" not in frame.columns:
        frame["same_site"] = pd.NA

    frame["comparable"] = (
        frame["delta_plants"].notna()
        & frame["delta_pred"].notna()
        & frame["suspect_model"].isna()
        & (frame["affinity_extrapolated"] != True)  # noqa: E712 -- NA-safe
        # Two deltas about different places on the protein are not evidence
        # about each other, however well they agree. Unknown (no site data
        # supplied) is not the same as False and does not exclude a row --
        # but once compare_sites.py has run, a mismatch does.
        & (frame["same_site"] != False)  # noqa: E712 -- NA-safe
    )

    return frame.sort_values(KEY).reset_index(drop=True)


COLUMN_ORDER = [
    "gene",
    "mutation",
    "drug",
    "agreement",
    "comparable",
    "delta_plants",
    "delta_pred",
    "delta_prob",
    "delta_kcal_per_mol",
    "dir_plants",
    "dir_pred",
    "pocket_outcome",
    "same_site",
    "site_overlap",
    "site_shared_residues",
    "ligand_centre_distance",
    "residue_overlap",
    "overlap_coefficient",
    "shared_residues",
    "pocket_distance",
    "match_method",
    "same_program",
    "wt_plants",
    "mut_plants",
    "wt_pocket_rank",
    "mut_pocket_rank",
    "wt_pred",
    "mut_pred",
    "wt_prob",
    "mut_prob",
    "wt_confidence",
    "mut_confidence",
    "heavy_atoms",
    "affinity_extrapolated",
    "low_confidence",
    "is_substitution",
    "suspect_model",
]


def order_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Put the columns worth reading first, keeping any extras at the end."""
    front = [c for c in COLUMN_ORDER if c in frame.columns]
    rest = [c for c in frame.columns if c not in front]
    return frame[front + rest]


def comparable_mask(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask for the rows usable as evidence.

    Guards the dtype: on an empty or partially built frame the ``comparable``
    column can arrive as ``object``, and pandas then reads ``frame[series]`` as
    a *column* selection rather than a boolean mask -- which fails far away
    from the cause.
    """
    if "comparable" not in frame.columns:
        return pd.Series(True, index=frame.index, dtype=bool)
    return frame["comparable"].fillna(False).astype(bool)


def build_per_pocket(
    per_pocket: pd.DataFrame,
    boltz2: pd.DataFrame,
    thresholds: Thresholds | None = None,
) -> pd.DataFrame:
    """Join at the pocket grain, one row per matched pocket.

    boltz2 has a single number per triple and no notion of a pocket, so its
    delta is broadcast across that triple's pockets. The comparison is
    therefore asymmetric by construction and is here to answer a narrower
    question than the main table: how much does the agreement depend on
    which pocket was chosen?

    A triple whose pockets disagree with each other about the direction is
    one where no single-pocket summary can be trusted, whichever rule
    produced it.
    """
    thresholds = thresholds or Thresholds()

    merged = per_pocket.reset_index().merge(
        boltz2.reset_index(), on=KEY, how="left"
    )
    merged["dir_plants"] = _direction(merged["delta_plants"], thresholds.plants_eps)
    merged["dir_pred"] = _direction(merged["delta_pred"], thresholds.pred_eps)
    merged["pocket_outcome"] = "Matched"
    merged["agreement"] = merged.apply(classify, axis=1)
    merged["suspect_model"] = [
        suspect_reason(g, m) for g, m in zip(merged["gene"], merged["mutation"])
    ]

    # Does this triple's own pockets agree on a direction? Computed over the
    # pockets that called one, so a single neutral pocket cannot make a
    # consistent triple look split.
    called = merged[merged["dir_plants"].isin([TIGHTER, WEAKER])]
    spread = called.groupby(KEY)["dir_plants"].nunique()
    merged["pocket_directions"] = (
        merged.set_index(KEY).index.map(spread).to_numpy()
    )
    merged["pockets_disagree"] = merged["pocket_directions"] > 1

    return merged.sort_values(KEY + ["wt_pocket_rank"]).reset_index(drop=True)
