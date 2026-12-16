"""How well do the two pipelines agree, and where do they not.

Three questions, in order of how much weight they carry:

1. **Do the deltas co-rank?** Spearman, not Pearson -- the two scales are not
   linearly related and there is no reason to expect them to be.
2. **Do they agree on direction?** A sign-concordance table, which is the
   claim most papers actually make ("this mutation weakens binding").
3. **Does MIVIDIA's pocket bookkeeping explain the disagreements?** The rows
   boltz2 scored and MIVIDIA refused to are the ones with a mechanism
   attached, and they are the reason for doing this at all.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats as sps

from .build import TIGHTER, WEAKER, comparable_mask

MIN_PAIRS = 5


def _spearman(frame: pd.DataFrame) -> dict:
    sub = frame.dropna(subset=["delta_plants", "delta_pred"])
    n = len(sub)
    if n < MIN_PAIRS:
        return {"n": n, "rho": float("nan"), "p_value": float("nan")}
    result = sps.spearmanr(sub["delta_plants"], sub["delta_pred"])
    return {"n": n, "rho": float(result.statistic), "p_value": float(result.pvalue)}


def correlation(frame: pd.DataFrame, comparable_only: bool = True) -> dict:
    """Overall Spearman between the two deltas."""
    sub = frame[comparable_mask(frame)] if comparable_only else frame
    return _spearman(sub)


def correlation_by(frame: pd.DataFrame, column: str = "gene",
                   comparable_only: bool = True) -> pd.DataFrame:
    """Spearman per gene (or per drug), so one dominant gene cannot carry it.

    A single global rho over 5322 pairs is easy to inflate: genes differ in
    how druggable they are, and pooling them mixes between-gene variation into
    a within-gene claim. Reported per group, with the n that produced it.
    """
    sub = frame[comparable_mask(frame)] if comparable_only else frame
    rows = []
    for key, group in sub.groupby(column):
        rows.append({column: key, **_spearman(group)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("rho", na_position="last").reset_index(drop=True)


def sign_concordance(frame: pd.DataFrame, comparable_only: bool = True) -> dict:
    """2x2 agreement on direction, ignoring rows either side called neutral.

    Reports the concordance rate with a binomial test against chance (0.5),
    which is the honest null: if the two pipelines were unrelated, they would
    still agree on sign half the time.
    """
    sub = frame[comparable_mask(frame)] if comparable_only else frame
    sub = sub[sub["dir_plants"].isin([TIGHTER, WEAKER])]
    sub = sub[sub["dir_pred"].isin([TIGHTER, WEAKER])]

    table = pd.crosstab(sub["dir_plants"], sub["dir_pred"])
    for label in (TIGHTER, WEAKER):
        if label not in table.index:
            table.loc[label] = 0
        if label not in table.columns:
            table[label] = 0
    table = table.loc[[TIGHTER, WEAKER], [TIGHTER, WEAKER]]

    n = int(table.values.sum())
    agree = int(table.loc[TIGHTER, TIGHTER] + table.loc[WEAKER, WEAKER])

    result = {
        "n": n,
        "agree": agree,
        "rate": agree / n if n else float("nan"),
        "table": table,
    }
    if n:
        result["p_value"] = float(
            sps.binomtest(agree, n, 0.5, alternative="greater").pvalue
        )
        # Cohen's kappa, which unlike the raw rate is not flattered by an
        # imbalance between tighter and weaker calls.
        po = agree / n
        pe = sum(
            (table.loc[label].sum() / n) * (table[label].sum() / n)
            for label in (TIGHTER, WEAKER)
        )
        result["kappa"] = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    else:
        result["p_value"] = float("nan")
        result["kappa"] = float("nan")
    return result


def agreement_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """How many pairs landed in each agreement category."""
    counts = frame["agreement"].value_counts().rename_axis("agreement")
    out = counts.reset_index(name="pairs")
    out["share"] = out["pairs"] / out["pairs"].sum()
    return out


def overlap_vs_agreement(frame: pd.DataFrame) -> pd.DataFrame:
    """Does MIVIDIA's residue-overlap cutoff track independent agreement?

    This is the cross-check MIVIDIA's own ``02b_matching_report.py`` cannot
    make: it argues for ``MIN_RESIDUE_OVERLAP`` from the distribution of the
    overlaps themselves. Here the overlap is binned and scored against a
    completely separate predictor. If pairs matched on thin residue evidence
    agree with Boltz-2 no better than chance, the cutoff is too low.
    """
    sub = frame[comparable_mask(frame) & frame["residue_overlap"].notna()].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["overlap_bin"] = pd.cut(
        sub["residue_overlap"],
        bins=[0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0],
        include_lowest=True,
    )

    rows = []
    for interval, group in sub.groupby("overlap_bin", observed=True):
        concordance = sign_concordance(group, comparable_only=False)
        rows.append(
            {
                "overlap_bin": str(interval),
                "pairs": len(group),
                "directional_pairs": concordance["n"],
                "sign_agreement": concordance["rate"],
                "rho": _spearman(group)["rho"],
            }
        )
    return pd.DataFrame(rows)


def disagreements(frame: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    """The pairs the two pipelines most confidently disagree about.

    Ranked by how far each is from its own deadband, so a pair both call
    large and opposite outranks one that merely crossed zero.
    """
    sub = frame[(frame["agreement"] == "disagree") & comparable_mask(frame)].copy()
    if sub.empty:
        return sub
    sub["conflict"] = sub["delta_plants"].abs() * sub["delta_pred"].abs()
    columns = [
        "gene", "mutation", "drug",
        "delta_plants", "delta_pred", "delta_prob",
        "residue_overlap", "pocket_outcome", "mut_confidence", "conflict",
    ]
    columns = [c for c in columns if c in sub.columns]
    return sub.sort_values("conflict", ascending=False).head(top)[columns]


def pocket_lost_but_predicted(frame: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    """Boltz-2 predicts tighter binding where MIVIDIA says the pocket is gone.

    The sharpest class of disagreement in the whole table, and the one only
    this join can produce: a model confident about an interaction in a site
    that the structural evidence says the mutation removed.
    """
    sub = frame[
        frame["agreement"].isin(["pocket_lost", "pocket_unresolved"])
        & (frame["dir_pred"] == TIGHTER)
    ].copy()
    if sub.empty:
        return sub
    columns = [
        "gene", "mutation", "drug", "agreement",
        "delta_pred", "delta_prob", "mut_prob", "mut_confidence",
        "best_residue_overlap",
    ]
    columns = [c for c in columns if c in sub.columns]
    return sub.sort_values("delta_pred").head(top)[columns]
