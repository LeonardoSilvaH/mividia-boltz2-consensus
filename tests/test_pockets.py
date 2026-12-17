"""Which matched pocket represents a pair, and what that choice costs.

Delta = mutant - WT. Any rule that picks the pocket by one of those two terms
is selecting on an arm of its own difference, so the surviving delta is
pulled away from zero in that arm's direction. MIVIDIA's docking_summary.csv
is built with 'mutant-best', so this is not hypothetical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus import (  # noqa: E402
    load_boltz2,
    load_mividia,
    load_mividia_per_pocket,
)
from consensus.build import Thresholds, build_per_pocket  # noqa: E402
from consensus.io import SchemaError  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ALL_POCKETS = FIXTURES / "mividia_scored_all_pockets.csv"
SUMMARY = FIXTURES / "mividia_docking_summary.csv"

TRIPLE = ("KRAS", "KRAS-G12D", "Trametinib")


def delta(frame, key=TRIPLE):
    return frame.loc[key, "delta_plants"]


def test_every_selection_reduces_to_one_row_per_pair():
    for selection in ("wt-rank1", "mutant-best", "wt-best", "median"):
        frame = load_mividia(ALL_POCKETS, selection=selection)
        assert not frame.index.duplicated().any(), selection


def test_the_selection_rule_changes_the_answer():
    # Same pair, same input file, three pockets: -7.7, +3.1, -24.1.
    by_rule = {
        rule: delta(load_mividia(ALL_POCKETS, selection=rule))
        for rule in ("wt-rank1", "mutant-best", "wt-best", "median")
    }
    assert by_rule["mutant-best"] == pytest.approx(-24.1)
    assert by_rule["wt-rank1"] == pytest.approx(-7.7)
    assert by_rule["wt-best"] == pytest.approx(-7.7)
    assert by_rule["median"] == pytest.approx(-7.7)

    # The point of the whole module: MIVIDIA's own rule reports this pair as
    # binding three times more tightly than the pocket-detector's top site
    # does. Neither number is wrong; they answer different questions.
    assert by_rule["mutant-best"] < by_rule["wt-rank1"]


def test_mutant_best_is_biased_toward_tighter():
    # Across every pair with a choice, selecting on the mutant arm cannot
    # produce a larger (weaker) delta than selecting blind to the scores.
    biased = load_mividia(ALL_POCKETS, selection="mutant-best")
    blind = load_mividia(ALL_POCKETS, selection="wt-rank1")
    joined = biased[["delta_plants"]].join(
        blind[["delta_plants"]], rsuffix="_blind"
    )
    multi = biased["n_matched_pockets"] > 1
    assert (
        joined.loc[multi, "delta_plants"]
        <= joined.loc[multi, "delta_plants_blind"]
    ).all()


def test_wt_best_is_the_mirror_bias():
    biased = load_mividia(ALL_POCKETS, selection="wt-best")
    blind = load_mividia(ALL_POCKETS, selection="median")
    # Selecting the WT's best pocket can only make the mutant look worse.
    assert delta(biased) >= delta(blind) or delta(biased) == pytest.approx(
        delta(blind)
    )


def test_an_already_reduced_file_is_left_alone():
    # docking_summary.csv is unique per triple, so there is nothing to pick:
    # the choice was made upstream and must not be silently re-made here.
    for selection in ("wt-rank1", "mutant-best", "median"):
        frame = load_mividia(SUMMARY, selection=selection)
        assert delta(frame) == pytest.approx(-7.7)
        assert (frame["n_matched_pockets"] == 1).all()


def test_unknown_selection_is_refused():
    with pytest.raises(ValueError, match="unknown pocket selection"):
        load_mividia(ALL_POCKETS, selection="whatever")


def test_pocket_counts_are_recorded():
    frame = load_mividia(ALL_POCKETS, selection="wt-rank1")
    assert frame.loc[TRIPLE, "n_matched_pockets"] == 3
    assert frame.loc[("BRAF", "BRAF-V600E", "Dabrafenib"), "n_matched_pockets"] == 1


def test_per_pocket_view_keeps_every_pocket():
    per = load_mividia_per_pocket(ALL_POCKETS)
    assert len(per) == 11
    assert per.index.names == ["gene", "mutation", "drug", "wt_pocket_rank"]


def test_per_pocket_view_refuses_a_file_without_ranks(tmp_path):
    import pandas as pd

    source = pd.read_csv(ALL_POCKETS).drop(columns=["WT_PocketRank"])
    path = tmp_path / "no_ranks.csv"
    source.to_csv(path, index=False)
    with pytest.raises(SchemaError, match="WT_PocketRank"):
        load_mividia_per_pocket(path)


def test_pockets_that_disagree_with_each_other_are_flagged():
    per = build_per_pocket(
        load_mividia_per_pocket(ALL_POCKETS),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
        thresholds=Thresholds(),
    )
    split = per[per["pockets_disagree"]]
    pairs = set(zip(split["gene"], split["mutation"], split["drug"]))

    # G12D/Trametinib has pockets at -7.7, +3.1, -24.1 -- two tighter and one
    # weaker. No single pocket represents it.
    assert TRIPLE in pairs
    # G12C/Trametinib: +7.2 and -3.3, also opposite.
    assert ("KRAS", "KRAS-G12C", "Trametinib") in pairs
    # A pair with one pocket cannot disagree with itself.
    assert ("BRAF", "BRAF-V600E", "Dabrafenib") not in pairs


def test_boltz2_delta_is_broadcast_across_a_triples_pockets():
    per = build_per_pocket(
        load_mividia_per_pocket(ALL_POCKETS),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
    )
    rows = per[
        (per["gene"] == "KRAS")
        & (per["mutation"] == "KRAS-G12D")
        & (per["drug"] == "Trametinib")
    ]
    assert len(rows) == 3
    # One co-folding number, three pockets -- the asymmetry is the point.
    assert rows["delta_pred"].nunique() == 1
    assert rows["delta_plants"].nunique() == 3


# ---------------------------------------------------------------------------
# Site agreement gating the evidence
# ---------------------------------------------------------------------------

def test_a_site_mismatch_removes_a_pair_from_the_evidence(tmp_path):
    """Two deltas about different places are not evidence about each other."""
    import pandas as pd

    from consensus import build, load_site_overlap

    sites = pd.DataFrame(
        [
            {"gene": "KRAS", "mutation": "KRAS-G12D", "drug": "Trametinib",
             "overlap_coefficient": 0.93, "same_site": True},
            {"gene": "KRAS", "mutation": "KRAS-G12C", "drug": "Trametinib",
             "overlap_coefficient": 0.13, "same_site": False},
        ]
    )
    path = tmp_path / "site_overlap.csv"
    sites.to_csv(path, index=False)

    frame = build(
        load_mividia(ALL_POCKETS, selection="wt-rank1"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
        sites=load_site_overlap(path),
    )

    def row(mutation, drug):
        hit = frame[(frame["mutation"] == mutation) & (frame["drug"] == drug)]
        assert len(hit) == 1
        return hit.iloc[0]

    assert row("KRAS-G12D", "Trametinib")["comparable"]
    assert not row("KRAS-G12C", "Trametinib")["comparable"]

    # A pair with no site information is unknown, not excluded: absence of
    # the check must not quietly shrink the evidence.
    assert row("BRAF-V600E", "Dabrafenib")["comparable"]


def test_without_site_data_nothing_is_excluded_for_it():
    from consensus import build

    frame = build(
        load_mividia(ALL_POCKETS, selection="wt-rank1"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
    )
    assert frame["same_site"].isna().all()
    assert frame["comparable"].any()


def test_centroid_distance_gates_the_evidence_the_same_way(tmp_path):
    """compare_centroids.py answers the same question in angstroms."""
    import pandas as pd

    from consensus import build, load_site_overlap

    sites = pd.DataFrame(
        [
            {"gene": "KRAS", "mutation": "KRAS-G12D", "drug": "Trametinib",
             "centroid_distance": 2.4, "same_site": True},
            {"gene": "KRAS", "mutation": "KRAS-G12C", "drug": "Trametinib",
             "centroid_distance": 18.7, "same_site": False},
        ]
    )
    path = tmp_path / "centroid_distance.csv"
    sites.to_csv(path, index=False)

    loaded = load_site_overlap(path)
    assert "ligand_centroid_distance" in loaded.columns

    frame = build(
        load_mividia(ALL_POCKETS, selection="wt-rank1"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
        sites=loaded,
    )

    def row(mutation):
        hit = frame[(frame["mutation"] == mutation)
                    & (frame["drug"] == "Trametinib")]
        assert len(hit) == 1
        return hit.iloc[0]

    assert row("KRAS-G12D")["comparable"]
    assert not row("KRAS-G12C")["comparable"]


def test_a_site_file_that_says_nothing_about_the_site_is_refused(tmp_path):
    """A file with neither measure would silently gate nothing."""
    import pandas as pd
    import pytest

    from consensus.io import SchemaError
    from consensus import load_site_overlap

    path = tmp_path / "empty_evidence.csv"
    pd.DataFrame(
        [{"gene": "KRAS", "mutation": "KRAS-G12D", "drug": "Trametinib",
          "note": "looked fine"}]
    ).to_csv(path, index=False)

    with pytest.raises(SchemaError, match="centroid_distance"):
        load_site_overlap(path)
