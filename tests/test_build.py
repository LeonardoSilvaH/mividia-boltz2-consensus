"""The join, the sign convention, and the agreement categories."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus import build, load_boltz2, load_mividia, load_mividia_matched  # noqa: E402
from consensus.io import SchemaError  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def frame():
    return build(
        load_mividia(FIXTURES / "mividia_docking_summary.csv"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
        matched=load_mividia_matched(FIXTURES / "mividia_matched_pockets.csv"),
    )


def label(frame, gene, mutation, drug):
    row = frame[
        (frame["gene"] == gene)
        & (frame["mutation"] == mutation)
        & (frame["drug"] == drug)
    ]
    assert len(row) == 1, f"expected exactly one row for {gene}/{mutation}/{drug}"
    return row.iloc[0]


def test_the_two_sides_actually_join(frame):
    both = frame["delta_plants"].notna() & frame["delta_pred"].notna()
    assert both.sum() == 7


def test_negative_delta_means_tighter_on_both_sides(frame):
    # The single most dangerous assumption in this repository. PLANTS is
    # more-negative-is-better and Boltz-2 is lower-log-IC50-is-tighter, so a
    # negative value means the same thing in both columns. If either upstream
    # ever flips, every agreement category inverts silently -- this test is
    # what would catch it.
    row = label(frame, "KRAS", "KRAS-G12D", "Trametinib")
    assert row["delta_plants"] < 0
    assert row["delta_pred"] < 0
    assert row["dir_plants"] == "tighter"
    assert row["dir_pred"] == "tighter"
    assert row["agreement"] == "agree_tighter"


def test_agreement_on_weaker_binding(frame):
    row = label(frame, "KRAS", "KRAS-G12C", "Trametinib")
    assert row["agreement"] == "agree_weaker"


def test_opposite_directions_are_a_disagreement(frame):
    row = label(frame, "KRAS", "KRAS-G12C", "Sorafenib")
    assert row["delta_plants"] < 0 < row["delta_pred"]
    assert row["agreement"] == "disagree"


def test_small_deltas_are_not_called_a_direction(frame):
    row = label(frame, "KRAS", "KRAS-G12D", "Sorafenib")
    assert row["agreement"] == "both_neutral"


def test_one_sided_neutrality_is_its_own_category(frame):
    row = label(frame, "MYC", "MYC-T58I", "Olaparib")
    assert row["agreement"] == "one_neutral"


def test_a_lost_pocket_is_reported_as_lost_not_as_missing(frame):
    # boltz2 scored this pair; MIVIDIA declined to, because the pocket did not
    # survive the mutation. That is the finding the join exists to produce.
    row = label(frame, "KRAS", "KRAS-G13D", "Trametinib")
    assert pd.isna(row["delta_plants"])
    assert row["agreement"] == "pocket_lost"
    assert row["comparable"] is False or not row["comparable"]


def test_not_docked_is_distinguished_from_lost(frame):
    row = label(frame, "KRAS", "KRAS-G13D", "Sorafenib")
    assert row["agreement"] == "pocket_notdocked"


def test_best_outcome_wins_when_a_triple_has_several_pockets(frame):
    # KRAS/Sorafenib/G13D has both a NotDocked and a Lost pocket; the pair
    # should be reported by the better of the two.
    row = label(frame, "KRAS", "KRAS-G13D", "Sorafenib")
    assert row["pocket_outcome"] == "NotDocked"


def test_boltz2_only_without_pocket_information(frame):
    row = label(frame, "BRAF", "BRAF-V600E", "Trametinib")
    assert row["agreement"] == "boltz2_only"


def test_mividia_only(frame):
    row = label(frame, "BRAF", "BRAF-V600E", "Vemurafenib")
    assert pd.isna(row["delta_pred"])
    assert row["agreement"] == "mividia_only"


def test_suspect_models_are_flagged_and_excluded_but_kept(frame):
    row = label(frame, "MYC", "MYC-P74A", "Olaparib")
    assert isinstance(row["suspect_model"], str)
    assert "frame-shifted" in row["suspect_model"]
    # Still carries both deltas and an agreement label...
    assert row["agreement"] == "agree_tighter"
    # ...but is not counted as evidence.
    assert not row["comparable"]


def test_matched_rows_are_marked_matched_even_without_the_optional_file():
    frame = build(
        load_mividia(FIXTURES / "mividia_docking_summary.csv"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
    )
    row = label(frame, "KRAS", "KRAS-G12D", "Trametinib")
    assert row["pocket_outcome"] == "Matched"
    # Without the pocket file, an unscored pair cannot be explained.
    row = label(frame, "KRAS", "KRAS-G13D", "Trametinib")
    assert row["agreement"] == "boltz2_only"


def test_thresholds_are_honoured():
    from consensus.build import Thresholds

    frame = build(
        load_mividia(FIXTURES / "mividia_docking_summary.csv"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
        thresholds=Thresholds(plants_eps=0.0, pred_eps=0.0),
    )
    # With no deadband, the pair that was "both_neutral" gets a direction.
    row = label(frame, "KRAS", "KRAS-G12D", "Sorafenib")
    assert row["agreement"] != "both_neutral"


def test_ligand_atom_counts_mark_extrapolation():
    atoms = pd.DataFrame(
        [
            {"gene": "KRAS", "drug": "Trametinib", "heavy_atoms": 42},
            {"gene": "BRAF", "drug": "Dabrafenib", "heavy_atoms": 71},
        ]
    ).set_index(["gene", "drug"])

    frame = build(
        load_mividia(FIXTURES / "mividia_docking_summary.csv"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
        ligand_atoms=atoms,
    )
    assert not label(frame, "KRAS", "KRAS-G12D", "Trametinib")["affinity_extrapolated"]

    row = label(frame, "BRAF", "BRAF-V600E", "Dabrafenib")
    assert row["affinity_extrapolated"]
    assert not row["comparable"]


def test_duplicate_keys_are_refused(tmp_path):
    source = pd.read_csv(FIXTURES / "boltz2_deltas.csv")
    doubled = pd.concat([source, source.head(1)])
    path = tmp_path / "deltas.csv"
    doubled.to_csv(path, index=False)

    with pytest.raises(SchemaError, match="more than one row"):
        load_boltz2(path)


def test_missing_columns_are_refused(tmp_path):
    source = pd.read_csv(FIXTURES / "mividia_docking_summary.csv")
    path = tmp_path / "summary.csv"
    source.drop(columns=["DeltaDockingScore"]).to_csv(path, index=False)

    with pytest.raises(SchemaError, match="DeltaDockingScore"):
        load_mividia(path)
