"""Statistics and figures: that they run, and that they say the right thing."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus import build, load_boltz2, load_mividia, load_mividia_matched  # noqa: E402
from consensus.figures import (  # noqa: E402
    plot_agreement_scatter,
    plot_correlation_by_gene,
    plot_paired_heatmaps,
)
from consensus.stats import (  # noqa: E402
    agreement_counts,
    correlation,
    correlation_by,
    disagreements,
    pocket_lost_but_predicted,
    sign_concordance,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def frame():
    return build(
        load_mividia(FIXTURES / "mividia_docking_summary.csv"),
        load_boltz2(FIXTURES / "boltz2_deltas.csv"),
        matched=load_mividia_matched(FIXTURES / "mividia_matched_pockets.csv"),
    )


def test_agreement_counts_cover_every_row(frame):
    counts = agreement_counts(frame)
    assert counts["pairs"].sum() == len(frame)
    assert abs(counts["share"].sum() - 1.0) < 1e-9


def test_correlation_runs_and_reports_its_n(frame):
    result = correlation(frame)
    assert result["n"] == int(frame["comparable"].sum())


def test_correlation_is_perfect_when_the_two_agree_exactly():
    # A monotone relationship must come back as rho = 1, so a real rho can be
    # read against a known ceiling rather than against intuition.
    rows = []
    for i in range(10):
        rows.append(
            {
                "gene": "TEST",
                "mutation": f"TEST-A{i}B",
                "drug": "Drug",
                "delta_plants": float(i) - 5,
                "delta_pred": (float(i) - 5) / 10,
                "comparable": True,
                "dir_plants": "tighter" if i < 5 else "weaker",
                "dir_pred": "tighter" if i < 5 else "weaker",
                "agreement": "agree_tighter",
                "residue_overlap": 0.8,
            }
        )
    result = correlation(pd.DataFrame(rows))
    assert result["rho"] == pytest.approx(1.0)


def test_sign_concordance_excludes_neutral_pairs(frame):
    result = sign_concordance(frame)
    # Of the comparable pairs, only those both sides called a direction count.
    assert result["n"] <= int(frame["comparable"].sum())
    assert 0.0 <= result["rate"] <= 1.0
    assert result["table"].shape == (2, 2)


def test_concordance_table_is_square_even_when_a_cell_is_empty(frame):
    # Every pair in the fixture that agrees, agrees on "tighter"; the
    # crosstab must still have both rows and both columns.
    table = sign_concordance(frame)["table"]
    assert list(table.index) == ["tighter", "weaker"]
    assert list(table.columns) == ["tighter", "weaker"]


def test_per_gene_correlation_reports_each_gene(frame):
    by_gene = correlation_by(frame, "gene")
    assert set(by_gene["gene"]) <= set(frame["gene"])
    assert "n" in by_gene.columns


def test_disagreements_are_ranked_by_conflict(frame):
    conflicts = disagreements(frame)
    assert (conflicts["delta_plants"] * conflicts["delta_pred"] < 0).all()


def test_pocket_lost_but_predicted_finds_the_interesting_case(frame):
    lost = pocket_lost_but_predicted(frame)
    assert len(lost) == 1
    row = lost.iloc[0]
    assert row["mutation"] == "KRAS-G13D"
    assert row["drug"] == "Trametinib"
    assert row["delta_pred"] < 0


def test_figures_render(frame, tmp_path):
    assert plot_agreement_scatter(frame, tmp_path / "scatter.png")
    assert plot_paired_heatmaps(frame, "KRAS", tmp_path / "kras.png")
    by_gene = correlation_by(frame, "gene")
    if not by_gene.dropna(subset=["rho"]).empty:
        assert plot_correlation_by_gene(by_gene, tmp_path / "rho.png")


def test_figures_return_none_on_empty_input(tmp_path):
    empty = pd.DataFrame(
        columns=["gene", "mutation", "drug", "delta_plants", "delta_pred",
                 "comparable", "residue_overlap"]
    )
    assert plot_agreement_scatter(empty, tmp_path / "scatter.png") is None
    assert plot_paired_heatmaps(empty, "KRAS", tmp_path / "kras.png") is None
