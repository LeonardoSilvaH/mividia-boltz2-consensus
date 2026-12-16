"""The join keys are the whole interface, so they get the most tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus.keys import (  # noqa: E402
    is_wild_type,
    looks_like_substitution,
    normalize_drug,
    normalize_variant,
    sanitize,
    suspect_reason,
)


@pytest.mark.parametrize(
    "gene,raw",
    [
        ("KRAS", "pG12D"),      # boltz2: AlphaFold directory name
        ("KRAS", "KRAS-G12D"),  # MIVIDIA: older CoBDock pocket key
        ("KRAS", "KRAS.G12D"),  # MIVIDIA: newer CoBDock pocket key
        ("KRAS", "KRAS_G12D"),
        ("KRAS", "G12D"),
    ],
)
def test_every_spelling_reaches_the_same_key(gene, raw):
    assert normalize_variant(gene, raw) == "KRAS-G12D"


def test_normalization_is_idempotent():
    once = normalize_variant("KRAS", "pG12D")
    assert normalize_variant("KRAS", once) == once


@pytest.mark.parametrize(
    "raw", ["wild-type", "WILD-TYE", "KRAS-WILD-TYE", "KRAS.WILD-TYE"]
)
def test_wild_type_is_recognised_in_every_form(raw):
    # The upstream typo "WILD-TYE" is load-bearing: it is what CoBDock writes.
    assert is_wild_type(raw)
    assert normalize_variant("KRAS", raw) is None


def test_proline_mutation_keeps_its_residue():
    # pP74A: the leading "p" is AlphaFold's prefix, the "P" is the residue.
    # Stripping one character too many would silently produce MYC-74A.
    assert normalize_variant("MYC", "pP74A") == "MYC-P74A"


def test_lowercase_p_is_only_stripped_before_an_uppercase_residue():
    assert normalize_variant("KRAS", "pG12D") == "KRAS-G12D"
    assert normalize_variant("KRAS", "pending") == "KRAS-pending"


def test_gene_prefix_matching_ignores_case():
    assert normalize_variant("KRAS", "kras-G12D") == "KRAS-G12D"


@pytest.mark.parametrize(
    "variant,expected",
    [
        ("KRAS-G12D", True),
        ("PIK3CA-H1047R", True),
        ("MYC-P74A", True),
        ("KRAS-pending", False),
        (None, False),
    ],
)
def test_substitution_detection(variant, expected):
    assert looks_like_substitution(variant) is expected


def test_drug_names_pass_through_unchanged():
    # All 137 .sdf stems in the dataset are already safe, so sanitize is a
    # no-op on every one of them -- this is what makes the drug join free.
    for name in ("Trametinib", "Olaparib", "Vemurafenib", "5-FU", "AZD-1234"):
        assert normalize_drug(name) == name


def test_drug_names_with_separators_are_made_joinable():
    # A future ligand with a space or parentheses must still join, and must
    # not contain boltz2's "__" field separator.
    assert normalize_drug("5-Fluorouracil (prodrug)") == "5-Fluorouracil-prodrug"
    assert "__" not in sanitize("a__b")


def test_suspect_models_are_recognised():
    assert suspect_reason("MYC", "MYC-P74A")
    assert suspect_reason("KIT", "KIT-D816Y")
    assert suspect_reason("FGFR2", "FGFR2-S252W")
    assert suspect_reason("KRAS", "KRAS-G12D") is None


def test_suspect_models_use_the_canonical_variant_form():
    # The table is keyed on normalized variants; if normalization ever drifts,
    # the flags would silently stop matching and bad models would look clean.
    from consensus.keys import SUSPECT_MODELS

    for gene, variant in SUSPECT_MODELS:
        raw = "p" + variant.split("-", 1)[1]
        assert normalize_variant(gene, raw) == variant
