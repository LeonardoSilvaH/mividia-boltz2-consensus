"""The join keys shared by the two pipelines.

MIVIDIA and boltz2-mutation-screening screen the same dataset but name its
parts differently, because each grew its convention from a different input:

===========  ==========================  ==========================
field        MIVIDIA                     boltz2
===========  ==========================  ==========================
gene         ``Protein``   ``KRAS``      ``gene``     ``KRAS``
mutation     ``Mutation``  ``KRAS-G12D`` ``variant``  ``pG12D``
drug         ``Drug``      ``Trametinib````drug``     ``Trametinib``
===========  ==========================  ==========================

MIVIDIA reads its mutation key out of the CoBDock pocket JSON, where older
runs wrote ``KRAS-G12D`` and newer ones ``KRAS.G12D`` (the separator check in
MIVIDIA's ``00_check_results.py`` exists because that drift silently matched
zero mutants). boltz2 reads its variant from the model directory name, which
is AlphaFold's ``p``-prefixed form.

This module is the single place where either form becomes the canonical
``GENE-G12D``. Both are accepted on input, so the functions are idempotent and
it does not matter which side a value came from.

Drugs need no reconciliation today -- all 137 ``.sdf`` stems in the dataset are
already pure ``[A-Za-z0-9.+-]`` -- but ``normalize_drug`` applies boltz2's
``sanitize`` to *both* sides anyway, so that a future ligand named
``5-Fluorouracil (prodrug)`` cannot quietly fail to join.
"""

from __future__ import annotations

import re

WILD_TYPE = None

# A single amino-acid substitution, the only mutation form in this dataset:
# G12D, Q61K, H1047R, S252W, P74A, ...
SUBSTITUTION = re.compile(r"^[A-Z]\d+[A-Z]$")

# boltz2 writes its gene/variant/drug fields into one filename joined by "__",
# so any field containing that separator would be unparseable on the way back.
_UNSAFE = re.compile(r"[^A-Za-z0-9.+-]")
_RUNS = re.compile(r"-{2,}")

# Mutant models that qc_structures.py reports are not clean single
# substitutions of their wild type. They flow into *both* pipelines from the
# shared dataset, so a consensus row for one of them is suspect on both sides
# at once -- which is exactly how a real finding would look. Flagged, never
# dropped. Source: boltz2-mutation-screening README, "Known data issues".
SUSPECT_MODELS = {
    ("FGFR2", "FGFR2-S252W"): "821 aa vs 820, plus two unexplained changes at 314-315",
    ("KIT", "KIT-D816Y"): "869 aa vs 976 -- the model is truncated",
    ("MYC", "MYC-P74A"): "454 aa vs 453 -- frame-shifted at the N-terminus",
}


def sanitize(name: str) -> str:
    """Make a token safe for a filename and free of the ``__`` separator.

    Reimplemented from ``boltz2/common.py`` rather than imported: this
    repository consumes both pipelines' CSVs and depends on neither, so that
    each stays publishable on its own.
    """
    token = _UNSAFE.sub("-", name)
    return _RUNS.sub("-", token).strip("-")


def normalize_gene(name: str) -> str:
    """Canonical gene symbol. Both pipelines already agree here."""
    return str(name).strip().upper()


def normalize_drug(name: str) -> str:
    """Canonical drug name, sanitized identically on both sides."""
    return sanitize(str(name).strip())


def is_wild_type(variant: str) -> bool:
    """True for every spelling of the reference structure either side uses.

    MIVIDIA inherits CoBDock's ``WILD-TYE`` (sic -- the typo is in the
    upstream data and is load-bearing); boltz2 uses the ``wild-type``
    directory name.
    """
    return "WILD" in str(variant).strip().upper()


def normalize_variant(gene: str, variant: str) -> str | None:
    """Return the canonical ``GENE-G12D`` form, or ``None`` for wild type.

    Accepts every spelling either pipeline produces::

        normalize_variant("KRAS", "pG12D")      -> "KRAS-G12D"
        normalize_variant("KRAS", "KRAS-G12D")  -> "KRAS-G12D"
        normalize_variant("KRAS", "KRAS.G12D")  -> "KRAS-G12D"
        normalize_variant("KRAS", "G12D")       -> "KRAS-G12D"
        normalize_variant("KRAS", "wild-type")  -> None

    The core is *not* pattern-checked here -- an unparseable variant still
    round-trips, so a new mutation class (an indel, say) joins correctly
    instead of being dropped. Use :func:`looks_like_substitution` to report
    on them separately.
    """
    gene = normalize_gene(gene)
    raw = str(variant).strip()

    if is_wild_type(raw):
        return WILD_TYPE

    core = raw

    # Strip a "<GENE>" prefix under any separator either pipeline has used.
    for separator in ("-", ".", "_"):
        prefix = f"{gene}{separator}"
        if core.upper().startswith(prefix.upper()):
            core = core[len(prefix):]
            break

    # AlphaFold's "p" prefix. Guarded on the next character being uppercase so
    # that a gene-less name beginning with a lowercase word is left alone.
    if len(core) > 1 and core[0] == "p" and core[1].isupper():
        core = core[1:]

    return f"{gene}-{core}"


def looks_like_substitution(variant: str) -> bool:
    """True when the canonical variant's core is a single substitution."""
    if variant is None:
        return False
    _, _, core = str(variant).partition("-")
    return bool(SUBSTITUTION.match(core))


def suspect_reason(gene: str, variant: str) -> str | None:
    """Why this mutant model is not trustworthy, or ``None`` if it is fine."""
    return SUSPECT_MODELS.get((normalize_gene(gene), variant))
