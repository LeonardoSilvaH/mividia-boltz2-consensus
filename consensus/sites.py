"""Are the two pipelines talking about the same binding site?

Everything else in this repository joins on (gene, mutation, drug) and takes
for granted that the two deltas describe the same interaction. They need not.
MIVIDIA's delta belongs to a named pocket with known residues; Boltz-2 folds
the complex and puts the ligand wherever it likes, reporting one affinity with
no site attached. Two numbers can agree beautifully about different places on
the protein -- and that agreement would be worth nothing.

Boltz-2 does write the structure it predicted, so the site is recoverable: the
protein residues its ligand actually touches. Comparing that set against
MIVIDIA's pocket-lining residues turns an assumption into a measurement.

Residues, not coordinates, are the primary comparison. The two structures live
in unrelated frames -- one is an AlphaFold model, the other a fresh Boltz-2
fold -- so coordinates are only meaningful after superposition, while residue
numbers are shared ground. :func:`superpose` does the coordinate check as a
second opinion.

The trap
--------
Boltz-2 folds from *sequence* and numbers its output 1..N. MIVIDIA's pockets
are numbered as the AlphaFold model numbers them. Those agree only when the
model happens to start at residue 1 with no gaps. Comparing them directly
would silently produce near-zero overlap everywhere, which looks exactly like
"the two pipelines disagree about the site" -- the most plausible-looking
wrong answer available. :func:`numbering_from_model` builds the real mapping
by reading the model's own CA order, the same way boltz2's ``common.py``
reads its sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Heavy-atom contact distance. 4.5 A is the usual generous cutoff for
# "lining the site"; fpocket and p2rank residue lists are built on comparable
# geometry, so this is chosen to match what MIVIDIA is comparing against
# rather than to be physically minimal.
DEFAULT_CUTOFF = 4.5

WATERS = {"HOH", "WAT", "DOD"}

# Boltz writes the protein as chain A and the binder as chain B, because that
# is what make_yamls.py asks for. Used only as a fallback when nothing is
# marked HETATM.
DEFAULT_LIGAND_CHAIN = "B"


@dataclass
class Structure:
    """Protein CA atoms and ligand heavy atoms from one predicted complex."""

    ca: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)
    ca_order: list[tuple[str, int]] = field(default_factory=list)
    protein_atoms: list[tuple[str, int, np.ndarray]] = field(default_factory=list)
    ligand_atoms: list[np.ndarray] = field(default_factory=list)

    @property
    def has_ligand(self) -> bool:
        return bool(self.ligand_atoms)

    def ligand_centroid(self) -> np.ndarray | None:
        if not self.ligand_atoms:
            return None
        return np.mean(np.vstack(self.ligand_atoms), axis=0)


class StructureError(ValueError):
    """A structure file could not be read, or holds no ligand."""


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _is_protein_residue(name: str) -> bool:
    return name.upper() not in WATERS and len(name) == 3 and name.isalpha()


def read_structure(path: Path, ligand_chain: str = DEFAULT_LIGAND_CHAIN) -> Structure:
    """Read a .cif or .pdb complex.

    Deliberately minimal rather than pulling in a structure library: the only
    records needed are atom positions, element, residue number and chain, and
    both formats expose those plainly. A parser that cannot silently
    reinterpret the file is worth more here than a general one.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".cif", ".mmcif"):
        rows = _read_cif_atoms(path)
    elif suffix in (".pdb", ".ent"):
        rows = _read_pdb_atoms(path)
    else:
        raise StructureError(f"unknown structure format: {path}")

    structure = Structure()
    seen: set[tuple[str, int]] = set()

    for record, chain, resnum, resname, atom, element, xyz in rows:
        if element == "H":
            continue

        hetero = record == "HETATM" and resname.upper() not in WATERS
        if hetero or (chain == ligand_chain and not _is_protein_residue(resname)):
            structure.ligand_atoms.append(xyz)
            continue

        if resname.upper() in WATERS:
            continue

        structure.protein_atoms.append((chain, resnum, xyz))
        if atom == "CA":
            key = (chain, resnum)
            if key not in seen:
                seen.add(key)
                structure.ca[key] = xyz
                structure.ca_order.append(key)

    # Fall back to the declared ligand chain when nothing was marked HETATM,
    # which is how some Boltz builds write the binder.
    if not structure.ligand_atoms:
        moved = [a for a in structure.protein_atoms if a[0] == ligand_chain]
        if moved and len({(c, r) for c, r, _ in moved}) <= 3:
            structure.ligand_atoms = [xyz for _, _, xyz in moved]
            structure.protein_atoms = [
                a for a in structure.protein_atoms if a[0] != ligand_chain
            ]
            for key in [k for k in structure.ca_order if k[0] == ligand_chain]:
                structure.ca_order.remove(key)
                structure.ca.pop(key, None)

    return structure


def _read_pdb_atoms(path: Path):
    with path.open() as handle:
        for line in handle:
            record = line[:6].strip()
            if record not in ("ATOM", "HETATM"):
                continue
            try:
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                )
                resnum = int(line[22:26])
            except ValueError:
                continue
            element = line[76:78].strip() or line[12:16].strip()[:1]
            yield (
                record,
                line[21].strip() or "A",
                resnum,
                line[17:20].strip(),
                line[12:16].strip(),
                element.upper(),
                xyz,
            )


def _split_cif_row(line: str) -> list[str]:
    """Split an mmCIF data row, honouring quoted values."""
    out, current, quote = [], [], None
    for char in line.strip():
        if quote:
            if char == quote:
                quote = None
                out.append("".join(current))
                current = []
            else:
                current.append(char)
        elif char in "'\"":
            quote = char
        elif char.isspace():
            if current:
                out.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        out.append("".join(current))
    return out


def _read_cif_atoms(path: Path):
    """Yield atoms from the ``_atom_site`` loop.

    Column *names* are read from the loop header rather than assuming an
    order, because mmCIF does not fix one and Boltz's writer is free to
    change it between versions.
    """
    columns: dict[str, int] = {}
    in_loop = False
    reading = False

    with path.open() as handle:
        for line in handle:
            stripped = line.strip()

            if stripped.startswith("loop_"):
                in_loop, reading, columns = True, False, {}
                continue

            if in_loop and stripped.startswith("_atom_site."):
                columns[stripped.split(".", 1)[1].split()[0]] = len(columns)
                continue

            if columns and not reading:
                if stripped.startswith("_") or not stripped:
                    continue
                reading = True

            if not reading:
                continue

            if not stripped or stripped.startswith(("#", "loop_", "_", "data_")):
                reading, in_loop, columns = False, False, {}
                continue

            fields = _split_cif_row(stripped)
            if len(fields) < len(columns):
                continue

            def get(*names, default=""):
                for name in names:
                    if name in columns:
                        return fields[columns[name]]
                return default

            try:
                xyz = np.array(
                    [
                        float(get("Cartn_x")),
                        float(get("Cartn_y")),
                        float(get("Cartn_z")),
                    ]
                )
            except ValueError:
                continue

            resnum_text = get("label_seq_id", "auth_seq_id", default=".")
            if resnum_text in (".", "?", ""):
                resnum_text = get("auth_seq_id", default="0")
            try:
                resnum = int(resnum_text)
            except ValueError:
                resnum = 0

            yield (
                get("group_PDB", default="ATOM").upper(),
                get("auth_asym_id", "label_asym_id", default="A"),
                resnum,
                get("label_comp_id", "auth_comp_id", default="UNK"),
                get("label_atom_id", "auth_atom_id", default=""),
                get("type_symbol", default="").upper(),
                xyz,
            )


# ---------------------------------------------------------------------------
# Numbering
# ---------------------------------------------------------------------------

def numbering_from_model(path: Path) -> list[int]:
    """Residue numbers of the AlphaFold model, in CA order.

    Boltz-2 numbers its prediction 1..N over the sequence it was given, and
    that sequence was read from this model's CA atoms. So the i-th entry here
    is what Boltz's residue i+1 actually refers to.
    """
    structure = read_structure(path, ligand_chain="")
    if not structure.ca_order:
        raise StructureError(f"no CA atoms found in {path}")
    first_chain = structure.ca_order[0][0]
    return [num for chain, num in structure.ca_order if chain == first_chain]


def renumber(residues: set[int], mapping: list[int]) -> set[int]:
    """Translate Boltz residue indices (1-based) to model numbering."""
    out = set()
    for index in residues:
        if 1 <= index <= len(mapping):
            out.add(mapping[index - 1])
    return out


# ---------------------------------------------------------------------------
# The site itself
# ---------------------------------------------------------------------------

def contact_residues(
    structure: Structure, cutoff: float = DEFAULT_CUTOFF
) -> set[int]:
    """Protein residues with any heavy atom within *cutoff* of the ligand."""
    if not structure.has_ligand:
        raise StructureError("structure holds no ligand, so it has no site")
    if not structure.protein_atoms:
        raise StructureError("structure holds no protein atoms")

    ligand = np.vstack(structure.ligand_atoms)
    protein = np.vstack([xyz for _, _, xyz in structure.protein_atoms])
    numbers = np.array([num for _, num, _ in structure.protein_atoms])

    # Chunked so a 2500-residue protein does not build one huge matrix.
    close: set[int] = set()
    for start in range(0, len(protein), 4096):
        block = protein[start:start + 4096]
        distances = np.linalg.norm(
            block[:, None, :] - ligand[None, :, :], axis=-1
        )
        hits = distances.min(axis=1) <= cutoff
        close.update(numbers[start:start + 4096][hits].tolist())

    return close


def overlap(a: set[int], b: set[int]) -> dict:
    """Jaccard and overlap coefficient between two residue sets.

    Both are reported for the same reason MIVIDIA reports both: Jaccard
    punishes a small set compared against a large one, which is exactly the
    situation here -- a contact shell is tighter than a detected pocket, so
    Jaccard understates a real match and the overlap coefficient recovers it.
    """
    shared = a & b
    union = a | b
    smaller = min(len(a), len(b))
    return {
        "n_boltz": len(a),
        "n_mividia": len(b),
        "n_shared": len(shared),
        "jaccard": len(shared) / len(union) if union else float("nan"),
        "overlap_coefficient": len(shared) / smaller if smaller else float("nan"),
    }


# ---------------------------------------------------------------------------
# Coordinates, as a second opinion
# ---------------------------------------------------------------------------

def superpose(
    mobile: dict[tuple[str, int], np.ndarray],
    target: dict[tuple[str, int], np.ndarray],
    mapping: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Kabsch superposition of shared CA atoms. Returns (rotation, translation, RMSD).

    Applied as ``xyz @ rotation + translation``.
    """
    if mapping is not None:
        mobile = {
            (chain, mapping[num - 1]): xyz
            for (chain, num), xyz in mobile.items()
            if 1 <= num <= len(mapping)
        }

    shared = sorted(
        {m[1] for m in mobile} & {t[1] for t in target}
    )
    if len(shared) < 3:
        raise StructureError(
            f"only {len(shared)} shared CA atoms; cannot superpose"
        )

    mobile_by_num = {num: xyz for (_, num), xyz in mobile.items()}
    target_by_num = {num: xyz for (_, num), xyz in target.items()}

    P = np.vstack([mobile_by_num[n] for n in shared])
    Q = np.vstack([target_by_num[n] for n in shared])

    p_centre, q_centre = P.mean(axis=0), Q.mean(axis=0)
    P0, Q0 = P - p_centre, Q - q_centre

    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    rotation = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    rotation = rotation.T

    translation = q_centre - p_centre @ rotation
    rmsd = float(
        np.sqrt(np.mean(np.sum((P0 @ rotation - Q0) ** 2, axis=1)))
    )
    return rotation, translation, rmsd


def centre_distance(point: np.ndarray | None, centre) -> float:
    """Distance between a transformed ligand centroid and a pocket centre."""
    if point is None or centre is None:
        return float("nan")
    centre = np.asarray(centre, dtype=float)
    if centre.shape != (3,) or not np.all(np.isfinite(centre)):
        return float("nan")
    return float(math.dist(point.tolist(), centre.tolist()))


# ---------------------------------------------------------------------------
# Finding the files a CSV points at
# ---------------------------------------------------------------------------

class StructureResolver:
    """Locate a structure file whose path was recorded somewhere else.

    ``collect_results.py`` writes the ``model`` column relative to wherever
    it ran, so the same results.csv resolves differently depending on the
    caller's working directory -- and a path that does not resolve looks
    exactly like a prediction that was never made. That failure is silent
    and total: every row is skipped and the run reports no overlap at all.

    So a recorded path is tried as given, then re-rooted: each directory
    from the results file outwards is tried as a base, against progressively
    shorter suffixes of the recorded path. Longest suffix wins, so the most
    specific match is taken and a bare filename is the last resort. This
    covers relative paths, absolute paths recorded on another machine, and a
    tree that has since moved.
    """

    def __init__(self, anchor: Path, max_roots: int = 4) -> None:
        anchor = Path(anchor).resolve()
        base = anchor.parent if anchor.is_file() or anchor.suffix else anchor
        self.roots = [base] + list(base.parents)[:max_roots]
        self._hint: tuple[int, int] | None = None
        self.misses: list[str] = []

    @staticmethod
    def _suffixes(recorded: Path) -> list[tuple[str, ...]]:
        parts = recorded.parts
        if recorded.is_absolute():
            parts = parts[1:]
        return [parts[i:] for i in range(len(parts))]

    def __call__(self, recorded) -> Path | None:
        if not isinstance(recorded, str) or not recorded.strip():
            return None
        candidate = Path(recorded)
        if candidate.exists():
            return candidate

        suffixes = self._suffixes(candidate)
        if not suffixes:
            return None

        # The whole table almost always shares one layout, so try the
        # combination that worked last time before searching again.
        if self._hint is not None:
            root_index, depth = self._hint
            if root_index < len(self.roots) and depth < len(suffixes):
                trial = self.roots[root_index].joinpath(*suffixes[depth])
                if trial.exists():
                    return trial

        for root_index, root in enumerate(self.roots):
            for depth, suffix in enumerate(suffixes):
                trial = root.joinpath(*suffix)
                if trial.exists():
                    self._hint = (root_index, depth)
                    return trial

        if len(self.misses) < 3:
            self.misses.append(recorded)
        return None

    def explain(self) -> str:
        """What was tried, for an error message worth reading."""
        roots = "\n".join(f"    {root}" for root in self.roots)
        examples = "\n".join(f"    {miss}" for miss in self.misses)
        return (
            f"Recorded paths such as:\n{examples}\n"
            f"were not found as given, nor under any of:\n{roots}"
        )


# ---------------------------------------------------------------------------
# Superposing where it matters
# ---------------------------------------------------------------------------

# A global fit over every CA is the wrong objective for this question. These
# are full-length AlphaFold models: 19-44% of their residues sit below pLDDT
# 70, and those tails and linkers are placed arbitrarily by AlphaFold and
# differently by Boltz-2. They dominate a least-squares fit, drag the folded
# core out of register, and carry the ligand with it.
DEFAULT_LOCAL_RADIUS = 20.0

# Enough residues for a stable three-dimensional fit with room to spare.
MIN_CORE = 12

OUTLIER_PASSES = 5

# A fit good enough to stop refining: at this RMSD the two backbones are in
# register and anything still deviating is real.
OUTLIER_FLOOR = 2.0

# Each pass keeps this share of the pairs, worst dropped. A cutoff scaled by
# the current RMSD cannot recover from a bad start -- when the fit is wrecked
# the cutoff is wrecked with it and nothing is ever dropped -- so the
# schedule shrinks regardless of how bad the fit is.
TRIM_FRACTION = 0.7

# ...but never below this share of where it started. Trimming always lowers
# RMSD, so without a floor the refinement reports a flattering number from a
# handful of residues.
KEEP_FRACTION_FLOOR = 0.4


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    p_centre, q_centre = P.mean(axis=0), Q.mean(axis=0)
    P0, Q0 = P - p_centre, Q - q_centre
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    rotation = (Vt.T @ np.diag([1.0, 1.0, d]) @ U.T).T
    translation = q_centre - p_centre @ rotation
    rmsd = float(np.sqrt(np.mean(np.sum((P0 @ rotation - Q0) ** 2, axis=1))))
    return rotation, translation, rmsd


def superpose_local(
    mobile: dict[tuple[str, int], np.ndarray],
    target: dict[tuple[str, int], np.ndarray],
    mapping: list[int] | None = None,
    centre=None,
    radius: float = DEFAULT_LOCAL_RADIUS,
    passes: int = OUTLIER_PASSES,
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Superpose on the rigid core, near *centre* when one is given.

    Returns ``(rotation, translation, rmsd, n_core, n_shared)``, applied as
    ``xyz @ rotation + translation``.

    Two corrections to a plain global fit:

    *Locality.* When a pocket centre is known, only residues whose target CA
    lies within *radius* of it take part. The question is where the ligand
    sits relative to the pocket, so the frame that matters is the local one;
    a domain 80 A away contributes nothing but leverage. The alignment uses
    backbone only, so the ligand is still free to land somewhere else -- it
    is not assumed into place.

    *Outlier rejection.* The worst-fitting pairs are dropped and the fit
    repeated, which removes whatever disorder survived the radius without
    needing pLDDT. The schedule shrinks by a fixed share rather than by a
    multiple of the current RMSD, because a wrecked fit produces a wrecked
    cutoff that discards nothing; it stops at ``OUTLIER_FLOOR`` and never
    trims past ``KEEP_FRACTION_FLOOR`` of where it started.

    If locality leaves too few residues the radius is doubled once, then
    abandoned for the global set, so a small or oddly placed pocket degrades
    rather than failing.
    """
    if mapping is not None:
        mobile = {
            (chain, mapping[num - 1]): xyz
            for (chain, num), xyz in mobile.items()
            if 1 <= num <= len(mapping)
        }

    mobile_by_num = {num: xyz for (_, num), xyz in mobile.items()}
    target_by_num = {num: xyz for (_, num), xyz in target.items()}
    shared = sorted(set(mobile_by_num) & set(target_by_num))
    if len(shared) < 3:
        raise StructureError(
            f"only {len(shared)} shared CA atoms; cannot superpose"
        )

    selected = shared
    if centre is not None:
        centre = np.asarray(centre, dtype=float)
        if centre.shape == (3,) and np.all(np.isfinite(centre)):
            for attempt_radius in (radius, radius * 2):
                near = [
                    n for n in shared
                    if np.linalg.norm(target_by_num[n] - centre) <= attempt_radius
                ]
                if len(near) >= MIN_CORE:
                    selected = near
                    break

    n_shared = len(shared)
    P = np.vstack([mobile_by_num[n] for n in selected])
    Q = np.vstack([target_by_num[n] for n in selected])
    rotation, translation, rmsd = _kabsch(P, Q)

    floor_count = max(MIN_CORE, int(round(KEEP_FRACTION_FLOOR * len(P))))
    for _ in range(passes):
        if rmsd <= OUTLIER_FLOOR:
            break
        deviations = np.linalg.norm(P @ rotation + translation - Q, axis=1)
        k = max(floor_count, int(round(TRIM_FRACTION * len(P))))
        if k >= len(P):
            break
        threshold = float(np.partition(deviations, k - 1)[k - 1])
        keep = deviations <= max(OUTLIER_FLOOR, threshold)
        if keep.all() or int(keep.sum()) < MIN_CORE:
            break
        P, Q = P[keep], Q[keep]
        rotation, translation, rmsd = _kabsch(P, Q)

    return rotation, translation, rmsd, len(P), n_shared
