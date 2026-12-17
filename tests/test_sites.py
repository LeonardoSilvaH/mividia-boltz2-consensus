"""Binding-site comparison, on structures whose answer is known by construction.

The geometry here is deliberately simple: CA atoms spaced ~5 A along an arc,
and one ligand atom at the midpoint between residues 3 and 4. That midpoint
is ~2.5 A from each of those two and over 7 A from every other residue, so
the contact set at a 4.5 A cutoff can only be {3, 4}. Any other answer is the
code being wrong, not the geometry being ambiguous.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensus.sites import (  # noqa: E402
    StructureError,
    centre_distance,
    contact_residues,
    numbering_from_model,
    overlap,
    read_structure,
    renumber,
    superpose,
)

N_RESIDUES = 10


def ca_position(index: int) -> np.ndarray:
    """Residue *index* (0-based) on a gentle arc, ~5 A apart, not collinear."""
    return np.array(
        [5.0 * index, 3.0 * math.sin(index * 0.6), 3.0 * math.cos(index * 0.6)]
    )


def write_pdb(path: Path, first_resnum: int, ligand: bool,
              offset: np.ndarray | None = None) -> Path:
    offset = np.zeros(3) if offset is None else offset
    lines, serial = [], 1
    for index in range(N_RESIDUES):
        x, y, z = ca_position(index) + offset
        lines.append(
            f"ATOM  {serial:>5}  CA  ALA A{first_resnum + index:>4}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00 50.00           C"
        )
        serial += 1
    if ligand:
        x, y, z = (ca_position(2) + ca_position(3)) / 2 + offset
        lines.append(
            f"HETATM{serial:>5}  C1  LIG B   1    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00 50.00           C"
        )
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


CIF = """data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 C CA ALA A 1 0.000 0.000 3.000
ATOM 2 C CA ALA A 2 5.000 1.694 2.476
ATOM 3 C CA ALA A 3 10.000 2.794 0.871
ATOM 4 C CA ALA A 4 15.000 2.822 -0.995
HETATM 5 C C1 LIG B . 12.500 2.808 -0.062
#
"""


def test_contacts_are_the_two_nearest_residues(tmp_path):
    path = write_pdb(tmp_path / "pred.pdb", first_resnum=1, ligand=True)
    structure = read_structure(path)
    assert structure.has_ligand
    assert contact_residues(structure, cutoff=4.5) == {3, 4}


def test_cutoff_is_honoured(tmp_path):
    path = write_pdb(tmp_path / "pred.pdb", first_resnum=1, ligand=True)
    structure = read_structure(path)
    assert contact_residues(structure, cutoff=1.0) == set()
    assert contact_residues(structure, cutoff=10.0) > {3, 4}


def test_a_structure_without_a_ligand_is_refused(tmp_path):
    path = write_pdb(tmp_path / "apo.pdb", first_resnum=1, ligand=False)
    structure = read_structure(path)
    assert not structure.has_ligand
    with pytest.raises(StructureError, match="no ligand"):
        contact_residues(structure)


def test_cif_is_parsed_by_column_name(tmp_path):
    path = tmp_path / "pred.cif"
    path.write_text(CIF)
    structure = read_structure(path)
    assert structure.has_ligand
    assert contact_residues(structure, cutoff=4.5) == {3, 4}


def test_cif_and_pdb_agree(tmp_path):
    cif = tmp_path / "a.cif"
    cif.write_text(CIF)
    from_cif = contact_residues(read_structure(cif), cutoff=4.5)

    pdb = write_pdb(tmp_path / "a.pdb", first_resnum=1, ligand=True)
    from_pdb = contact_residues(read_structure(pdb), cutoff=4.5)
    assert from_cif == from_pdb


# ---------------------------------------------------------------------------
# The numbering trap
# ---------------------------------------------------------------------------

def test_numbering_is_read_from_the_model(tmp_path):
    model = write_pdb(tmp_path / "ranked_0.pdb", first_resnum=101, ligand=False)
    assert numbering_from_model(model) == list(range(101, 101 + N_RESIDUES))


def test_renumbering_bridges_the_two_conventions(tmp_path):
    # Boltz numbers its prediction 1..N; the AlphaFold model it was folded
    # from starts at 101. Without this mapping the comparison below finds
    # zero shared residues, which reads as "different site" rather than as a
    # units error -- the whole reason this function exists.
    prediction = write_pdb(tmp_path / "pred.pdb", first_resnum=1, ligand=True)
    model = write_pdb(tmp_path / "ranked_0.pdb", first_resnum=101, ligand=False)

    raw = contact_residues(read_structure(prediction), cutoff=4.5)
    assert raw == {3, 4}

    mapped = renumber(raw, numbering_from_model(model))
    assert mapped == {103, 104}

    mividia_pocket = {103, 104, 105}
    assert overlap(raw, mividia_pocket)["n_shared"] == 0      # the trap
    assert overlap(mapped, mividia_pocket)["n_shared"] == 2   # the fix


def test_renumbering_drops_indices_outside_the_model():
    assert renumber({1, 99}, [101, 102, 103]) == {101}


# ---------------------------------------------------------------------------
# Overlap measures
# ---------------------------------------------------------------------------

def test_overlap_measures():
    measures = overlap({103, 104}, {103, 104, 105})
    assert measures["n_shared"] == 2
    assert measures["jaccard"] == pytest.approx(2 / 3)
    # A contact shell is smaller than a pocket, so Jaccard understates the
    # match and the overlap coefficient recovers it. Both are reported.
    assert measures["overlap_coefficient"] == pytest.approx(1.0)


def test_disjoint_sites_score_zero():
    measures = overlap({1, 2, 3}, {50, 51})
    assert measures["n_shared"] == 0
    assert measures["jaccard"] == 0.0
    assert measures["overlap_coefficient"] == 0.0


def test_empty_sets_do_not_divide_by_zero():
    measures = overlap(set(), set())
    assert math.isnan(measures["jaccard"])
    assert math.isnan(measures["overlap_coefficient"])


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------

def test_superposition_recovers_a_known_shift(tmp_path):
    shift = np.array([25.0, -4.0, 7.0])
    prediction = write_pdb(tmp_path / "pred.pdb", first_resnum=1, ligand=True)
    model = write_pdb(
        tmp_path / "ranked_0.pdb", first_resnum=101, ligand=False, offset=shift
    )

    predicted = read_structure(prediction)
    reference = read_structure(model, ligand_chain="").ca
    mapping = numbering_from_model(model)

    rotation, translation, rmsd = superpose(predicted.ca, reference, mapping)
    assert rmsd == pytest.approx(0.0, abs=1e-6)

    # The ligand, carried into the model's frame, must land where it sat
    # relative to the protein -- between residues 3 and 4, now shifted.
    #
    # Tolerance is 1e-3 A because that is what PDB stores: coordinates are
    # written to three decimals, so the file cannot round-trip an exact
    # float. The expected value here is computed from unrounded positions.
    centroid = predicted.ligand_centroid() @ rotation + translation
    expected = (ca_position(2) + ca_position(3)) / 2 + shift
    assert centroid == pytest.approx(expected, abs=1e-3)


def test_superposition_needs_enough_shared_atoms(tmp_path):
    prediction = write_pdb(tmp_path / "pred.pdb", first_resnum=1, ligand=True)
    predicted = read_structure(prediction)
    with pytest.raises(StructureError, match="cannot superpose"):
        superpose(predicted.ca, {("A", 900): np.zeros(3)})


def test_centre_distance_handles_missing_values():
    assert math.isnan(centre_distance(None, np.zeros(3)))
    assert math.isnan(centre_distance(np.zeros(3), None))
    assert math.isnan(centre_distance(np.zeros(3), np.array([np.nan] * 3)))
    assert centre_distance(np.array([3.0, 4.0, 0.0]), np.zeros(3)) == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Finding the structures a results.csv points at
# ---------------------------------------------------------------------------

class TestStructureResolver:
    """A path that does not resolve looks exactly like a missing prediction.

    collect_results.py records the model column relative to wherever it ran,
    so the same results.csv resolves differently per caller. When it fails it
    fails for every row at once, and the run reports no site agreement rather
    than reporting that it could not find anything.
    """

    @staticmethod
    def tree(tmp_path):
        from consensus.sites import StructureResolver

        (tmp_path / "work").mkdir()
        results = tmp_path / "work" / "results.csv"
        results.write_text("job,model\n")
        target = tmp_path / "out" / "KRAS" / "model_0.cif"
        target.parent.mkdir(parents=True)
        target.write_text("x")
        return StructureResolver(results), target

    def test_a_path_recorded_above_the_results_file_is_found(self, tmp_path):
        """The real case: 'boltz2_out/...' written from the repo root."""
        resolve, target = self.tree(tmp_path)
        assert resolve("out/KRAS/model_0.cif") == target

    def test_an_absolute_path_from_another_machine_is_re_rooted(self, tmp_path):
        resolve, target = self.tree(tmp_path)
        assert resolve("/somewhere/else/out/KRAS/model_0.cif") == target

    def test_an_existing_path_is_taken_as_given(self, tmp_path):
        resolve, target = self.tree(tmp_path)
        assert resolve(str(target)) == target

    def test_a_genuinely_missing_structure_is_still_missing(self, tmp_path):
        resolve, _ = self.tree(tmp_path)
        assert resolve("out/KRAS/never_predicted.cif") is None

    def test_a_blank_or_absent_model_column_is_not_a_path(self, tmp_path):
        resolve, _ = self.tree(tmp_path)
        assert resolve("") is None
        assert resolve(None) is None
        assert resolve(float("nan")) is None

    def test_the_longest_matching_suffix_wins(self, tmp_path):
        """A bare filename is the last resort, never the first match."""
        resolve, target = self.tree(tmp_path)
        decoy = tmp_path / "model_0.cif"
        decoy.write_text("wrong one")
        assert resolve("out/KRAS/model_0.cif") == target

    def test_what_was_tried_is_reportable(self, tmp_path):
        resolve, _ = self.tree(tmp_path)
        resolve("out/KRAS/never_predicted.cif")
        explanation = resolve.explain()
        assert "never_predicted.cif" in explanation
        assert str(tmp_path) in explanation

    def test_the_hint_does_not_outlive_its_usefulness(self, tmp_path):
        """One layout is cached, but a row with another still resolves."""
        resolve, target = self.tree(tmp_path)
        assert resolve("out/KRAS/model_0.cif") == target

        other = tmp_path / "work" / "extra" / "model_1.cif"
        other.parent.mkdir()
        other.write_text("x")
        assert resolve("extra/model_1.cif") == other
        assert resolve("out/KRAS/model_0.cif") == target


# ---------------------------------------------------------------------------
# Superposing on the core rather than the whole chain
# ---------------------------------------------------------------------------

class TestLocalSuperposition:
    """Full-length AlphaFold models carry disordered tails.

    19-44% of residues in this dataset sit below pLDDT 70. AlphaFold and
    Boltz-2 place those arbitrarily and differently, and in a global
    least-squares fit they outvote the folded core -- which drags the
    ligand with it and reports a site disagreement that is really an
    alignment failure.
    """

    @staticmethod
    def chains():
        import numpy as np

        rng = np.random.default_rng(11)
        # A compact core, then a tail that wanders off.
        core = rng.normal(scale=8.0, size=(60, 3))
        tail = np.array([[60.0 + 3 * i, 0.0, 0.0] for i in range(40)])
        target = {("A", i + 1): xyz for i, xyz in enumerate(np.vstack([core, tail]))}

        theta = 0.9
        rotation = np.array([
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ])
        translation = np.array([15.0, -4.0, 6.0])

        mobile = {}
        for i, xyz in enumerate(core):
            mobile[("A", i + 1)] = xyz @ rotation + translation
        # The same tail, placed somewhere else entirely -- as a second fold
        # of a disordered region genuinely is.
        for i, xyz in enumerate(rng.normal(scale=40.0, size=(40, 3))):
            mobile[("A", 61 + i)] = xyz

        return mobile, target, core, rotation, translation

    def test_a_global_fit_is_wrecked_by_the_tail(self):
        from consensus.sites import superpose

        mobile, target, _, _, _ = self.chains()
        _, _, rmsd = superpose(mobile, target)
        assert rmsd > 10.0, "the failure this exists to fix"

    def test_a_local_fit_recovers_the_core(self):
        import numpy as np

        from consensus.sites import superpose_local

        mobile, target, core, _, _ = self.chains()
        _, _, rmsd, n_core, n_shared = superpose_local(
            mobile, target, centre=core.mean(axis=0), radius=20.0
        )
        assert rmsd < 0.5
        assert n_core >= 12
        assert n_shared == 100

    def test_the_recovered_transform_moves_a_ligand_correctly(self):
        import numpy as np

        from consensus.sites import superpose_local

        mobile, target, core, rotation, translation = self.chains()
        # A ligand sitting in the core, expressed in the mobile frame.
        ligand_in_target = core.mean(axis=0) + np.array([2.0, 1.0, -1.0])
        ligand_in_mobile = ligand_in_target @ rotation + translation

        fitted_rotation, fitted_translation, _, _, _ = superpose_local(
            mobile, target, centre=core.mean(axis=0), radius=20.0
        )
        moved = ligand_in_mobile @ fitted_rotation + fitted_translation
        assert np.linalg.norm(moved - ligand_in_target) < 0.5

    def test_outlier_rejection_alone_also_sheds_the_tail(self):
        """No pocket centre known: the refinement still has to work."""
        from consensus.sites import MIN_CORE, superpose_local

        mobile, target, _, _, _ = self.chains()
        _, _, rmsd, n_core, _ = superpose_local(mobile, target, centre=None)
        assert rmsd < 1.0
        assert n_core >= MIN_CORE
        # It shed the tail rather than trimming its way to a flattering
        # number on a handful of residues.
        assert n_core >= 40

    def test_a_radius_that_finds_nobody_falls_back_rather_than_failing(self):
        import numpy as np

        from consensus.sites import superpose_local

        mobile, target, _, _, _ = self.chains()
        _, _, rmsd, n_core, _ = superpose_local(
            mobile, target, centre=np.array([900.0, 900.0, 900.0]), radius=1.0
        )
        assert n_core >= 12
        assert np.isfinite(rmsd)

    def test_too_few_shared_residues_is_an_error_not_a_guess(self):
        import numpy as np
        import pytest

        from consensus.sites import StructureError, superpose_local

        with pytest.raises(StructureError):
            superpose_local(
                {("A", 1): np.zeros(3)}, {("A", 1): np.zeros(3)}
            )
