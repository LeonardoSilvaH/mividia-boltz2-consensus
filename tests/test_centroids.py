"""Comparing every matched pocket, not whichever row came last.

Step 02 can match more than one pocket for a pair. Reducing that to one by
dict assignment picks arbitrarily and reports nothing about having picked,
so a pair whose ligand sits in its second-ranked pocket reads as a site
disagreement.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "compare_centroids.py"


def load_script():
    spec = importlib.util.spec_from_file_location("compare_centroids", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_centroids"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# A protein with a real core, so the superposition has something to hold on to
# ---------------------------------------------------------------------------

N_RESIDUES = 80
REFERENCE = np.array([
    [12 * math.cos(i / 3), 12 * math.sin(i / 3), 1.4 * i]
    for i in range(N_RESIDUES)
])
NUMBERS = list(range(5, 5 + N_RESIDUES))

POCKET_A = np.array([10.0, 2.0, 40.0])      # where pocket 1 sits
POCKET_B = np.array([-8.0, 5.0, 75.0])      # where pocket 2 sits

THETA = 0.7
ROTATION = np.array([
    [math.cos(THETA), -math.sin(THETA), 0.0],
    [math.sin(THETA), math.cos(THETA), 0.0],
    [0.0, 0.0, 1.0],
])
TRANSLATION = np.array([20.0, -11.0, 4.0])


def write_pdb(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for i, (record, res, chain, num, xyz, element) in enumerate(rows, 1):
            handle.write(
                f"{record:<6}{i:>5} {'CA' if record == 'ATOM' else 'C':^4} "
                f"{res:>3} {chain}{num:>4}    "
                f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}"
                f"{1.0:>6.2f}{0.0:>6.2f}          {element:>2}\n"
            )
        handle.write("END\n")


def build_tree(tmp_path: Path, ligand_at: np.ndarray) -> dict:
    """A model, a prediction whose ligand sits at *ligand_at*, and pose data."""
    model = tmp_path / "models" / "KRAS" / "pG12D" / "ranked_0.pdb"
    write_pdb(model, [("ATOM", "ALA", "A", n, xyz, "C")
                      for n, xyz in zip(NUMBERS, REFERENCE)])

    # The same protein in another frame, numbered 1..N as Boltz-2 writes it.
    moved = REFERENCE @ ROTATION.T + TRANSLATION
    ligand = ligand_at @ ROTATION.T + TRANSLATION
    rows = [("ATOM", "ALA", "A", i + 1, xyz, "C") for i, xyz in enumerate(moved)]
    for offset in np.array([[0.7, 0, 0], [-0.7, 0, 0], [0, 0.7, 0], [0, -0.7, 0]]):
        rows.append(("HETATM", "LIG", "B", 1, ligand + offset @ ROTATION.T, "C"))
    prediction = tmp_path / "boltz" / "KRAS__pG12D__Trametinib.pdb"
    write_pdb(prediction, rows)

    def pose(centre, score):
        return {"center_x": float(centre[0]), "center_y": float(centre[1]),
                "center_z": float(centre[2]), "total_score": score}

    pose_data = {
        "KRAS_Trametinib": {
            "KRAS.G12D": {
                "A": {
                    "1": {"1": pose(POCKET_A, -72.0), "2": pose(POCKET_A + 1.0, -60.0)},
                    "2": {"1": pose(POCKET_B, -55.0), "2": pose(POCKET_B + 1.0, -51.0)},
                },
            },
        },
    }
    (tmp_path / "pose_data.json").write_text(json.dumps(pose_data))

    (tmp_path / "results.csv").write_text(
        "gene,variant,drug,model\n"
        f"KRAS,pG12D,Trametinib,{prediction}\n"
    )
    # Both pockets matched for the same pair -- the case that was collapsing.
    (tmp_path / "matched.csv").write_text(
        "Protein,Drug,Mutation,WT_PocketRank,Mut_PocketRank\n"
        "KRAS,Trametinib,KRAS.G12D,1,1\n"
        "KRAS,Trametinib,KRAS.G12D,2,2\n"
    )
    return {
        "pose_data": tmp_path / "pose_data.json",
        "results": tmp_path / "results.csv",
        "matched": tmp_path / "matched.csv",
        "models": tmp_path / "models",
        "out": tmp_path / "out.csv",
    }


def run(paths: dict, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT),
         "--pose-data", str(paths["pose_data"]),
         "--results", str(paths["results"]),
         "--matched", str(paths["matched"]),
         "--models-root", str(paths["models"]),
         "--out", str(paths["out"]), *extra],
        capture_output=True, text=True, cwd=ROOT,
    )


# ---------------------------------------------------------------------------

def test_every_matched_pocket_is_kept_not_the_last_row():
    module = load_script()
    import io as _io

    import pandas as pd

    csv = _io.StringIO(
        "Protein,Drug,Mutation,WT_PocketRank,Mut_PocketRank\n"
        "KRAS,Trametinib,KRAS.G12D,1,1\n"
        "KRAS,Trametinib,KRAS.G12D,2,3\n"
    )
    path = Path("ignored")
    original = pd.read_csv
    pd.read_csv = lambda *a, **k: original(csv)
    try:
        ranks = module.mutant_pocket_ranks(path)
    finally:
        pd.read_csv = original

    assert ranks[("KRAS", "KRAS-G12D", "Trametinib")] == [1, 3]


def test_a_ligand_in_the_second_pocket_is_found(tmp_path):
    """The failure the collapse caused: right site, wrong pocket consulted."""
    import pandas as pd

    paths = build_tree(tmp_path, POCKET_B + np.array([1.0, 0.5, -0.5]))
    result = run(paths)
    assert result.returncode == 0, result.stderr

    per_pocket = pd.read_csv(tmp_path / "out_per_pocket.csv")
    assert set(per_pocket["pocket_rank"]) == {1, 2}
    assert set(per_pocket["n_pockets"]) == {2}

    pair = pd.read_csv(paths["out"])
    assert len(pair) == 1
    assert pair.loc[0, "pocket_rank"] == 2
    assert bool(pair.loc[0, "same_site"])
    assert pair.loc[0, "top_distance"] < 6.0


def test_the_unselected_baseline_is_reported_beside_the_best(tmp_path):
    """Choosing the closest pocket is selection on the answer. Say so."""
    paths = build_tree(tmp_path, POCKET_B + np.array([1.0, 0.5, -0.5]))
    result = run(paths)
    assert result.returncode == 0, result.stderr

    assert "1 of 1 put the ligand within" in result.stdout
    assert "0 of 1 do so in the top-ranked pocket alone" in result.stdout


def test_a_ligand_in_the_first_pocket_still_resolves_there(tmp_path):
    import pandas as pd

    paths = build_tree(tmp_path, POCKET_A + np.array([0.8, 0.0, 0.4]))
    result = run(paths)
    assert result.returncode == 0, result.stderr

    pair = pd.read_csv(paths["out"])
    assert pair.loc[0, "pocket_rank"] == 1
    assert bool(pair.loc[0, "same_site"])


def test_a_ligand_in_neither_pocket_is_excluded(tmp_path):
    import pandas as pd

    paths = build_tree(tmp_path, np.array([120.0, 120.0, 120.0]))
    result = run(paths)
    assert result.returncode == 0, result.stderr

    pair = pd.read_csv(paths["out"])
    assert not bool(pair.loc[0, "same_site"])


def test_the_superposition_recovers_the_frame_on_a_real_core(tmp_path):
    """If this drifts, every distance above is measuring the wrong thing."""
    import pandas as pd

    paths = build_tree(tmp_path, POCKET_A + np.array([0.8, 0.0, 0.4]))
    assert run(paths).returncode == 0

    pair = pd.read_csv(paths["out"])
    assert pair.loc[0, "superposition_rmsd"] < 0.1
    assert pair.loc[0, "top_distance"] < 2.0
