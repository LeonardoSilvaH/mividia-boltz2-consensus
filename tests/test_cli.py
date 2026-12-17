"""The command line, including how it behaves when the inputs are not there.

A missing input is the most likely first experience of this repository on a
new machine, because neither pipeline commits its outputs. It should say what
is missing and what produces it, not raise FileNotFoundError from inside
pandas.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
BUILD = ROOT / "scripts" / "build_consensus.py"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BUILD), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_missing_inputs_are_reported_together(tmp_path):
    result = run(
        "--mividia", "nowhere/docking_summary.csv",
        "--boltz2", "nowhere/deltas.csv",
        "--matched", "nowhere/02_matched_pockets.csv",
        "--out", str(tmp_path),
    )
    assert result.returncode == 2
    # All three, from one run -- not one per attempt.
    assert "docking_summary.csv" in result.stderr
    assert "deltas.csv" in result.stderr
    assert "02_matched_pockets.csv" in result.stderr
    # And what to do about it.
    assert "03_compute_delta_scores.py" in result.stderr
    assert "collect_results.py" in result.stderr
    assert "MIVIDIA_RESULTS" in result.stderr
    # Never a bare traceback.
    assert "Traceback" not in result.stderr


def test_a_real_run_still_works(tmp_path):
    result = run(
        "--mividia", str(FIXTURES / "mividia_docking_summary.csv"),
        "--boltz2", str(FIXTURES / "boltz2_deltas.csv"),
        "--matched", str(FIXTURES / "mividia_matched_pockets.csv"),
        "--out", str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "consensus.csv").exists()


def test_optional_inputs_are_not_required(tmp_path):
    result = run(
        "--mividia", str(FIXTURES / "mividia_docking_summary.csv"),
        "--boltz2", str(FIXTURES / "boltz2_deltas.csv"),
        "--out", str(tmp_path),
    )
    assert result.returncode == 0, result.stderr


def test_a_key_mismatch_is_not_reported_as_a_result(tmp_path):
    # Renaming every gene breaks the join completely. That is a configuration
    # error, and must not look like "the pipelines disagree".
    import pandas as pd

    boltz2 = pd.read_csv(FIXTURES / "boltz2_deltas.csv")
    boltz2["gene"] = boltz2["gene"] + "X"
    path = tmp_path / "deltas.csv"
    boltz2.to_csv(path, index=False)

    result = run(
        "--mividia", str(FIXTURES / "mividia_docking_summary.csv"),
        "--boltz2", str(path),
        "--out", str(tmp_path),
    )
    assert result.returncode == 1
    assert "share no" in result.stderr
