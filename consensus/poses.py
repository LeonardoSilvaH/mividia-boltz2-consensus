"""CoBDock pose centroids, read from ``pose_data.json``.

MIVIDIA's delta is a PLANTS score, and a PLANTS score belongs to a *pose* --
a specific placement of the ligand with coordinates. Those coordinates are
already in the file steps 02 and 03 read, under ``center_x/y/z``, so the
MIVIDIA side of a site comparison needs no extra data and none of the
multi-gigabyte result tree.

The nesting is CoBDock's, and is taken from how
``MIVIDIA-project/Scripts/03_compute_delta_scores.py`` walks it::

    pose_data["{Protein}_{Drug}"]["{Mutation}"]["{chain}"]["{rank}"]["{pose}"]

The chain level holds exactly one key (``get_chain_name`` takes the first),
and the mutation key is CoBDock's own spelling -- ``ACVR1.G328E``,
``KRAS-G12D`` or a bare ``G12D`` -- which ``normalize_variant`` already
folds to one form.

Coordinate frame: CoBDock docks into the AlphaFold model, so these centroids
are in the model's frame. Target preparation protonates but does not move
heavy atoms, so the model is a valid reference for superposing a Boltz-2
prediction onto. That assumption is worth remembering if the pipeline ever
starts minimising the target.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .keys import normalize_drug, normalize_gene, normalize_variant

CENTRE_KEYS = ("center_x", "center_y", "center_z")


@dataclass(frozen=True)
class Pose:
    """One docked placement: where it sits and what PLANTS thought of it."""

    pose: str
    centre: np.ndarray
    score: float

    def __repr__(self) -> str:  # keep test failures readable
        x, y, z = self.centre
        return f"Pose({self.pose!r}, ({x:.2f}, {y:.2f}, {z:.2f}), {self.score})"


class PoseDataError(ValueError):
    """pose_data.json could not be read, or is not shaped as expected."""


def _centre(record: dict) -> np.ndarray | None:
    try:
        return np.array([float(record[k]) for k in CENTRE_KEYS], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None


def _score(record: dict) -> float:
    try:
        return float(record["total_score"])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def load_pose_centroids(path: Path) -> dict:
    """``(gene, mutation, drug, pocket_rank) -> [Pose, ...]``.

    ``mutation`` is normalized, so wild-type entries -- whose CoBDock key is
    the load-bearing typo ``WILD-TYE`` -- drop out here rather than being
    silently matched against a mutant.

    Poses with no usable centroid are skipped; a pocket left with none is
    omitted entirely, so an empty list never reaches the caller.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise PoseDataError(f"could not read {path}: {error}") from error

    if not isinstance(data, dict):
        raise PoseDataError(f"{path} is not a JSON object")

    out: dict[tuple[str, str, str, int], list[Pose]] = {}

    for complex_name, mutations in data.items():
        if "_" not in str(complex_name) or not isinstance(mutations, dict):
            continue
        protein, drug_name = str(complex_name).split("_", 1)
        gene = normalize_gene(protein)
        drug = normalize_drug(drug_name)

        for mutation_key, chains in mutations.items():
            mutation = normalize_variant(gene, str(mutation_key))
            if mutation is None or not isinstance(chains, dict):
                continue

            for pockets in chains.values():       # exactly one chain
                if not isinstance(pockets, dict):
                    continue
                for rank, poses in pockets.items():
                    if not isinstance(poses, dict):
                        continue
                    try:
                        pocket_rank = int(rank)
                    except (TypeError, ValueError):
                        continue

                    found = []
                    for pose_id, record in poses.items():
                        if not isinstance(record, dict):
                            continue
                        centre = _centre(record)
                        if centre is None or not np.all(np.isfinite(centre)):
                            continue
                        found.append(Pose(str(pose_id), centre, _score(record)))

                    if found:
                        key = (gene, mutation, drug, pocket_rank)
                        out.setdefault(key, []).extend(found)

    if not out:
        raise PoseDataError(
            f"{path} yielded no pose centroids. Expected the CoBDock nesting "
            "'PROTEIN_Drug' -> mutation -> chain -> pocket rank -> pose, with "
            "center_x/center_y/center_z on each pose."
        )
    return out


def best_pose(poses: list[Pose]) -> Pose | None:
    """The pose MIVIDIA's delta came from: lowest PLANTS total_score.

    More negative is a better CHEMPLP score, matching ``get_best_pose`` in
    03_compute_delta_scores.py. Poses with no numeric score are not eligible,
    exactly as there.
    """
    scored = [p for p in poses if np.isfinite(p.score)]
    return min(scored, key=lambda p: p.score) if scored else None


def top_poses(poses: list[Pose], n: int) -> list[Pose]:
    """The *n* best-scoring poses, best first.

    MIVIDIA's delta comes from the top-scoring pose, but CHEMPLP's ranking
    within a pocket is not authoritative -- the runner-up is often a
    fraction of a unit behind. Letting the next few poses count asks the
    fairer question: did Boltz-2 agree with any placement PLANTS liked,
    rather than with the single one it happened to rank first.
    """
    scored = [pose for pose in poses if np.isfinite(pose.score)]
    return sorted(scored, key=lambda pose: pose.score)[:max(1, n)]


def nearest_pose(poses: list[Pose], point: np.ndarray) -> tuple[Pose | None, float]:
    """The pose closest to *point*, and that distance.

    A diagnostic, not the measure: if the best-scoring pose is far from
    Boltz-2's ligand but some other pose is close, the two pipelines found
    the same site and disagreed about which placement in it wins.
    """
    if point is None or not len(poses):
        return None, float("nan")
    distances = [float(np.linalg.norm(p.centre - point)) for p in poses]
    index = int(np.argmin(distances))
    return poses[index], distances[index]
