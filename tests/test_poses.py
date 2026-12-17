"""CoBDock pose centroids.

The nesting under test is the one 03_compute_delta_scores.py walks:

    pose_data["{Protein}_{Drug}"]["{Mutation}"]["{chain}"]["{rank}"]["{pose}"]

so a change in CoBDock's output shape fails here rather than silently
producing an empty comparison.
"""

import json

import numpy as np
import pytest

from consensus.poses import (
    Pose,
    PoseDataError,
    best_pose,
    load_pose_centroids,
    nearest_pose,
)


def pose_record(x, y, z, score):
    return {
        "center_x": x, "center_y": y, "center_z": z,
        "size_x": 5.0, "size_y": 5.0, "size_z": 5.0,
        "total_score": score,
    }


@pytest.fixture
def pose_data(tmp_path):
    data = {
        "KRAS_Trametinib": {
            "KRAS.G12D": {
                "A": {
                    "1": {
                        "1": pose_record(10.0, 0.0, 0.0, -70.0),
                        "2": pose_record(11.0, 0.0, 0.0, -55.0),
                    },
                    "2": {
                        "1": pose_record(30.0, 0.0, 0.0, -40.0),
                    },
                },
            },
            "KRAS-WILD-TYE": {
                "A": {"1": {"1": pose_record(10.5, 0.0, 0.0, -68.0)}},
            },
        },
    }
    path = tmp_path / "pose_data.json"
    path.write_text(json.dumps(data))
    return path


def test_the_cobdock_nesting_is_read_as_documented(pose_data):
    centroids = load_pose_centroids(pose_data)
    assert ("KRAS", "KRAS-G12D", "Trametinib", 1) in centroids
    assert len(centroids[("KRAS", "KRAS-G12D", "Trametinib", 1)]) == 2


def test_pocket_rank_is_an_integer_not_the_json_string(pose_data):
    centroids = load_pose_centroids(pose_data)
    ranks = {key[3] for key in centroids}
    assert ranks == {1, 2}
    assert all(isinstance(rank, int) for rank in ranks)


def test_wild_type_is_not_mistaken_for_a_mutation(pose_data):
    """CoBDock spells it WILD-TYE. It must not become a mutation key."""
    centroids = load_pose_centroids(pose_data)
    assert all("WILD" not in key[1].upper() for key in centroids)


def test_a_pose_without_coordinates_is_skipped(tmp_path):
    data = {
        "KRAS_Trametinib": {
            "KRAS.G12D": {
                "A": {
                    "1": {
                        "1": pose_record(10.0, 0.0, 0.0, -70.0),
                        "2": {"total_score": -60.0},          # no centre
                    },
                },
            },
        },
    }
    path = tmp_path / "pose_data.json"
    path.write_text(json.dumps(data))
    poses = load_pose_centroids(path)[("KRAS", "KRAS-G12D", "Trametinib", 1)]
    assert [p.pose for p in poses] == ["1"]


def test_an_empty_pocket_says_what_shape_was_expected(tmp_path):
    path = tmp_path / "pose_data.json"
    path.write_text(json.dumps({"KRAS_Trametinib": {"KRAS.G12D": {}}}))
    with pytest.raises(PoseDataError, match="center_x"):
        load_pose_centroids(path)


def test_unreadable_json_is_not_an_empty_result(tmp_path):
    path = tmp_path / "pose_data.json"
    path.write_text("{not json")
    with pytest.raises(PoseDataError):
        load_pose_centroids(path)


def test_best_pose_is_the_most_negative_chemplp(pose_data):
    poses = load_pose_centroids(pose_data)[("KRAS", "KRAS-G12D", "Trametinib", 1)]
    assert best_pose(poses).score == -70.0


def test_best_pose_ignores_poses_with_no_numeric_score():
    poses = [
        Pose("1", np.zeros(3), float("nan")),
        Pose("2", np.zeros(3), -12.0),
    ]
    assert best_pose(poses).pose == "2"


def test_best_pose_of_nothing_scored_is_none():
    assert best_pose([Pose("1", np.zeros(3), float("nan"))]) is None


def test_nearest_pose_can_disagree_with_the_best_pose():
    """The diagnostic that separates 'wrong site' from 'wrong placement'."""
    poses = [
        Pose("1", np.array([10.0, 0.0, 0.0]), -70.0),   # best score, far
        Pose("2", np.array([0.5, 0.0, 0.0]), -40.0),    # worse score, close
    ]
    point = np.zeros(3)
    assert best_pose(poses).pose == "1"
    near, distance = nearest_pose(poses, point)
    assert near.pose == "2"
    assert distance == pytest.approx(0.5)


def test_nearest_pose_of_nothing_is_not_an_error():
    near, distance = nearest_pose([], np.zeros(3))
    assert near is None
    assert np.isnan(distance)


def test_junk_at_any_level_does_not_abort_the_read(tmp_path):
    data = {
        "not-a-complex-name": {"x": 1},
        "KRAS_Trametinib": {
            "KRAS.G12D": {"A": {"notarank": {"1": pose_record(1, 2, 3, -5.0)},
                                "1": {"1": pose_record(1, 2, 3, -5.0)}}},
            "unparseable-variant": "nonsense",
        },
    }
    path = tmp_path / "pose_data.json"
    path.write_text(json.dumps(data))
    centroids = load_pose_centroids(path)
    assert list(centroids) == [("KRAS", "KRAS-G12D", "Trametinib", 1)]
