"""Tests for EmbodimentContract validation and multi-episode LeRobotDataset v3.0 workflows."""

import json

import numpy as np
import pytest

from cubix.embodiment import EmbodimentContract
from cubix.lerobot import (
    filter_episodes,
    list_episodes,
    merge_datasets,
    read_dataset,
    read_episode,
    trim_episode,
)
from cubix.recording import export_episodes


def test_embodiment_contract_converts_units_order_and_action_mode():
    contract = EmbodimentContract(
        target_joints=("j_a", "j_b"),
        joint_map={"j_a": "motor_2", "j_b": "motor_1"},
        source_unit="deg",
        target_unit="rad",
        expected_fps=30.0,
        fps_tolerance=0.5,
        source_action_mode="delta",
        target_action_mode="absolute",
        target_low=(-3.14, -3.14),
        target_high=(3.14, 3.14),
    )
    episode = {
        "state": np.array([[0.0, 90.0], [10.0, 90.0]], dtype=np.float32),
        "action": np.array([[10.0, 0.0], [5.0, -10.0]], dtype=np.float32),
        "state_names": np.array(["motor_1", "motor_2"]),
        "action_names": np.array(["motor_1", "motor_2"]),
        "timestamp": np.array([0.0, 1.0 / 30.0], dtype=np.float32),
        "fps": 30.0,
    }
    aligned = contract.align_episode(episode)
    assert aligned["state_names"].tolist() == ["j_a", "j_b"]
    np.testing.assert_allclose(aligned["state"][0], [np.pi / 2, 0.0], atol=1e-5)
    np.testing.assert_allclose(aligned["action"][0], [np.pi / 2, np.deg2rad(10.0)], atol=1e-5)

    # Reject bad fps, non-monotonic timestamps, missing joint, or out-of-bounds actions.
    with pytest.raises(ValueError, match="Frame rate"):
        contract.align_episode({**episode, "fps": 60.0})
    with pytest.raises(ValueError, match="strictly increasing"):
        contract.align_episode({**episode, "timestamp": np.array([0.1, 0.1], dtype=np.float32)})
    with pytest.raises(ValueError, match="exceed target joint bounds"):
        contract.align_episode({**episode, "state": np.array([[0.0, 400.0], [0.0, 400.0]], dtype=np.float32)})


def test_lerobot_multi_episode_trim_filter_and_merge(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    task = {
        "instruction": "Reach 2-DOF targets",
        "joints": ["base_hinge", "elbow_hinge"],
        "fps": 30,
        "robot_type": "planar2dof",
    }
    ep_short = {
        "q": np.linspace(0.0, 0.2, 5 * 2, dtype=np.float32).reshape(5, 2),
        "action": np.linspace(0.05, 0.25, 4 * 2, dtype=np.float32).reshape(4, 2),
        "goal": np.array([0.2, 0.2], dtype=np.float32),
        "success": True,
    }
    ep_long = {
        "q": np.linspace(0.0, 0.4, 9 * 2, dtype=np.float32).reshape(9, 2),
        "action": np.linspace(0.05, 0.45, 8 * 2, dtype=np.float32).reshape(8, 2),
        "goal": np.array([0.4, 0.4], dtype=np.float32),
        "success": False,
    }
    ds1 = export_episodes(
        tmp_path / "ds1",
        task,
        [ep_short, ep_long],
        splits={"train": "0:1", "held_out": "1:2"},
    )
    ds2 = export_episodes(tmp_path / "ds2", task, [ep_short])

    assert list_episodes(ds1) == [0, 1]
    info = json.loads((ds1 / "meta/info.json").read_text())
    assert info["splits"] == {"train": "0:1", "held_out": "1:2"}
    episodes = read_dataset(ds1)
    assert [len(e["state"]) for e in episodes] == [4, 8]

    trimmed = trim_episode(episodes[1], 2, 6)
    assert len(trimmed["state"]) == 4
    assert trimmed["timestamp"][0] == pytest.approx(0.0)
    assert trimmed["frame_index"].tolist() == [0, 1, 2, 3]

    kept = filter_episodes(episodes, min_frames=6, fps=30.0)
    assert len(kept) == 1 and len(kept[0]["state"]) == 8

    merged = merge_datasets([ds1, ds2], tmp_path / "merged")
    assert list_episodes(merged) == [0, 1, 2]
    np.testing.assert_allclose(read_episode(merged, 2)["state"], ep_short["q"][:-1])
