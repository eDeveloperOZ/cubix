import json
import uuid

import numpy as np
import pytest

from cubix import objectives, rgb_policy
from cubix.worlds import Experiment


def goal(id):
    return dict(
        id=id,
        position=[0.2, 0, 0.35],
        rotation=[180, 0, 0],
        millimeters=10,
        degrees=12,
        matchRotation=True,
    )


def test_order_rotation_and_final_hold():
    goals = [goal("a"), goal("b")]
    # T x worlds x objects x (XYZ, position error, angle error, hand distance)
    samples = np.zeros((12, 6, 2, 6))
    samples[:3, :, 0, 4] = 180
    samples[:7, :, 1, 3] = 140
    samples[-1, 1, 0, 4] = 180  # right translation, wrong orientation
    samples[-2, 2, 1, 3] = 20  # lost the second target during the hold
    samples[:9, 3, 0, 4] = 90  # order reversed
    samples[-1, 4, 0, 3] = 14  # first target slipped
    samples[:, 5, 1, 4] = 50  # disregard orientation only on request
    ok, reward = objectives.score(samples, goals, 3)
    assert ok.tolist() == [True, False, False, False, False, False]
    assert reward.argmax() == 0
    goals[1]["matchRotation"] = False
    assert objectives.score(samples, goals, 3)[0].tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]


def test_scene_goals_are_bound_to_a_snapshot(tmp_path):
    project = str(uuid.uuid4()).upper()
    folder = tmp_path / project
    folder.mkdir()
    (folder / "scene.bin").write_bytes(b"")
    (folder / "editor.json").write_text(
        json.dumps(
            {
                "entities": [
                    dict(id="a", kind="object"),
                    dict(id="b", kind="object"),
                    dict(id="fixed", kind="object", fixedBase=True),
                    dict(id="robot", kind="robot"),
                ]
            }
        )
    )
    exp = Experiment(tmp_path)

    def call(op, **args):
        return exp.dispatch(dict(project=project, op="world." + op, **args))

    config = dict(joints=["q"], bounds=[[-1, 1]])
    call("open", **config)

    def save(goals):
        return call(
            "configure",
            task=dict(
                objects=goals,
                horizon=30,
                hold=3,
                tolerance=0.1,
                instruction="Flip and stack",
                target=[0],
            ),
        )

    for invalid in (
        [],
        [goal("fixed")],
        [goal("robot")],
        [goal("a")] * 2,
        [goal("missing")],
        [dict(goal("a"), degrees=0)],
        [dict(goal("b"), position=[0, 1, -1])],
    ):
        with pytest.raises(ValueError):
            save(invalid)
    save([goal("a"), goal("b")])
    previous = exp.run
    (previous / "Trajectory.safetensors").touch()
    assert call("open", **config)["policies"] == ["Trajectory"]
    assert save([goal("b"), goal("a")])["policies"] == []
    assert exp.run != previous
    assert save([goal("a"), goal("b")])["policies"] == ["Trajectory"]


def test_camera_keys_and_frame_order(tmp_path):
    for key in ("../wrist", "other", "scene/../../", "fixed_foo", "wrist_"):
        with pytest.raises(ValueError):
            rgb_policy.camera_id(key)
    key = "wrist_" + str(uuid.uuid4())
    assert rgb_policy.camera_id(key) == key
    bgra = np.zeros((360, 640, 4), dtype=np.uint8)
    bgra[:20, :20, 2] = 255
    bgra[-20:, -20:, 0] = 255
    path = tmp_path / "feed.bgra"
    bgra.tofile(path)
    features = rgb_policy.frame(path)
    assert features.shape == (18 * 32 * 3,)
    assert features[:3].tolist() == [1, 0, 0]
    assert features[-3:].tolist() == [0, 0, 1]


def test_visual_policy_excludes_failures_and_other_cameras(tmp_path):
    for i, (key, success) in enumerate([("scene", False), ("other", True)]):
        np.savez(tmp_path / f"demo-{i}.npz", camera=key, success=[success], rgb=[])
    with pytest.raises(ValueError, match="successful"):
        rgb_policy.fit(tmp_path, "scene")
