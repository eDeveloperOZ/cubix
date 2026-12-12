from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cubix.task import Reach, rollout
from cubix.steel import fingerprint

TASK = Reach.load(Path(__file__).parents[1] / "examples/so101.json")


class Fake:
    def __init__(self, worlds):
        self.start = np.zeros((worlds, len(TASK.joints)), dtype="f")

    def reset(self):
        return self.start.copy()

    def step(self, targets):
        return targets.copy()


def test_seeded_goals_expert_and_baseline():
    env = Fake(8)
    goals = TASK.goals(8, 4)
    np.testing.assert_array_equal(goals, TASK.goals(8, 4))
    assert not np.array_equal(goals, TASK.goals(8, 5))
    data = rollout(env, TASK, TASK.expert, goals)
    assert data["success"].all()
    assert np.max(np.abs(np.diff(data["q"], axis=0))) <= TASK.max_delta_rad + 1e-6
    assert not rollout(env, TASK, lambda q, g: q, goals)["success"].any()


def test_must_hold_every_joint_through_the_final_frames():
    task = replace(TASK, horizon=2, hold_frames=2)
    goals = task.goals(2, 10)
    first = goals.copy()
    first[0, 2] += task.tolerance_rad * 2
    steps = iter((first, goals))
    assert rollout(Fake(2), task, lambda q, g: next(steps), goals)[
        "success"
    ].tolist() == [False, True]


@pytest.mark.parametrize(
    "change",
    [
        dict(joints=("x", "x")),
        dict(hold_frames=61),
        dict(low=TASK.high),
        dict(max_delta_rad=float("nan")),
    ],
)
def test_invalid_task(change):
    with pytest.raises(ValueError):
        replace(TASK, **change)


def test_invalid_action():
    with pytest.raises(ValueError):
        rollout(Fake(1), TASK, lambda q, g: q * np.nan, TASK.goals(1, 1))


def test_fingerprint_includes_scene_and_task(tmp_path):
    for name in ("scene.json", "scene.bin", "task.json"):
        (tmp_path / name).write_bytes(b"1")
    task = tmp_path / "task.json"
    for name in ("scene.json", "scene.bin", "task.json"):
        old = fingerprint(tmp_path, task)
        (tmp_path / name).write_bytes(b"2")
        assert old != fingerprint(tmp_path, task)
