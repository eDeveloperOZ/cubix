from types import SimpleNamespace
import json
from pathlib import Path

import numpy as np
import pytest

from cubix.tabletop import assess, experiment, interpolate, object_indices

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/tabletop"


def test_body_lookup_ignores_colliding_joint_names():
    links = [
        SimpleNamespace(name="bowl", index=3, joint_name="bowl_free"),
        SimpleNamespace(name="moving_jaw_so101_v1", index=1, joint_name="gripper"),
        SimpleNamespace(name="gripper", index=2, joint_name="wrist_roll"),
        SimpleNamespace(name="cube", index=0, joint_name="cube_free"),
    ]
    assert object_indices(links) == [0, 3, 2, 1]
    with pytest.raises(ValueError):
        object_indices(links + [links[1]])
    links[2].index = 1
    with pytest.raises(ValueError):
        object_indices(links)


def sample():
    task = dict(fps=3, lift_m=0.02, hold_s=1, settle_s=1)
    cube = np.zeros((9, 3))
    bowl = np.zeros_like(cube)
    cube[1:6, 2] = 0.07
    cube[6:, 2] = 0.02
    contacts = np.zeros((8, 5), dtype=bool)
    contacts[:5, :2] = True
    contacts[5:, 3:] = True
    return task, cube, bowl, contacts, 4


def test_continuous_lift_and_settle():
    assert assess(*sample())["success"]


@pytest.mark.parametrize(
    "failure", ["one_finger", "interrupted", "floor", "early", "late", "outside"]
)
def test_near_miss(failure):
    args = sample()
    _, cube, _, contacts, release = args
    if failure == "one_finger":
        contacts[:, 0] = False
    elif failure == "interrupted":
        contacts[2, 0] = False
    elif failure == "floor":
        contacts[2, 2] = True
    elif failure == "early":
        contacts[release, 1] = False
    elif failure == "late":
        contacts[-1, 1] = True
    elif failure == "outside":
        cube[-1, 0] = 0.04
    assert not assess(*args)["success"]


def test_schedule_and_held_out_split():
    data = json.loads((EXAMPLE / "keyframes.json").read_text())
    task = json.loads((EXAMPLE / "task.json").read_text())
    assert set(map(int, data["plans"])) == set(task["train_y_mm"])
    assert set(task["test_y_mm"]).isdisjoint(task["train_y_mm"])
    for frames in data["plans"].values():
        commands = interpolate(data["times"], np.array(frames), task["fps"])
        assert commands.shape == (248, 6)
        np.testing.assert_array_equal(commands[0], np.zeros(6))
        assert np.isfinite(commands).all()


def test_reject_training_leakage(tmp_path):
    task = json.loads((EXAMPLE / "task.json").read_text())
    task["test_y_mm"].append(task["train_y_mm"][0])
    (tmp_path / "task.json").write_text(json.dumps(task))
    (tmp_path / "keyframes.json").write_text("{}")
    with pytest.raises(ValueError, match="disjoint"):
        experiment(tmp_path, tmp_path / "run")
