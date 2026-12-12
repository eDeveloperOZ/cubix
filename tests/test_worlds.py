import json
import uuid
import numpy as np
import pytest

from cubix.lerobot import read_episode
from cubix.worlds import Experiment, score, validate

TASK = dict(
    instruction="Hold the shoulder at 0.3 radians",
    target=[0.30],
    horizon=6,
    tolerance=0.05,
    hold=2,
)


def setup_project(root):
    name = str(uuid.uuid4()).upper()
    folder = root / name
    folder.mkdir()
    (folder / "scene.json").write_text('{"fps":60}')
    (folder / "scene.bin").write_bytes(b"initial fixture")
    experiment = Experiment(root)

    def call(op, **extra):
        return experiment.dispatch(dict(project=name, op="world." + op, **extra))

    return folder, experiment, call


def test_scene_and_task_separate_checkpoints(tmp_path):
    folder, experiment, call = setup_project(tmp_path)
    config = dict(joints=["arm/shoulder"], bounds=[[-1, 1]])
    call("open", **config)
    call("configure", task=TASK)
    original = experiment.run
    (original / "RL.safetensors").touch()
    assert call("open", **config)["policies"] == ["RL"]
    assert call("configure", task=dict(TASK, target=[0.29]))["policies"] == []
    assert original != experiment.run
    assert call("configure", task=TASK)["policies"] == ["RL"]
    (folder / "scene.bin").write_bytes(b"changed scene")
    assert call("open", **config)["policies"] == []
    call("configure", task=TASK)
    assert experiment.run != original
    with pytest.raises(ValueError):
        call("start", kind="Evaluate", worlds=1, method="RL", policy="RL", manual=False)


@pytest.mark.parametrize(
    "change",
    [
        {"instruction": " "},
        {"target": [float("nan")]},
        {"target": [2]},
        {"hold": 7},
        {"tolerance": 0},
    ],
)
def test_task_validation(change):
    with pytest.raises(ValueError):
        validate(dict(TASK, **change), np.array([[-1.0, 1.0]]))


def test_tracking_score_needs_a_continuous_tail():
    states = np.zeros((7, 2, 1))
    states[-2:, 0] = 0.3
    states[-1, 1] = 0.3
    ok, reward = score(states, np.array([[0.3], [0.3]]), TASK)
    assert ok.tolist() == [True, False]
    assert reward[0] > reward[1]


def test_manual_episode_and_goals(tmp_path):
    pytest.importorskip("pandas")
    pq = pytest.importorskip("pyarrow.parquet")
    _, experiment, call = setup_project(tmp_path)
    call("open", joints=["arm/shoulder"], bounds=[[-1, 1]])
    call("configure", task=TASK)
    call("start", kind="Demonstrate", worlds=1, method="Imitation", manual=True)
    states = np.linspace(0, 0.3, 7).reshape(7, 1, 1)
    states[-2] = 0.3
    with pytest.raises(ValueError):
        call("finish", q=states[:-1], action=states[1:])
    assert experiment.summary()["episodes"] == 0
    result = call("finish", q=states, action=states[1:])
    assert result["episodes"] == result["success"] == 1
    data = next((experiment.run / "datasets").iterdir())
    assert read_episode(data, 0)["fps"] == 60
    rows = pq.read_table(data / "data")
    assert "observation.environment_state" not in rows.column_names
    np.testing.assert_allclose(rows["observation.goal"].to_pylist(), [[0.3]] * 6)
    assert (
        json.loads((data / "meta/info.json").read_text())["robot_type"]
        == "steel_editor"
    )


def test_force_changes_next_command(tmp_path):
    _, _, call = setup_project(tmp_path)
    call("open", joints=["arm/shoulder"], bounds=[[-1, 1]])
    call("configure", task=TASK)
    call("start", kind="Demonstrate", worlds=1, method="Imitation", manual=False)
    assert call("act", q=[[0.20]])["targets"][0][0] > 0.2
    assert call("act", q=[[0.40]])["targets"][0][0] < 0.4
    with pytest.raises(ValueError):
        call("act", q=[[float("nan")]])
