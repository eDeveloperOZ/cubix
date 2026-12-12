import json
from pathlib import Path
import numpy as np
import pytest

from cubix.lerobot import read_episode
from cubix.recording import export, SHARD, TASK
from cubix.studio import Session
from cubix.workspace import validate

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/tabletop"


def test_grid_and_holdout_are_disjoint():
    train = [d["mm"] for d in json.loads((EXAMPLE / "grid.json").read_text())]
    test = json.loads((EXAMPLE / "validation.json").read_text())
    validate(train + test)
    assert len(train) == 25 and len(test) == 16
    assert len(set(map(tuple, train + test))) == 41
    for start in (0, 2):
        pairs = {tuple(p[start : start + 2]) for p in train}
        assert len(pairs) == 25
        assert sum(tuple(p[start : start + 2]) not in pairs for p in test) == 12


@pytest.mark.parametrize(
    "point",
    [[189, -40, 200, 80], [212, -42, 230, 106], [210, -50, np.nan, 70], [210, -50]],
)
def test_reject_extrapolation(point):
    with pytest.raises(ValueError):
        validate([point])


def test_reference_has_no_dependency_on_mlx(tmp_path):
    session = Session(EXAMPLE, tmp_path / "studio", tmp_path)
    msg = dict(op="plan", mm=session.grid[0]["mm"], model="Demo", demo=0)
    actions = session.request(msg)["action"]
    assert np.asarray(actions).shape == (248, 6)
    assert session.request(dict(msg, mm=[192, -74, 229, 94]))["action"] == actions
    with pytest.raises(ValueError):
        session.request(dict(msg, demo=-1))


def test_export_two_episodes(tmp_path):
    pd = pytest.importorskip("pandas")
    pq = pytest.importorskip("pyarrow.parquet")
    task = json.loads((EXAMPLE / "task.json").read_text())
    root = tmp_path / "demo"
    state = np.arange(4 * 2 * 6, dtype="f").reshape(4, 2, 6)
    action = state[1:] + 10
    positions = state.reshape(4, 2, 2, 3) * 0.001
    args = (root, task, state, action, positions, [True, False])
    export(*args)
    for i in range(2):
        episode = read_episode(root, i)
        np.testing.assert_array_equal(episode["state"], state[:-1, i])
        np.testing.assert_array_equal(episode["action"], action[:, i])
        np.testing.assert_allclose(episode["timestamp"], np.arange(3) / 30)
    data = pq.read_table(root / "data" / SHARD)
    assert data["next.done"].to_pylist() == [False, False, True] * 2
    assert data["next.success"].to_pylist() == [False, False, True, False, False, False]
    assert data["index"].to_pylist() == list(range(6))
    np.testing.assert_array_equal(
        data["observation.environment_state"][3].as_py(), positions[0, 1].ravel()
    )
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    assert tasks.loc[TASK, "task_index"] == 0
    meta = pq.read_table(root / "meta/episodes" / SHARD).to_pylist()
    assert [(r["dataset_from_index"], r["dataset_to_index"]) for r in meta] == [
        (0, 3),
        (3, 6),
    ]
    np.testing.assert_allclose(meta[1]["stats/action/mean"], action[:, 1].mean(0))
    summary = json.loads((root / "meta/stats.json").read_text())
    assert summary["action"]["count"] == [6]
    with pytest.raises(FileExistsError):
        export(*args)
    state[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        export(tmp_path / "bad", *args[1:])
    assert not (tmp_path / "bad").exists()
