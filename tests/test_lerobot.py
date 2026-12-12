import json
import numpy as np
import pytest
from cubix.lerobot import read_episode

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def fixture(root, frames=(1, 0), version="v3.0"):
    (root / "meta").mkdir()
    features = {
        "observation.state": {"names": ["q"], "shape": [1]},
        "action": {"names": ["target"], "shape": [1]},
    }
    (root / "meta/info.json").write_text(
        json.dumps(dict(codebase_version=version, fps=30, features=features))
    )
    chunk = root / "data/chunk-000"
    chunk.mkdir(parents=True)
    for i, f in enumerate(frames):
        rows = pa.table(
            {
                "episode_index": [0, 7],
                "frame_index": [i, f],
                "timestamp": [i / 30, f / 30],
                "observation.state": [[99.0], [f + 0.5]],
                "action": [[99.0], [float(f)]],
            }
        )
        pq.write_table(rows, chunk / f"file-{i:03d}.parquet")


def test_shared_shards_and_feature_order(tmp_path):
    fixture(tmp_path)
    result = read_episode(tmp_path, 7)
    np.testing.assert_array_equal(result["action"], [[0], [1]])
    np.testing.assert_array_equal(result["state"], [[0.5], [1.5]])
    assert result["state_names"].tolist() == ["q"]
    assert result["fps"] == 30


@pytest.mark.parametrize(
    "episode, frames, version",
    [
        (9, (1, 0), "v3.0"),
        (7, (1, 0), "v2.1"),
        (7, (0, 0), "v3.0"),
        (7, (0, 2), "v3.0"),
    ],
)
def test_reject_incomplete_or_unknown(tmp_path, episode, frames, version):
    fixture(tmp_path, frames, version)
    with pytest.raises(ValueError):
        read_episode(tmp_path, episode)


def test_grouped_feature_names(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "meta/info.json"
    info = json.loads(path.read_text())
    info["features"]["observation.state"]["names"] = {"motors": ["motor_0"]}
    path.write_text(json.dumps(info))
    assert read_episode(tmp_path, 7)["state_names"].tolist() == ["motor_0"]
