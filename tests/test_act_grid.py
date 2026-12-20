"""CPU-only checks for the frozen ACT transfer experiment."""

from collections import Counter
import json

import numpy as np
import pytest

from act_grid import ANCHORS, CONTROLS, digest, plan, validate_trace, verify_inputs
from cubix.act import load_safetensors_portable


def test_grid_excludes_repeats_and_controls_from_transfer():
    trials = plan()
    assert len({t["name"] for t in trials}) == len(trials) == 59
    live = Counter((t["x"], t["y"]) for t in trials if t["mode"] == "live")
    assert set(live) == {(x, y) for x in range(207, 224, 2) for y in range(-54, -37, 4)}
    assert all(n == (3 if point in ANCHORS else 1) for point, n in live.items())
    assert [t["name"] for t in trials[:2]] == ["live_215_-46_1", "live_209_-46_1"]
    assert [(t["mode"], t["x"], t["y"]) for t in trials if t["mode"] != "live"] == [
        (mode, *point) for mode in CONTROLS for point in ANCHORS
    ]


def test_grid_requires_complete_trials_and_unchanged_weights(tmp_path):
    folder = tmp_path / "Transfer/Scenes/table/experiments/task"
    folder.mkdir(parents=True)
    model = folder / "ACT.safetensors"
    model.write_bytes(b"frozen")
    (folder / "demo-1.safetensors").touch()
    (tmp_path / "demo.safetensors").touch()
    (tmp_path / "weights.sha256").write_text(digest(model))
    (tmp_path / "plan.json").write_text(json.dumps(plan()))
    with pytest.raises(ValueError, match="Missing trial"):
        verify_inputs(tmp_path)
    for trial in plan():
        (tmp_path / (trial["name"] + ".safetensors")).touch()
    assert verify_inputs(tmp_path) == model
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        verify_inputs(tmp_path)


def test_grid_recomputes_scores_and_rejects_nonfinite_samples():
    data = dict(q=np.zeros((249, 1, 6)), action=np.zeros((248, 1, 6)),
                samples=np.zeros((249, 1, 9)), success=np.zeros(1), reward=np.zeros(1))
    assert not validate_trace(data)
    data["success"][0] = 1
    with pytest.raises(AssertionError):
        validate_trace(data)
    data["samples"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="samples"):
        validate_trace(data)


def test_mlx_empty_metadata_on_recorded_sensor_inputs(tmp_path):
    header = json.dumps({"__metadata__": None, "rgb": {
        "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
    }}).encode()
    path = tmp_path / "trace.inputs"
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    tensors, metadata = load_safetensors_portable(path)
    assert metadata == {}
    np.testing.assert_array_equal(tensors["rgb"], [0])
