"""Check native recordings and scores using the reference math on CPU."""

import json
from pathlib import Path
import sys

import av
import numpy as np

from cubix import objectives, placement, worlds


def read(file):
    # Small, local test fixtures only. The runtime uses MLX's safetensors reader.
    with file.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        data = f.read()
    out = {}
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        assert desc["dtype"] == "F32"
        a, b = desc["data_offsets"]
        out[name] = np.frombuffer(data[a:b], dtype="<f4").reshape(desc["shape"])
    return out


def check(root):
    checked = 0
    for taskfile in root.glob("projects/*/experiments/*/task.json"):
        doc = json.loads(taskfile.read_text())
        run = taskfile.parent
        assert run.name == worlds.digest(doc)
        task = doc["task"]
        for file in run.glob("*.safetensors"):
            arrays = read(file)
            if "success" not in arrays:
                continue
            if "objects" in task:
                success, reward = objectives.score(
                    arrays["samples"], task["objects"], task["hold"]
                )
            elif "placement" in task:
                success, reward = placement.assess(arrays["samples"], task["hold"])
            else:
                success, reward = worlds.score(arrays["q"], arrays["goal"], task)
            np.testing.assert_array_equal(success, arrays["success"])
            np.testing.assert_allclose(reward, arrays["reward"], atol=1e-5, rtol=0)
            assert arrays["q"].shape[0] == len(arrays["action"]) + 1
            if "rgb" in arrays:
                with av.open(str(file.with_suffix(".mp4"))) as video:
                    frames = [float(f.pts * f.time_base) for f in video.decode(video=0)]
                fps = (
                    30
                    if "samples" in arrays
                    else json.loads((run.parents[1] / "scene.json").read_text())["fps"]
                )
                np.testing.assert_allclose(
                    frames, np.arange(len(arrays["action"])) / fps, rtol=0, atol=1e-5
                )
            checked += 1
    print(root.name, checked, "native episodes matched reference scores")
    assert checked


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(Path(name))
