"""Inspect the persisted artifacts from CUBIX_AUTHOR_CHECK=1 on Metal."""

import json
from pathlib import Path
import sys

import av
import numpy as np

from cubix import rgb_policy


def check(run):
    (project,) = (run / "projects").glob("*/cubix-task.json")
    saved = json.loads(project.read_text())
    (model,) = project.parent.glob("experiments/*/RGB.safetensors")
    (trajectory,) = project.parent.glob("experiments/*/Trajectory-Evaluate.npz")
    targets = json.loads((trajectory.parent / "task.json").read_text())["task"][
        "objects"
    ]
    assert len(targets) == 2 and abs(targets[0]["rotation"][0]) == 180
    with np.load(trajectory, allow_pickle=False) as d:
        assert not d["success"].any()
        assert d["samples"][0, 0, 0, 4] > 170
    run = model.parent
    (demo,) = run.glob("demo-*.npz")
    (dataset,) = run.glob("datasets/*")
    with np.load(demo, allow_pickle=False) as d:
        camera = d["camera"].item()
        assert camera.startswith("wrist_")
        first, last = d["rgb"][[0, -1]]
        observations = d["q"][:-1]
        frames = len(d["action"])
    info = json.loads((dataset / "meta/info.json").read_text())
    key = "observation.images." + camera
    assert key in info["features"]
    path = dataset / info["video_path"].format(
        video_key=key, chunk_index=0, file_index=0
    )
    with av.open(str(path)) as container:
        times = [float(f.pts * f.time_base) for f in container.decode(video=0)]
    np.testing.assert_allclose(
        times, np.arange(frames) / info["fps"], rtol=0, atol=1e-5
    )
    with np.load(run / "RGB-evaluation.npz", allow_pickle=False) as d:
        assert d["success"].all()
        assert len(d["action"]) == frames
    source, predict = rgb_policy.load(run, np.tile([-4, 4], (len(saved["joints"]), 1)))
    assert source == camera
    # Hold proprioception constant. Check that the image affects the action.
    # Use the full observed range because clipping at the minimum command
    # can mask the effect at a joint limit.
    diff = max(
        float(np.max(np.abs(predict(first, q) - predict(last, q))))
        for q in observations
    )
    print(f"{frames} aligned frames · image-only action change {diff:.5f} rad")
    assert diff > 1e-4


if __name__ == "__main__":
    check(Path(sys.argv[1]))
