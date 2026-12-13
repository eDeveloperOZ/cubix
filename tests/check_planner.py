"""Compare a native planner trace to the original 30 Hz IK and reset streams."""

from pathlib import Path
import json
import sys
import numpy as np
from cubix.kinematics import build
from cubix.tabletop import interpolate
from cubix.placement import layouts, assess


def check(run):
    (taskfile,) = (run / "projects").glob("*/cubix-task.json")
    project = taskfile.parent
    task = json.loads(taskfile.read_text())["task"]
    goal = task["placement"]
    entities = json.loads((project / "editor.json").read_text())["entities"]
    labels = json.loads((project / (goal["destination"] + ".json")).read_text())[
        "joints"
    ]["label"]
    release = 0.042 if labels == ["tray_free"] else 0.066
    paths = sorted(project.glob("experiments/*/placement-round-*.safetensors"))
    assert paths
    worst = 0
    import mlx.core as mx

    for i, file in enumerate(paths, 1):
        d = {k: np.array(v) for k, v in mx.load(str(file)).items()}
        points, _ = layouts(entities, goal, len(d["xy_mm"]), i, True)
        np.testing.assert_array_equal(d["xy_mm"], points.astype("f"))
        ok, reward = assess(d["samples"], task["hold"])
        np.testing.assert_array_equal(ok, d["success"])
        np.testing.assert_allclose(reward, d["reward"], atol=1e-5, rtol=0)
        for j, (xy, offset) in enumerate(zip(points, d["candidates_mm"], strict=True)):
            keys = build(
                Path("examples/tabletop/scene.xml"),
                xy[:2] / 1000,
                (xy[2:] + offset) / 1000,
                release_z=release,
            )["keyframes"]
            command = interpolate(
                [k["time"] for k in keys], np.array([k["joints"] for k in keys]), 30
            )
            worst = max(worst, np.abs(command - d["action"][:, j]).max())
        print("round", i, ok.sum(), "of", len(ok))
    print("Maximum IK command difference", worst, "rad")
    assert worst < 1e-5


if __name__ == "__main__":
    check(Path(sys.argv[1]))
