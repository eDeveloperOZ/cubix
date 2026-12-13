"""Compare a native planner trace to the original 30 Hz IK and reset streams."""

from pathlib import Path
import json
import sys
import numpy as np
from check_native_artifacts import read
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
    assert len(paths) == (2 if release == 0.042 else 4)
    worst = 0

    for i, file in enumerate(paths, 1):
        d = read(file)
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
    # Also compare the saved model on the last (varied) evaluation. This
    # checks both the evaluation seed and applying the trained release bias.
    run = paths[0].parent
    d = read(run / "Placement-evaluation.safetensors")
    bias = read(run / "Placement.safetensors")["release_mm"][0]
    points, _ = layouts(entities, goal, 1, 0, True)
    np.testing.assert_array_equal(d["xy_mm"], points.astype("f"))
    assert d["success"].tolist() == [1]
    xy = points[0]
    keys = build(
        Path("examples/tabletop/scene.xml"),
        xy[:2] / 1000,
        (xy[2:] + bias) / 1000,
        release_z=release,
    )["keyframes"]
    command = interpolate(
        [k["time"] for k in keys], np.array([k["joints"] for k in keys]), 30
    )
    worst = max(worst, np.abs(command - d["action"][:, 0]).max())
    print("Maximum IK command difference", worst, "rad")
    assert worst < 1e-5


if __name__ == "__main__":
    check(Path(sys.argv[1]))
