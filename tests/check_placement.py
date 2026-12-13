"""Check renders, reset diversity and held-out results from a fresh goal run."""

import sys
from pathlib import Path

import av
import numpy as np


def image(path):
    with av.open(str(path)) as source:
        return next(source.decode(video=0)).to_ndarray(format="rgb24").astype("i")


def check(run):
    projects = run / "projects"
    (frames,) = projects.glob("check-*")
    start = image(frames / "build.png")
    for name in ("task", "reopened", "goal"):
        delta = np.abs(start - image(frames / f"{name}.png")).max(axis=2)
        changed = np.count_nonzero(delta > 10)
        print(f"{name} · {changed} pixels changed by over 10/255")
        if name == "goal":
            assert changed > 80, "Goal preview should move the object"
        else:
            assert changed < 80, "The robot, materials or camera changed"
    (weights,) = projects.glob("*/experiments/*/Placement.safetensors")
    layouts = []
    for path in sorted(weights.parent.glob("placement-round-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            assert data["samples"].shape == (249, 4, 9)
            layouts.extend(data["xy_mm"])
            print(path.name, data["success"].sum(), "of 4")
    assert len(layouts) >= 8
    for axis in np.array(layouts).T:
        assert len(set(axis)) == len(layouts), "Repeated randomized axis"
    with np.load(
        weights.parent / "Placement-evaluation.npz", allow_pickle=False
    ) as data:
        assert data["success"].tolist() == [True]
        assert not np.any(np.all(data["xy_mm"] == layouts, axis=1))
        print("Held-out placement passed", data["xy_mm"].round(1))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
