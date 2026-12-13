"""Compare Python and Swift on the same recorded pre-action states and weights."""

import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import mlx.core as mx
from cubix import learn, rgb_policy


def check(path):
    run = path.parent
    method = path.stem
    with np.load(next(run.glob("demo-*.npz")), allow_pickle=False) as d:
        q, goal = d["q"][:-1, 0], d["goal"]
        inputs = dict(q=mx.array(q), goal=mx.array(np.broadcast_to(goal, q.shape)))
        if method == "RGB":
            _, predict = rgb_policy.load(run, np.tile([-10, 10], (q.shape[1], 1)))
            inputs["rgb"] = mx.array(d["rgb"])
            actions = np.concatenate(
                [predict(rgb, row[None]) for rgb, row in zip(d["rgb"], q)]
            )
        elif method == "Imitation":
            actions = learn.load(path, 0.05)(q, goal)
        else:
            gain = mx.load(str(path))["gain"]
            actions = q + np.array(mx.clip(mx.array(goal - q) * gain, -0.05, 0.05))
        with TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "reference.safetensors")
            mx.save_safetensors(out, dict(inputs, action=mx.array(actions)))
            subprocess.run([".build/cubix-native", "compare", path, out], check=True)


for arg in sys.argv[1:]:
    check(Path(arg))
