"""Fit independent XY maps for the pick and placement keyframes on a 5 by 5 grid."""

import json
import xml.etree.ElementTree as ET
import numpy as np
from .tabletop import assess, interpolate, simulate

# Millimetres in the tabletop frame. Positive Y points toward the bowl.
LOW = np.array([190, -85, 190, 65])
HIGH = np.array([238, -25, 238, 105])


def validate(points):
    p = np.asarray(points, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 4 or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("Expected finite cube XY and bowl XY in millimetres")
    if np.any(p < LOW) or np.any(p > HIGH):
        raise ValueError("Placement outside the calibrated work areas")
    return p


def mlx():
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("Cubix requires a Metal GPU")
    mx.set_default_device(mx.gpu)
    return mx


def basis(points, start):
    mx = mlx()

    # Orthogonal polynomials on {-1,-.5,0,.5,1}. The full Cartesian product
    # makes the Gram matrix diagonal, so no CPU matrix inverse is needed.
    def axis(i):
        t = (points[:, i] - float(LOW[i])) * (2 / float(HIGH[i] - LOW[i])) - 1
        return mx.stack([mx.ones_like(t), t, t * t - 0.5, t * t * t - 0.85 * t], axis=1)

    return (axis(start)[:, :, None] * axis(start + 1)[:, None, :]).reshape(-1, 16)


def train(folder, output):
    mx = mlx()
    rows = json.loads((folder / "grid.json").read_text())
    p = validate([r["mm"] for r in rows])
    targets = np.asarray([r["q"] for r in rows], dtype="f")
    if targets.shape != (25, 15, 6) or not np.isfinite(targets).all():
        raise ValueError("Invalid keyframe grid")
    weights = {}
    for label, i, section in [("pick", 0, slice(0, 9)), ("place", 2, slice(9, 15))]:
        expected = {
            (x, y)
            for x in np.linspace(LOW[i], HIGH[i], 5)
            for y in np.linspace(LOW[i + 1], HIGH[i + 1], 5)
        }
        if set(map(tuple, p[:, i : i + 2])) != expected:
            raise ValueError("Incomplete XY grid")
        features = basis(mx.array(p), i)
        y = mx.array(targets[:, section].reshape(25, -1))
        weights[label] = (features.T @ y) / mx.sum(features * features, axis=0)[:, None]
    output.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output), weights)


def commands(folder, checkpoint, placements):
    mx = mlx()
    p = mx.array(validate(placements))
    model = mx.load(str(checkpoint))

    # Use the same single-layout GPU reduction as Studio. A batched GEMM
    # rounds differently near contacts, even with identical inputs.
    def predict_one(point):
        pick = basis(point, 0) @ model["pick"]
        place = basis(point, 2) @ model["place"]
        return mx.concatenate([pick, place], axis=1)

    frames = np.array(
        mx.concatenate([predict_one(p[i : i + 1]) for i in range(len(p))])
    ).reshape(len(placements), 15, 6)
    # The polynomial fit can overshoot when expert poses reach a mechanical stop.
    scene = ET.parse(folder / "scene.xml")
    joints = json.loads((folder / "task.json").read_text())["joints"]
    limits = np.array(
        [scene.find(f".//joint[@name='{key}']").get("range").split() for key in joints],
        dtype="f",
    )
    frames = np.clip(frames, limits[:, 0] + 1e-6, limits[:, 1] - 1e-6)
    times = json.loads((folder / "keyframes.json").read_text())["times"]
    fps = json.loads((folder / "task.json").read_text())["fps"]
    return np.stack([interpolate(times, f, fps) for f in frames], axis=1)


def evaluate(folder, run, points, *, observations=None):
    task = json.loads((folder / "task.json").read_text())
    schedule = json.loads((folder / "keyframes.json").read_text())
    release = int(
        np.ceil(
            task["fps"] * schedule["times"][schedule["phases"].index("Release") - 1]
        )
    )
    observed = points if observations is None else observations
    if len(observed) != len(points):
        raise ValueError("Mismatched observation batch")
    actions = commands(folder, run / "xy.safetensors", observed)
    data = simulate(
        folder / "scene.xml", task, np.zeros(len(points)), actions, placements=points
    )
    data.pop("offset_mm")
    np.savez_compressed(run / "xy.npz", **data, initial_mm=points, observed_mm=observed)
    results = []
    for i, point in enumerate(points):
        result = assess(
            task,
            data["position"][:, i, 0],
            data["position"][:, i, 1],
            data["contacts"][:, i],
            release,
        )
        results.append(dict(mm=point, **result))
        print(point, result, flush=True)
    (run / "xy-results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
