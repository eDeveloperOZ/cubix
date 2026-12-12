"""Calibrate a red cube detector from initial SO-101 wrist observations."""

import json
import numpy as np
from .workspace import mlx, LOW, HIGH

HEIGHT, WIDTH = 360, 640


def pixels(path):
    return np.fromfile(path, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)


def centroid(frame):
    mx = mlx()
    b, g, r = [mx.array(frame[:, :, i].copy()).astype(mx.float32) for i in range(3)]
    mask = ((r > 75) & (r > 1.48 * g) & (r > 1.42 * b) & (g < 1.32 * b + 5)).astype(
        mx.float32
    )
    count = mx.sum(mask)
    if count.item() < 80:
        raise ValueError("Cube not visible in the initial wrist view")
    return mx.stack(
        [
            mx.sum(mx.sum(mask, axis=0) * mx.arange(WIDTH)) / count,
            mx.sum(mx.sum(mask, axis=1) * mx.arange(HEIGHT)) / count,
        ]
    )


def features(uv):
    mx = mlx()
    x, y = uv[:, 0], uv[:, 1]
    return mx.stack([mx.ones_like(x), x, y, x * y, x * x, y * y], axis=1)


def fit(tmp, grid, run):
    mx = mlx()
    uv = mx.stack([centroid(pixels(tmp / f"grid-{i}.bgra")) for i in range(len(grid))])
    center, scale = mx.mean(uv, axis=0), mx.std(uv, axis=0)
    if mx.min(scale).item() < 1:
        raise ValueError("Insufficient image variation")
    design = features((uv - center) / scale)
    labels = mx.array([item["mm"][:2] for item in grid], dtype=mx.float32)
    weights = mx.zeros((design.shape[1], 2))
    # Full-batch gradient descent on a small quadratic camera calibration.
    gram = design.T @ design
    rhs = design.T @ labels
    rate = 1 / mx.sum(design * design)
    for i in range(800):
        weights = weights - rate * (gram @ weights - rhs)
        if i % 50 == 0:
            mx.eval(weights)
    error = mx.max(mx.abs(design @ weights - labels)).item()
    if not np.isfinite(error) or error > 6:
        print("Wrist calibration", np.array(uv).tolist(), flush=True)
        raise ValueError(f"Poor calibration, maximum coordinate error {error:.2f} mm")
    mx.save_safetensors(
        str(run / "vision.safetensors"),
        dict(center=center, scale=scale, weights=weights),
    )


def estimate(path, run):
    mx = mlx()
    model = mx.load(str(run / "vision.safetensors"))
    xy = np.array(
        features(((centroid(pixels(path)) - model["center"]) / model["scale"])[None])
        @ model["weights"]
    )[0]
    if (
        not np.isfinite(xy).all()
        or np.any(xy < LOW[:2] - 6)
        or np.any(xy > HIGH[:2] + 6)
    ):
        raise ValueError("Cube outside the calibrated view")
    return np.clip(xy, LOW[:2], HIGH[:2]).tolist()


def test(folder, tmp, run):
    points = json.loads((folder / "validation.json").read_text())
    predicted = [estimate(tmp / f"test-{i}.bgra", run) for i in range(len(points))]
    errors = np.linalg.norm(np.asarray(predicted) - np.array(points)[:, :2], axis=1)
    (run / "vision-results.json").write_text(
        json.dumps(
            dict(mm=points, predicted=predicted, errors=errors.tolist()), indent=2
        )
    )
    return f"Wrist localization ({len(points)}) · mean {errors.mean():.2f} mm · max {errors.max():.2f} mm"
