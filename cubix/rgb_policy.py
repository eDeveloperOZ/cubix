"""Image-conditioned behavior cloning from aligned, pre-action Studio frames."""

import json
import re
import numpy as np

from .vision import pixels
from .workspace import mlx

FEATURES = 18 * 32 * 3


def camera_id(value):
    if not re.fullmatch(r"scene|(?:fixed|wrist)_[A-Fa-f0-9-]{36}", value):
        raise ValueError("Invalid camera ID")
    return value


def frame(path):
    # Preserve spatial structure and all three channels. Same preprocessing at play time.
    image = pixels(path)[:, :, :3][:, :, ::-1]
    return (
        image.reshape(18, 20, 32, 20, 3).mean(axis=(1, 3), dtype="f").reshape(-1) / 255
    )


def inputs(image, q, center, scale):
    mx = mlx()
    visual = mx.clip((image - center) / scale, -4, 4)
    return mx.concatenate([visual, q * 4], axis=1)


def network(joints):
    import mlx.nn as nn

    return nn.Sequential(
        nn.Linear(FEATURES + joints, 64), nn.Tanh(), nn.Linear(64, joints)
    )


def fit(run, camera):
    camera_id(camera)
    batches = []
    for file in sorted(run.glob("demo-*.npz")):
        with np.load(file, allow_pickle=False) as d:
            if "rgb" in d and d["camera"].item() == camera and d["success"].all():
                batches.append((d["rgb"], d["q"][:-1, 0], d["action"][:, 0]))
    if not batches:
        raise ValueError(
            "Record a successful RGB episode with this camera in Demonstrate first"
        )
    rgb, q, y = [np.concatenate(column) for column in zip(*batches)]
    if not np.isfinite(rgb).all() or np.max(np.ptp(rgb, axis=0)) < 0.002:
        raise ValueError("The video is static. Choose a camera that can see the motion")
    mx = mlx()
    import mlx.nn as nn
    import mlx.optimizers as optim

    mx.random.seed(42)
    frames = mx.array(rgb)
    center = mx.mean(frames, axis=0)
    scale = mx.maximum(mx.std(frames, axis=0), 0.02)
    x = inputs(frames, mx.array(q), center, scale)
    # Predict bounded increments so long stationary tails cannot drown out
    # short moves or bias a stationary joint away from its recorded range.
    delta = mx.array(y - q)
    limits = mx.maximum(mx.max(mx.abs(delta), axis=0), 1e-5)
    low, high = mx.min(mx.array(y), axis=0), mx.max(mx.array(y), axis=0)
    target = delta / limits
    model = network(q.shape[1])
    opt = optim.Adam(learning_rate=0.001)

    def loss(net, ids):
        return mx.mean(mx.square(net(x[ids]) - target[ids]))

    gradient = nn.value_and_grad(model, loss)

    def error():
        return mx.mean(mx.square(model(x) * limits - delta)).item()

    initial = error()
    for _ in range(300):
        ids = mx.random.randint(0, len(rgb), (min(128, len(rgb)),))
        _, grads = gradient(model, ids)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    final = error()
    if not np.isfinite(final) or final >= initial:
        raise ValueError("RGB training did not reduce error")
    from mlx.utils import tree_flatten

    params = dict(tree_flatten(model.parameters()))
    params.update(center=center, scale=scale, limits=limits, low=low, high=high)
    tmp = run / "pending-rgb.safetensors"
    mx.save_safetensors(str(tmp), params, metadata={"camera": camera})
    tmp.replace(run / "RGB.safetensors")
    metrics = dict(camera=camera, frames=len(rgb), initial_mse=initial, mse=final)
    (run / "rgb-metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def load(run, bounds):
    mx = mlx()
    weights, metadata = mx.load(str(run / "RGB.safetensors"), return_metadata=True)
    center, scale = weights.pop("center"), weights.pop("scale")
    limits, low, high = [weights.pop(key) for key in ("limits", "low", "high")]
    model = network(len(bounds))
    model.load_weights(list(weights.items()))
    model.eval()

    def predict(image, q):
        if q.shape != (1, len(bounds)) or not np.isfinite(q).all():
            raise ValueError("Expected one live observation")
        x = inputs(mx.array(image[None, :]), mx.array(q), center, scale)
        action = np.array(
            mx.clip(mx.array(q) + limits * mx.clip(model(x), -1, 1), low, high)
        )
        return np.clip(action, bounds[:, 0], bounds[:, 1])

    return camera_id(metadata["camera"]), predict
