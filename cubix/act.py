"""Portable Action Chunking + Temporal Ensembling and ACT reference checkpoint I/O.

The core buffer, window builder, and portable safetensors serializer depend only on
NumPy so tests and non-Apple-Silicon hosts run cleanly. Optional MLX training and
inference live behind local imports matching `Sources/CubixLearning/ACT.swift`.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

_DTYPE_TO_STR = {
    np.dtype("float32"): "F32",
    np.dtype("float64"): "F64",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("uint8"): "U8",
}
_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}

ACT_WEIGHT_KEYS = (
    "enc.0.weight",
    "enc.0.bias",
    "enc.1.weight",
    "enc.1.bias",
    "head.weight",
    "head.bias",
)


class ActionChunkBuffer:
    """Deterministic temporal-ensembling buffer matching `CubixRuntime.ActionChunkBuffer`."""

    def __init__(
        self,
        joints: int,
        chunk_size: int,
        ensemble_decay: float = 0.01,
        bounds: np.ndarray | None = None,
    ):
        if joints <= 0 or chunk_size <= 0 or not math.isfinite(ensemble_decay) or ensemble_decay < 0:
            raise ValueError("Invalid action chunk configuration")
        self.joints = int(joints)
        self.chunk_size = int(chunk_size)
        self.ensemble_decay = float(ensemble_decay)
        if bounds is not None:
            b = np.asarray(bounds, dtype=np.float32)
            if b.shape != (self.joints, 2) or not np.isfinite(b).all() or np.any(b[:, 0] > b[:, 1]):
                raise ValueError("Invalid action chunk bounds")
            self.bounds = b
        else:
            self.bounds = None
        self._entries: list[tuple[int, np.ndarray]] = []
        self.current_step = 0

    def reset(self) -> None:
        self._entries.clear()
        self.current_step = 0

    def push(self, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.shape != (self.chunk_size, self.joints) or not np.isfinite(arr).all():
            raise ValueError("Invalid action chunk shape or values")
        self._entries.append((self.current_step, arr.copy()))
        cutoff = self.current_step - self.chunk_size + 1
        if len(self._entries) > self.chunk_size:
            self._entries = [(s, c) for s, c in self._entries if s >= cutoff]

    def next_action(self) -> np.ndarray:
        numerator = np.zeros(self.joints, dtype=np.float64)
        denominator = 0.0
        for start_step, actions in self._entries:
            offset = self.current_step - start_step
            if 0 <= offset < self.chunk_size:
                weight = math.exp(-self.ensemble_decay * float(offset))
                numerator += weight * actions[offset].astype(np.float64)
                denominator += weight
        if denominator <= 0.0:
            raise ValueError("Empty action chunk buffer")
        action = (numerator / denominator).astype(np.float32)
        if self.bounds is not None:
            action = np.clip(action, self.bounds[:, 0], self.bounds[:, 1])
        self.current_step += 1
        return action

    def step(self, chunk: np.ndarray) -> np.ndarray:
        self.push(chunk)
        return self.next_action()


def build_chunk_windows(episodes: list[dict], chunk_size: int, *, visual: bool = False) -> dict[str, np.ndarray]:
    """Construct `(states, images, chunks)` training windows respecting episode boundaries."""
    if chunk_size < 1 or chunk_size > 64 or not episodes:
        raise ValueError("Expected non-empty episodes and valid chunk_size")
    states_list: list[np.ndarray] = []
    images_list: list[np.ndarray] = []
    chunks_list: list[np.ndarray] = []
    joints: int | None = None

    for ep in episodes:
        q = np.asarray(ep["states"], dtype=np.float32)
        a = np.asarray(ep["actions"], dtype=np.float32)
        if q.ndim != 2 or a.shape != q.shape or q.shape[0] == 0 or not np.isfinite(q).all() or not np.isfinite(a).all():
            raise ValueError("Unaligned or non-finite episode states/actions")
        if joints is None:
            joints = q.shape[1]
        elif q.shape[1] != joints:
            raise ValueError("Inconsistent joint count across episodes")
        if visual:
            img = np.asarray(ep.get("images"), dtype=np.float32)
            if img.ndim != 2 or img.shape[0] != q.shape[0] or not np.isfinite(img).all():
                raise ValueError("Unaligned or non-finite episode images")
        horizon = q.shape[0]
        for i in range(horizon):
            window = np.empty((chunk_size, joints), dtype=np.float32)
            for k in range(chunk_size):
                target = a[min(i + k, horizon - 1)]
                window[k] = target - q[i]
            states_list.append(q[i])
            if visual:
                images_list.append(img[i])
            chunks_list.append(window.reshape(-1))

    result = {
        "states": np.stack(states_list, axis=0),
        "chunks": np.stack(chunks_list, axis=0),
    }
    if visual:
        result["images"] = np.stack(images_list, axis=0)
    return result


def save_safetensors_portable(
    path: Path,
    arrays: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a standard safetensors file using only NumPy (no MLX or Torch required)."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        if arr.dtype not in _DTYPE_TO_STR:
            raise ValueError(f"Unsupported safetensors dtype {arr.dtype} for {key}")
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in tensor {key}")
        raw = arr.tobytes()
        header[key] = {
            "dtype": _DTYPE_TO_STR[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)
    tmp.replace(path)
    return path


def load_safetensors_portable(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a safetensors file using only NumPy."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("Truncated safetensors file")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError("Invalid safetensors header length")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    # MLX writes null when saving a trace without metadata.
    metadata = header.pop("__metadata__", None)
    metadata = {} if metadata is None else dict(metadata)
    payload = raw[8 + header_len :]
    tensors: dict[str, np.ndarray] = {}
    for key, spec in header.items():
        dtype = _STR_TO_DTYPE.get(spec["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported dtype {spec['dtype']} in {key}")
        start, end = spec["data_offsets"]
        if start < 0 or end < start or end > len(payload):
            raise ValueError(f"Invalid tensor offsets for {key}")
        arr = np.frombuffer(payload[start:end], dtype=dtype).reshape(spec["shape"]).copy()
        tensors[key] = arr
    return tensors, metadata


def validate_act_checkpoint(
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    joints: int,
    identity: dict[str, str] | None = None,
) -> dict[str, object]:
    """Validate an ACT-v1 checkpoint contract identically to `ACT.swift`."""
    if identity:
        for key, expected in identity.items():
            if key in metadata and metadata[key] != expected:
                raise ValueError(f"Checkpoint mismatch: {key}")
    if metadata.get("architecture") != "ACT-v1":
        raise ValueError("Expected ACT-v1 architecture")
    chunk_size = int(metadata["chunk_size"])
    if not (1 <= chunk_size <= 64):
        raise ValueError("Invalid ACT chunk_size")
    decay = float(metadata.get("ensemble_decay", "0.01"))
    visual = "camera" in metadata
    feature_dim = int(metadata.get("visual_dim", "1728")) if visual else 0
    in_dim = feature_dim + joints
    hidden = int(tensors["enc.0.weight"].shape[0])
    out_dim = chunk_size * joints

    expected_shapes: dict[str, tuple[int, ...]] = {
        "q_center": (joints,),
        "q_scale": (joints,),
        "limits": (joints,),
        "low": (joints,),
        "high": (joints,),
        "enc.0.weight": (hidden, in_dim),
        "enc.0.bias": (hidden,),
        "enc.1.weight": (hidden, hidden),
        "enc.1.bias": (hidden,),
        "head.weight": (out_dim, hidden),
        "head.bias": (out_dim,),
    }
    if visual:
        expected_shapes["rgb_center"] = (feature_dim,)
        expected_shapes["rgb_scale"] = (feature_dim,)
    for key, shape in expected_shapes.items():
        if key not in tensors:
            raise ValueError(f"Missing ACT tensor: {key}")
        arr = tensors[key]
        if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid ACT tensor {key}: shape={arr.shape}, dtype={arr.dtype}")

    return {
        "chunk_size": chunk_size,
        "ensemble_decay": decay,
        "visual": visual,
        "camera": metadata.get("camera"),
        "feature_dim": feature_dim,
        "hidden": hidden,
    }


class PortableACTPolicy:
    """CPU/NumPy ACT-v1 inference runtime matching `ACT.swift` forward pass + temporal ensembling."""

    def __init__(
        self,
        path: Path,
        *,
        joints: int,
        identity: dict[str, str] | None = None,
    ):
        tensors, metadata = load_safetensors_portable(path)
        spec = validate_act_checkpoint(tensors, metadata, joints=joints, identity=identity)
        self.tensors = tensors
        self.metadata = metadata
        self.joints = joints
        self.chunk_size = int(spec["chunk_size"])
        self.visual = bool(spec["visual"])
        self.camera = spec["camera"]
        self.feature_dim = int(spec["feature_dim"])
        bounds = np.stack([tensors["low"], tensors["high"]], axis=1)
        self.buffer = ActionChunkBuffer(
            joints=joints,
            chunk_size=self.chunk_size,
            ensemble_decay=float(spec["ensemble_decay"]),
            bounds=bounds,
        )

    def reset(self) -> None:
        self.buffer.reset()

    def predict_chunk(self, q: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
        q_arr = np.asarray(q, dtype=np.float32).reshape(1, self.joints)
        if not np.isfinite(q_arr).all():
            raise ValueError("Non-finite joint observation")
        t = self.tensors
        q_norm = np.clip((q_arr - t["q_center"]) / t["q_scale"], -4.0, 4.0)
        if self.visual:
            if image is None:
                raise ValueError("Visual ACT policy requires image features")
            img = np.asarray(image, dtype=np.float32).reshape(1, self.feature_dim)
            if not np.isfinite(img).all():
                raise ValueError("Non-finite image features")
            v_norm = np.clip((img - t["rgb_center"]) / t["rgb_scale"], -4.0, 4.0)
            x = np.concatenate([v_norm, q_norm * 2.0], axis=1)
        else:
            x = q_norm
        h0 = np.tanh(x @ t["enc.0.weight"].T + t["enc.0.bias"])
        h1 = np.tanh(h0 @ t["enc.1.weight"].T + t["enc.1.bias"]) + h0 * 0.5
        pred = np.tanh(h1 @ t["head.weight"].T + t["head.bias"]).reshape(self.chunk_size, self.joints)
        deltas = pred * t["limits"].reshape(1, self.joints)
        return np.clip(q_arr + deltas, t["low"].reshape(1, self.joints), t["high"].reshape(1, self.joints))

    def __call__(self, q: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
        chunk = self.predict_chunk(q, image=image)
        return self.buffer.step(chunk)


def fit_act_mlx(
    episodes: list[dict],
    output: Path,
    *,
    camera: str | None = None,
    chunk_size: int = 8,
    ensemble_decay: float = 0.01,
    seed: int = 42,
    steps: int = 300,
    metadata: dict[str, str] | None = None,
) -> dict[str, float | int | str]:
    """Optional MLX-GPU trainer matching `Sources/CubixLearning/ACT.swift`."""
    from .workspace import mlx

    mx = mlx()
    visual = camera is not None
    dataset = build_chunk_windows(episodes, chunk_size, visual=visual)
    mx.random.seed(seed)

    q = mx.array(dataset["states"])
    q_center = mx.mean(q, axis=0)
    q_scale = mx.maximum(mx.std(q, axis=0), 0.05)
    weights: dict[str, object] = {"q_center": q_center, "q_scale": q_scale}

    if visual:
        frames = mx.array(dataset["images"])
        if mx.max(mx.max(frames, axis=0) - mx.min(frames, axis=0)).item() < 0.002:
            raise ValueError("Static camera input")
        rgb_center = mx.mean(frames, axis=0)
        rgb_scale = mx.maximum(mx.std(frames, axis=0), 0.02)
        weights["rgb_center"] = rgb_center
        weights["rgb_scale"] = rgb_scale
        q_norm = mx.clip((q - q_center) / q_scale, -4, 4)
        v_norm = mx.clip((frames - rgb_center) / rgb_scale, -4, 4)
        x = mx.concatenate([v_norm, q_norm * 2], axis=1)
    else:
        x = mx.clip((q - q_center) / q_scale, -4, 4)

    width = q.shape[1]
    raw_chunks = mx.array(dataset["chunks"]).reshape(-1, chunk_size, width)
    limits = mx.maximum(mx.max(mx.max(mx.abs(raw_chunks), axis=0), axis=0), 1e-4)
    y = (raw_chunks / limits.reshape(1, 1, width)).reshape(-1, chunk_size * width)
    all_actions = mx.array(np.concatenate([np.asarray(e["actions"], dtype=np.float32) for e in episodes], axis=0))
    weights["limits"] = limits
    weights["low"] = mx.min(all_actions, axis=0)
    weights["high"] = mx.max(all_actions, axis=0)

    hidden = 128
    in_dim = x.shape[1]
    out_dim = chunk_size * width

    def rand(shape, fan_in):
        b = 1.0 / math.sqrt(max(1, fan_in))
        return mx.random.uniform(-b, b, shape)

    params = [
        rand((hidden, in_dim), in_dim),
        mx.zeros((hidden,)),
        rand((hidden, hidden), hidden),
        mx.zeros((hidden,)),
        rand((out_dim, hidden), hidden),
        mx.zeros((out_dim,)),
    ]

    def forward(p, inp):
        h0 = mx.tanh(inp @ p[0].T + p[1])
        h1 = mx.tanh(h0 @ p[2].T + p[3]) + h0 * 0.5
        return mx.tanh(h1 @ p[4].T + p[5])

    def loss_fn(p0, p1, p2, p3, p4, p5, bx, by):
        pred = forward([p0, p1, p2, p3, p4, p5], bx)
        diff = pred - by
        total = 0.5 * mx.mean(mx.square(diff)) + 0.5 * mx.mean(mx.abs(diff))
        if chunk_size > 1:
            seq = pred.reshape(-1, chunk_size, width)
            total = total + 0.05 * mx.mean(mx.square(seq[:, 1:, :] - seq[:, :-1, :]))
        return total

    grad_fn = mx.value_and_grad(loss_fn, argnums=list(range(6)))
    m = [mx.zeros_like(p) for p in params]
    v = [mx.zeros_like(p) for p in params]

    def mse():
        pred = forward(params, x).reshape(-1, chunk_size, width)
        scaled = (pred - y.reshape(-1, chunk_size, width)) * limits.reshape(1, 1, width)
        return float(mx.mean(mx.square(scaled)).item())

    initial = mse()
    batch = min(128, x.shape[0])
    for _ in range(steps):
        ids = mx.random.randint(0, x.shape[0], (batch,))
        _, grads = grad_fn(*params, x[ids], y[ids])
        for i in range(6):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.999 * v[i] + 0.001 * mx.square(grads[i])
            params[i] = params[i] - 0.001 * m[i] / (mx.sqrt(v[i]) + 1e-8)
        mx.eval(*params, *m, *v)

    final = mse()
    if not math.isfinite(final) or final >= initial:
        raise ValueError("ACT training failed to reduce error")
    for k, p in zip(ACT_WEIGHT_KEYS, params):
        weights[k] = p
    meta = dict(metadata or {})
    meta.update(
        {
            "architecture": "ACT-v1",
            "chunk_size": str(chunk_size),
            "ensemble_decay": str(ensemble_decay),
            "visual": "true" if visual else "false",
            "seed": str(seed),
            "initial_mse": str(initial),
            "mse": str(final),
        }
    )
    if camera is not None:
        meta["camera"] = camera
    mx.save_safetensors(str(output), weights, metadata=meta)
    return {"initial_mse": initial, "mse": final, "chunk_size": chunk_size, "samples": int(x.shape[0])}
