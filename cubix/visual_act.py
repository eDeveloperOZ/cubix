"""Pure-NumPy Spatial Softmax CNN multi-camera ACT-v2 reference runtime and checkpoint validator.

Matches `Sources/CubixLearning/VisualACT.swift` bit-for-bit in architecture, normalization,
spatial softmax keypoint extraction, proprioception velocity tracking, and temporal chunk ensembling.
Depends only on NumPy + Python stdlib (no MLX, Torch, or Swift required).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .act import ActionChunkBuffer, load_safetensors_portable

FRAME_HEIGHT = 45
FRAME_WIDTH = 80
SPATIAL_H = 12
SPATIAL_W = 20
SPATIAL_CELLS = SPATIAL_H * SPATIAL_W
SPATIAL_CHANNELS = 32
VISUAL_DIM_PER_CAMERA = SPATIAL_CHANNELS * 2
HIDDEN_DIM = 192

DECODER_KEYS = (
    "dec.0.weight",
    "dec.0.bias",
    "dec.1.weight",
    "dec.1.bias",
    "head.weight",
    "head.bias",
)


def camera_weight_keys(camera: str) -> tuple[str, ...]:
    return (
        f"cam.{camera}.conv0.weight",
        f"cam.{camera}.conv0.bias",
        f"cam.{camera}.conv1.weight",
        f"cam.{camera}.conv1.bias",
        f"cam.{camera}.conv2.weight",
        f"cam.{camera}.conv2.bias",
    )


def coordinate_grids() -> tuple[np.ndarray, np.ndarray]:
    """Fixed normalized [-1, 1] coordinate grids `(pos_x, pos_y)` of shape `(1, 240, 1)`."""
    xs = np.linspace(-1.0, 1.0, SPATIAL_W, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, SPATIAL_H, dtype=np.float32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    return grid_x.reshape(1, SPATIAL_CELLS, 1), grid_y.reshape(1, SPATIAL_CELLS, 1)


def conv2d_nhwc(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    stride: int,
    padding: int,
) -> np.ndarray:
    """NHWC 2D convolution matching `MLX.conv2d` (`weight` layout: `[C_out, kH, kW, C_in]`)."""
    x_arr = np.asarray(x, dtype=np.float32)
    w_arr = np.asarray(weight, dtype=np.float32)
    b_arr = np.asarray(bias, dtype=np.float32)
    if padding > 0:
        padded = np.pad(
            x_arr,
            ((0, 0), (padding, padding), (padding, padding), (0, 0)),
            mode="constant",
        )
    else:
        padded = x_arr
    kh, kw = w_arr.shape[1], w_arr.shape[2]
    # sliding_window_view on axes (1, 2) produces shape (N, H_p-kH+1, W_p-kW+1, C_in, kH, kW)
    windows = sliding_window_view(padded, (kh, kw), axis=(1, 2))[:, ::stride, ::stride, :, :, :]
    out = np.tensordot(windows, w_arr, axes=([4, 5, 3], [1, 2, 3]))
    return (out + b_arr.reshape(1, 1, 1, -1)).astype(np.float32, copy=False)


def spatial_softmax(logits: np.ndarray, pos_x: np.ndarray, pos_y: np.ndarray) -> np.ndarray:
    """Compute Spatial Softmax expected `(x, y)` coordinates from `[B, 12, 20, 32]` logits."""
    batch = logits.shape[0]
    flat = logits.reshape(batch, SPATIAL_CELLS, SPATIAL_CHANNELS).astype(np.float32, copy=False)
    shifted = flat - np.max(flat, axis=1, keepdims=True)
    ex = np.exp(shifted)
    attn = ex / np.sum(ex, axis=1, keepdims=True)
    exp_x = np.sum(attn * pos_x, axis=1)
    exp_y = np.sum(attn * pos_y, axis=1)
    return np.concatenate([exp_x, exp_y], axis=1).astype(np.float32, copy=False)


class ShuffledMultiFrameControl:
    """Deterministic shuffled-frame negative control matching `VisualACT.swift`."""

    def __init__(self, banks: dict[str, np.ndarray], cameras: list[str], seed: int = 42):
        if not cameras or len(set(cameras)) != len(cameras):
            raise ValueError("ShuffledMultiFrameControl requires non-empty unique cameras")
        total: int | None = None
        validated: dict[str, np.ndarray] = {}
        for cam in cameras:
            if cam not in banks:
                raise ValueError(f"Missing frame bank for camera {cam}")
            arr = np.asarray(banks[cam], dtype=np.uint8)
            if arr.ndim != 4 or arr.shape[1:] != (FRAME_HEIGHT, FRAME_WIDTH, 3) or arr.shape[0] < 2:
                raise ValueError(f"Invalid frame bank shape for camera {cam}: {arr.shape}")
            if total is None:
                total = int(arr.shape[0])
            elif int(arr.shape[0]) != total:
                raise ValueError("Unaligned camera frame bank lengths")
            validated[cam] = arr.copy()
        assert total is not None
        order = list(range(total))
        rng = np.random.default_rng([int(seed), 0])
        for i in range(total - 1, 0, -1):
            j = min(i, int(rng.uniform() * float(i + 1)))
            order[i], order[j] = order[j], order[i]
        if order == list(range(total)):
            order.append(order.pop(0))
        self.seed = int(seed)
        self.cameras = tuple(cameras)
        self._order = order
        self._banks = validated

    def frames(self, step: int) -> dict[str, np.ndarray]:
        idx = self._order[abs(int(step)) % len(self._order)]
        return {cam: self._banks[cam][idx] for cam in self.cameras}


def validate_visual_act_checkpoint(
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str],
    *,
    joints: int,
    identity: dict[str, str] | None = None,
) -> dict[str, object]:
    """Validate an ACT-v2 checkpoint contract identically to `VisualACTRuntime`."""
    if identity:
        for key, expected in identity.items():
            if key in metadata and metadata[key] != expected:
                raise ValueError(f"Checkpoint mismatch: {key}")
    if metadata.get("architecture") != "ACT-v2":
        raise ValueError(f"Expected ACT-v2 architecture, got {metadata.get('architecture')!r}")
    chunk_size = int(metadata["chunk_size"])
    if not (1 <= chunk_size <= 64):
        raise ValueError("Invalid ACT-v2 chunk_size")
    decay = float(metadata.get("ensemble_decay", "0.05"))
    raw_cams = metadata.get("cameras", "").strip()
    cameras = [c.strip() for c in raw_cams.split(",") if c.strip()] if raw_cams else []
    if len(set(cameras)) != len(cameras):
        raise ValueError("Duplicate cameras in ACT-v2 metadata")

    in_dim = len(cameras) * VISUAL_DIM_PER_CAMERA + joints * 2
    out_dim = chunk_size * joints
    expected_shapes: dict[str, tuple[int, ...]] = {
        "q_center": (joints,),
        "q_scale": (joints,),
        "v_center": (joints,),
        "v_scale": (joints,),
        "limits": (joints,),
        "low": (joints,),
        "high": (joints,),
        "dec.0.weight": (HIDDEN_DIM, in_dim),
        "dec.0.bias": (HIDDEN_DIM,),
        "dec.1.weight": (HIDDEN_DIM, HIDDEN_DIM),
        "dec.1.bias": (HIDDEN_DIM,),
        "head.weight": (out_dim, HIDDEN_DIM),
        "head.bias": (out_dim,),
    }
    for cam in cameras:
        ck = camera_weight_keys(cam)
        expected_shapes[ck[0]] = (16, 5, 5, 3)
        expected_shapes[ck[1]] = (16,)
        expected_shapes[ck[2]] = (24, 3, 3, 16)
        expected_shapes[ck[3]] = (24,)
        expected_shapes[ck[4]] = (32, 3, 3, 24)
        expected_shapes[ck[5]] = (32,)

    for key, shape in expected_shapes.items():
        if key not in tensors:
            raise ValueError(f"Missing ACT-v2 tensor: {key}")
        arr = tensors[key]
        if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid ACT-v2 tensor {key}: shape={arr.shape}, dtype={arr.dtype}")

    return {
        "chunk_size": chunk_size,
        "ensemble_decay": decay,
        "cameras": tuple(cameras),
        "hidden": HIDDEN_DIM,
    }


class PortableVisualACTPolicy:
    """CPU/NumPy ACT-v2 inference runtime matching `Sources/CubixLearning/VisualACT.swift`."""

    def __init__(
        self,
        path: Path,
        *,
        joints: int,
        identity: dict[str, str] | None = None,
    ):
        tensors, metadata = load_safetensors_portable(path)
        spec = validate_visual_act_checkpoint(tensors, metadata, joints=joints, identity=identity)
        self.tensors = tensors
        self.metadata = metadata
        self.joints = int(joints)
        self.chunk_size = int(spec["chunk_size"])
        self.cameras: tuple[str, ...] = tuple(spec["cameras"])
        self._pos_x, self._pos_y = coordinate_grids()
        bounds = np.stack([tensors["low"], tensors["high"]], axis=1)
        self.buffer = ActionChunkBuffer(
            joints=self.joints,
            chunk_size=self.chunk_size,
            ensemble_decay=float(spec["ensemble_decay"]),
            bounds=bounds,
        )
        self._previous_q: np.ndarray | None = None

    def reset(self) -> None:
        self.buffer.reset()
        self._previous_q = None

    def encode_camera(self, camera: str, frame: np.ndarray) -> np.ndarray:
        """Encode one UInt8 `(45, 80, 3)` or `(B, 45, 80, 3)` frame into `(B, 64)` Spatial Softmax coords."""
        arr = np.asarray(frame)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        if arr.shape[1:] != (FRAME_HEIGHT, FRAME_WIDTH, 3):
            raise ValueError(f"Expected (..., 45, 80, 3) frame for {camera}, got {arr.shape}")
        x = arr.astype(np.float32) * np.float32(2.0 / 255.0) - np.float32(1.0)
        t = self.tensors
        ck = camera_weight_keys(camera)
        h0 = np.maximum(conv2d_nhwc(x, t[ck[0]], t[ck[1]], stride=2, padding=2), np.float32(0.0))
        h1 = np.maximum(conv2d_nhwc(h0, t[ck[2]], t[ck[3]], stride=2, padding=1), np.float32(0.0))
        logits = conv2d_nhwc(h1, t[ck[4]], t[ck[5]], stride=1, padding=1)
        return spatial_softmax(logits, self._pos_x, self._pos_y)

    def predict_chunk(
        self,
        q: np.ndarray,
        frames: dict[str, np.ndarray] | None = None,
        *,
        q_vel: np.ndarray | None = None,
    ) -> np.ndarray:
        q_vec = np.asarray(q, dtype=np.float32).reshape(self.joints)
        if not np.isfinite(q_vec).all():
            raise ValueError("Non-finite joint observation")
        if q_vel is None:
            if self._previous_q is None:
                vel_vec = np.zeros(self.joints, dtype=np.float32)
            else:
                vel_vec = q_vec - self._previous_q
            self._previous_q = q_vec.copy()
        else:
            vel_vec = np.asarray(q_vel, dtype=np.float32).reshape(self.joints)
            if not np.isfinite(vel_vec).all():
                raise ValueError("Non-finite joint velocity")

        t = self.tensors
        feats: list[np.ndarray] = []
        frame_map = frames or {}
        for cam in self.cameras:
            if cam not in frame_map:
                raise ValueError(f"Missing frame for camera {cam}")
            feats.append(self.encode_camera(cam, frame_map[cam]))

        q_arr = q_vec.reshape(1, self.joints)
        v_arr = vel_vec.reshape(1, self.joints)
        q_norm = np.clip((q_arr - t["q_center"]) / t["q_scale"], np.float32(-4.0), np.float32(4.0))
        v_norm = np.clip((v_arr - t["v_center"]) / t["v_scale"], np.float32(-4.0), np.float32(4.0))
        feats.extend([q_norm, v_norm])
        z = np.concatenate(feats, axis=1)

        h0 = np.tanh(z @ t["dec.0.weight"].T + t["dec.0.bias"])
        h1 = np.tanh(h0 @ t["dec.1.weight"].T + t["dec.1.bias"]) + h0 * np.float32(0.5)
        pred = np.tanh(h1 @ t["head.weight"].T + t["head.bias"]).reshape(self.chunk_size, self.joints)
        deltas = pred * t["limits"].reshape(1, self.joints)
        return np.clip(
            q_arr + deltas,
            t["low"].reshape(1, self.joints),
            t["high"].reshape(1, self.joints),
        ).astype(np.float32, copy=False)

    def __call__(self, q: np.ndarray, frames: dict[str, np.ndarray] | None = None) -> np.ndarray:
        chunk = self.predict_chunk(q, frames=frames)
        return self.buffer.step(chunk)
