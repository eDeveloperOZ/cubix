"""Second non-SO-101 robot & manipulation fixture (2-DOF planar arm + puck + camera).

Pure NumPy — zero GPU, Steel, or MLX dependency. Used to verify that Cubix tasks,
policies, action chunking, sensors, evaluation harnesses, and conformance suites
have no hidden SO-101 assumptions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .env import WorldLifecycle
from .sensors import DepthGridSensor, RGBGridSensor
from .task import Reach


class Planar2DOFEnv:
    """Vectorized 2-DOF planar arm with a movable puck, goal pad, and top-down RGB/depth sensors."""

    link1 = 0.25
    link2 = 0.20

    def __init__(
        self,
        num_envs: int = 1,
        seed: int = 42,
        task_path: Path | None = None,
        *,
        auto_reset: bool = False,
    ):
        if type(num_envs) is not int or not 1 <= num_envs <= 64:
            raise ValueError("Expected 1 to 64 worlds")
        root = Path(__file__).resolve().parents[1]
        self.task = Reach.load(Path(task_path) if task_path else root / "examples/planar2dof/task.json")
        self.num_envs = num_envs
        self.seed = int(seed)
        self.auto_reset = bool(auto_reset)
        self.low = np.asarray(self.task.low, dtype=np.float32)
        self.high = np.asarray(self.task.high, dtype=np.float32)
        self.lifecycle = WorldLifecycle(num_envs, self.task.horizon)
        self.rgb_sensor = RGBGridSensor()
        self.depth_sensor = DepthGridSensor(min_meters=0.2, max_meters=1.2)
        self.q = np.zeros((num_envs, 2), dtype=np.float32)
        self.goals = self.task.goals(num_envs, self.seed)
        self.puck_xy = np.zeros((num_envs, 2), dtype=np.float32)
        self.pad_xy = np.zeros((num_envs, 2), dtype=np.float32)
        self.streak = np.zeros(num_envs, dtype=np.int64)
        self._closed = False

    def forward_kinematics(self, q: np.ndarray | None = None) -> np.ndarray:
        angles = self.q if q is None else np.asarray(q, dtype=np.float32)
        t1 = angles[..., 0]
        t12 = t1 + angles[..., 1]
        x = self.link1 * np.cos(t1) + self.link2 * np.cos(t12)
        y = self.link1 * np.sin(t1) + self.link2 * np.sin(t12)
        return np.stack([x, y], axis=-1).astype(np.float32)

    def _reset_worlds(self, mask: np.ndarray, rng: np.random.Generator) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        self.q[idx] = 0.0
        self.streak[idx] = 0
        self.puck_xy[idx] = rng.uniform([0.12, -0.10], [0.24, 0.10], size=(idx.size, 2)).astype(np.float32)
        self.pad_xy[idx] = rng.uniform([0.16, 0.12], [0.28, 0.22], size=(idx.size, 2)).astype(np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Closed environment")
        active_seed = self.seed if seed is None else int(seed)
        self._rng = np.random.default_rng(active_seed)
        self.goals = self.task.goals(self.num_envs, active_seed)
        self.lifecycle.reset_all()
        self._reset_worlds(np.ones(self.num_envs, dtype=bool), self._rng)
        return self.q.copy()

    def step(self, actions: np.ndarray):
        if self._closed:
            raise RuntimeError("Closed environment")
        a = np.asarray(actions, dtype=np.float32)
        if a.shape != (self.num_envs, 2) or not np.isfinite(a).all():
            raise ValueError("Invalid actions")
        a = np.clip(a, self.low, self.high)
        # First-order damped servo dynamics with bounded velocity.
        delta = np.clip(a - self.q, -self.task.max_delta_rad, self.task.max_delta_rad)
        self.q = np.clip(self.q + 0.85 * delta, self.low, self.high)

        # Simple planar puck push contact when end-effector enters puck radius (0.04 m).
        ee = self.forward_kinematics()
        diff = self.puck_xy - ee
        dist = np.linalg.norm(diff, axis=1)
        touching = dist < 0.04
        for w in np.flatnonzero(touching):
            direction = diff[w] / max(float(dist[w]), 1e-4)
            self.puck_xy[w] = ee[w] + direction * 0.04

        error = np.abs(self.q - self.goals)
        in_tol = (error <= self.task.tolerance_rad).all(axis=1)
        self.streak = np.where(in_tol, self.streak + 1, 0)
        rewards = (-error.mean(axis=1)).astype(np.float32)
        terminated = self.streak >= self.task.hold_frames
        outcome = self.lifecycle.record(rewards, terminated, terminated)
        if self.auto_reset and outcome.reset_mask.any():
            self.lifecycle.apply_reset(outcome.reset_mask)
            self._reset_worlds(outcome.reset_mask, self._rng)

        info = {
            "success": outcome.terminated.copy(),
            "ee_xy": ee.copy(),
            "puck_xy": self.puck_xy.copy(),
            "pad_xy": self.pad_xy.copy(),
            "contact": touching.copy(),
            "reset_mask": outcome.reset_mask.copy(),
        }
        return self.q.copy(), rewards, outcome.terminated, outcome.truncated, info

    def render_bgra(self, world: int = 0) -> np.ndarray:
        """Render a deterministic synthetic 360x640x4 top-down BGRA8 image for world `world`."""
        img = np.full((360, 640, 4), (36, 32, 30, 255), dtype=np.uint8)
        ee = self.forward_kinematics(self.q[world : world + 1])[0]
        puck = self.puck_xy[world]
        pad = self.pad_xy[world]

        def draw_box(xy: np.ndarray, bgr: tuple[int, int, int], half: int = 18) -> None:
            cx = int(np.clip((float(xy[0]) + 0.5) / 1.0 * 639, half, 639 - half))
            cy = int(np.clip((0.5 - float(xy[1])) / 1.0 * 359, half, 359 - half))
            img[cy - half : cy + half, cx - half : cx + half, 0] = bgr[0]
            img[cy - half : cy + half, cx - half : cx + half, 1] = bgr[1]
            img[cy - half : cy + half, cx - half : cx + half, 2] = bgr[2]

        draw_box(pad, (180, 160, 40), half=24)  # cyan-green goal pad
        draw_box(puck, (30, 40, 230), half=16)  # red puck
        draw_box(ee, (220, 220, 220), half=12)  # bright end effector
        return img

    def render_rgb_grid(self, world: int = 0) -> np.ndarray:
        return self.rgb_sensor.observe(self.render_bgra(world))

    def render_depth_grid(self, world: int = 0) -> np.ndarray:
        depth = np.full((360, 640), 0.9, dtype=np.float32)
        puck = self.puck_xy[world]
        cx = int(np.clip((float(puck[0]) + 0.5) * 639, 16, 623))
        cy = int(np.clip((0.5 - float(puck[1])) * 359, 16, 343))
        depth[cy - 16 : cy + 16, cx - 16 : cx + 16] = 0.55
        return self.depth_sensor.observe(depth)

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()
