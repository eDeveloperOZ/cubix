"""Explicit embodiment, unit, rate and action-semantics alignment for external datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_UNIT_SCALE = {
    ("rad", "rad"): 1.0,
    ("deg", "rad"): math.pi / 180.0,
    ("rad", "deg"): 180.0 / math.pi,
    ("deg", "deg"): 1.0,
    ("m", "m"): 1.0,
    ("mm", "m"): 0.001,
    ("m", "mm"): 1000.0,
    ("mm", "mm"): 1.0,
}


@dataclass(frozen=True)
class EmbodimentContract:
    """Explicit contract required before training on any external episode.

    Verifies source/target joint mapping, unit conversion, frame rate tolerance,
    action semantics (`absolute` vs `delta`), and strictly increasing timestamps.
    """

    target_joints: tuple[str, ...]
    joint_map: dict[str, str]
    source_unit: str = "rad"
    target_unit: str = "rad"
    expected_fps: float = 30.0
    fps_tolerance: float = 0.5
    source_action_mode: str = "absolute"
    target_action_mode: str = "absolute"
    target_low: tuple[float, ...] | None = None
    target_high: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.target_joints or len(set(self.target_joints)) != len(self.target_joints):
            raise ValueError("Expected distinct target joints")
        if (self.source_unit, self.target_unit) not in _UNIT_SCALE:
            raise ValueError(f"Incompatible units: {self.source_unit} -> {self.target_unit}")
        if self.source_action_mode not in ("absolute", "delta") or self.target_action_mode not in (
            "absolute",
            "delta",
        ):
            raise ValueError("Action mode must be 'absolute' or 'delta'")
        if not math.isfinite(self.expected_fps) or self.expected_fps <= 0 or self.fps_tolerance < 0:
            raise ValueError("Invalid expected_fps or tolerance")
        if set(self.joint_map.keys()) != set(self.target_joints):
            raise ValueError("joint_map must cover every target joint explicitly")
        if (self.target_low is None) != (self.target_high is None):
            raise ValueError("Provide both target_low and target_high or neither")
        if self.target_low is not None and self.target_high is not None:
            if len(self.target_low) != len(self.target_joints) or len(self.target_high) != len(self.target_joints):
                raise ValueError("Bounds length must match target_joints")
            if np.any(np.asarray(self.target_low) >= np.asarray(self.target_high)):
                raise ValueError("Expected target_low < target_high per joint")

    def align_episode(self, episode: dict) -> dict:
        """Validate and transform one episode dict into the target embodiment."""
        fps = float(episode["fps"])
        if not math.isfinite(fps) or abs(fps - self.expected_fps) > self.fps_tolerance:
            raise ValueError(f"Frame rate mismatch: got {fps} Hz, expected {self.expected_fps} ± {self.fps_tolerance} Hz")

        stamps = np.asarray(episode["timestamp"], dtype=np.float64)
        if stamps.ndim != 1 or len(stamps) == 0 or not np.isfinite(stamps).all():
            raise ValueError("Invalid timestamps")
        if len(stamps) > 1 and np.any(np.diff(stamps) <= 0):
            raise ValueError("Timestamps must be strictly increasing")

        state_names = [str(n) for n in episode.get("state_names", [])]
        action_names = [str(n) for n in episode.get("action_names", [])]
        if not state_names or not action_names:
            raise ValueError("External episode must declare explicit state_names and action_names")

        state_src = np.asarray(episode["state"], dtype=np.float32)
        action_src = np.asarray(episode["action"], dtype=np.float32)
        if (
            state_src.ndim != 2
            or action_src.ndim != 2
            or len(state_src) != len(stamps)
            or len(action_src) != len(stamps)
            or not np.isfinite(state_src).all()
            or not np.isfinite(action_src).all()
        ):
            raise ValueError("Unaligned or non-finite state/action arrays")

        state_index = {name: i for i, name in enumerate(state_names)}
        action_index = {name: i for i, name in enumerate(action_names)}
        s_cols = []
        a_cols = []
        for target_name in self.target_joints:
            src_name = self.joint_map[target_name]
            if src_name not in state_index or src_name not in action_index:
                raise ValueError(f"Missing mapped joint '{src_name}' for target '{target_name}'")
            s_cols.append(state_index[src_name])
            a_cols.append(action_index[src_name])

        scale = np.float32(_UNIT_SCALE[(self.source_unit, self.target_unit)])
        states = state_src[:, s_cols] * scale
        actions = action_src[:, a_cols] * scale

        if self.source_action_mode == "delta" and self.target_action_mode == "absolute":
            actions = states + actions
        elif self.source_action_mode == "absolute" and self.target_action_mode == "delta":
            actions = actions - states

        if self.target_low is not None and self.target_high is not None:
            low = np.asarray(self.target_low, dtype=np.float32)
            high = np.asarray(self.target_high, dtype=np.float32)
            if np.any(states < low - 1e-4) or np.any(states > high + 1e-4):
                raise ValueError("Aligned states exceed target joint bounds")
            if np.any(actions < low - 1e-4) or np.any(actions > high + 1e-4):
                raise ValueError("Aligned actions exceed target joint bounds")

        return {
            "state": states.astype(np.float32),
            "action": actions.astype(np.float32),
            "state_names": np.asarray(self.target_joints, dtype=str),
            "action_names": np.asarray(self.target_joints, dtype=str),
            "timestamp": stamps,
            "frame_index": np.arange(len(stamps), dtype=np.int64),
            "fps": fps,
            "episode_index": int(episode.get("episode_index", 0)),
            "unit": self.target_unit,
            "action_mode": self.target_action_mode,
        }
