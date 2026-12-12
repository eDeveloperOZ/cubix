"""Goal-conditioned joint reaching. Absolute position actions in radians."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import json
import numpy as np


class Environment(Protocol):
    def reset(self) -> np.ndarray: ...
    def step(self, targets: np.ndarray) -> np.ndarray: ...


class Policy(Protocol):
    def __call__(self, positions: np.ndarray, goals: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Reach:
    joints: tuple[str, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    horizon: int
    tolerance_rad: float
    hold_frames: int
    max_delta_rad: float

    @classmethod
    def load(cls, path: Path):
        spec = json.loads(path.read_text())
        if spec.pop("version") != 1 or spec.pop("task") != "joint_reach":
            raise ValueError("Expected a v1 joint_reach task")
        for key in ("joints", "low", "high"):
            spec[key] = tuple(spec[key])
        return cls(**spec)

    def __post_init__(self):
        n = len(self.joints)
        if (
            not n
            or len(set(self.joints)) != n
            or not all(isinstance(j, str) and j for j in self.joints)
        ):
            raise ValueError("Expected distinct joint names")
        if not len(self.low) == n == len(self.high) or not np.all(
            np.less(self.low, self.high)
        ):
            raise ValueError("Expected ordered bounds per joint")
        if not np.isfinite(
            [*self.low, *self.high, self.tolerance_rad, self.max_delta_rad]
        ).all():
            raise ValueError("Non-finite task parameters")
        if (
            type(self.horizon) is not int
            or type(self.hold_frames) is not int
            or not (
                1 <= self.hold_frames <= self.horizon
                and self.tolerance_rad > 0
                and self.max_delta_rad > 0
            )
        ):
            raise ValueError("Invalid horizon, hold time, tolerance or step size")

    def goals(self, worlds: int, seed: int):
        return (
            np.random.default_rng(seed)
            .uniform(self.low, self.high, (worlds, len(self.joints)))
            .astype("f")
        )

    def expert(self, q, goal):
        return q + np.clip((goal - q) * 0.25, -self.max_delta_rad, self.max_delta_rad)


def rollout(env: Environment, task: Reach, policy: Policy, goals: np.ndarray):
    """Keep the complete fixed horizon to measure sustained final accuracy."""
    q = env.reset()
    if q.shape != goals.shape or not np.isfinite(goals).all():
        raise ValueError("Goals must match the batch and joint order")
    states = [q.copy()]
    actions = []
    for _ in range(task.horizon):
        action = np.asarray(policy(q, goals), dtype=np.float32)
        if action.shape != q.shape or not np.isfinite(action).all():
            raise ValueError("Policy returned invalid targets")
        actions.append(action.copy())
        q = env.step(action)
        if not np.isfinite(q).all():
            raise ValueError("Non-finite joint state")
        states.append(q.copy())
    return score(task, np.stack(states), np.stack(actions), goals)


def score(task, states, actions, goals):
    """Supports both NumPy and MLX batches. Time is the leading axis."""
    errors = abs(states[1:] - goals)
    return dict(
        q=states,
        action=actions,
        goal=goals,
        reward=-errors.mean(axis=-1),
        success=(errors[-task.hold_frames :] <= task.tolerance_rad).all(axis=(0, 2)),
    )
