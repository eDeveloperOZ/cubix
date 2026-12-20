"""Vectorized episode lifecycle tracker and extensible task registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class VectorEnv(Protocol):
    """Minimal multi-world environment protocol for custom tasks and simulators."""

    def reset(self, seed: int | None = None) -> np.ndarray: ...
    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class WorldStepOutcome:
    terminated: np.ndarray
    truncated: np.ndarray
    reset_mask: np.ndarray
    completed_returns: list[float]
    completed_lengths: list[int]
    completed_successes: list[bool]


class WorldLifecycle:
    """Independent per-world termination, truncation, and reset-mask tracker.

    Matches `CubixRuntime.WorldLifecycle` identically for cross-language parity.
    """

    def __init__(self, worlds: int, max_steps: int):
        if worlds <= 0 or max_steps <= 0:
            raise ValueError("Expected positive worlds and max_steps")
        self.worlds = int(worlds)
        self.max_steps = int(max_steps)
        self.steps = np.zeros(self.worlds, dtype=np.int64)
        self.returns = np.zeros(self.worlds, dtype=np.float32)
        self.total_completed = 0
        self.total_successes = 0

    def reset_all(self, *, clear_stats: bool = False) -> None:
        self.steps.fill(0)
        self.returns.fill(0.0)
        if clear_stats:
            self.total_completed = 0
            self.total_successes = 0

    def apply_reset(self, mask: np.ndarray | list[bool]) -> None:
        arr = np.asarray(mask, dtype=bool)
        if arr.shape != (self.worlds,):
            raise ValueError("Invalid reset mask shape")
        self.steps[arr] = 0
        self.returns[arr] = 0.0

    def record(
        self,
        rewards: np.ndarray | list[float],
        terminated: np.ndarray | list[bool],
        successes: np.ndarray | list[bool],
    ) -> WorldStepOutcome:
        rew = np.asarray(rewards, dtype=np.float32)
        term = np.asarray(terminated, dtype=bool)
        succ = np.asarray(successes, dtype=bool)
        if (
            rew.shape != (self.worlds,)
            or term.shape != (self.worlds,)
            or succ.shape != (self.worlds,)
            or not np.isfinite(rew).all()
        ):
            raise ValueError("Invalid world step record")

        trunc = np.zeros(self.worlds, dtype=bool)
        mask = np.zeros(self.worlds, dtype=bool)
        done_returns: list[float] = []
        done_lengths: list[int] = []
        done_successes: list[bool] = []

        for w in range(self.worlds):
            self.steps[w] += 1
            self.returns[w] += rew[w]
            is_term = bool(term[w])
            is_trunc = (not is_term) and int(self.steps[w]) >= self.max_steps
            trunc[w] = is_trunc
            if is_term or is_trunc:
                mask[w] = True
                done_returns.append(float(self.returns[w]))
                done_lengths.append(int(self.steps[w]))
                done_successes.append(bool(succ[w]))
                self.total_completed += 1
                if bool(succ[w]):
                    self.total_successes += 1

        return WorldStepOutcome(
            terminated=term.copy(),
            truncated=trunc,
            reset_mask=mask,
            completed_returns=done_returns,
            completed_lengths=done_lengths,
            completed_successes=done_successes,
        )


_TASK_REGISTRY: dict[str, Callable[..., VectorEnv]] = {}


def register_task(name: str, factory: Callable[..., VectorEnv], *, overwrite: bool = False) -> None:
    """Register a custom task factory discoverable through `cubix.make(name, ...)`."""
    if not name or not isinstance(name, str):
        raise ValueError("Task name must be a non-empty string")
    if name in _TASK_REGISTRY and not overwrite:
        raise ValueError(f"Task already registered: {name}")
    _TASK_REGISTRY[name] = factory


def get_task_factory(name: str) -> Callable[..., VectorEnv] | None:
    return _TASK_REGISTRY.get(name)


def list_tasks() -> list[str]:
    return sorted({"JointReach", "Planar2DOF", *_TASK_REGISTRY.keys()})
