"""Frozen split manifests, negative controls, and multi-condition evaluation reporting."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SplitManifest:
    """Frozen, disjoint train / validation / held-out index partition.

    Uses `numpy.random.default_rng([seed, 0])` Fisher-Yates shuffle to match
    `CubixRuntime.SplitManifest` bit for bit across Python and Swift.
    """

    version: int
    seed: int
    total: int
    train: tuple[int, ...]
    validation: tuple[int, ...]
    held_out: tuple[int, ...]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.version != 1 or self.total < 2 or not self.train or not self.held_out:
            raise ValueError("Invalid split manifest")
        combined = [*self.train, *self.validation, *self.held_out]
        unique = set(combined)
        if len(combined) != self.total or len(unique) != self.total:
            raise ValueError("Overlapping or incomplete split manifest")
        if any(i < 0 or i >= self.total for i in unique):
            raise ValueError("Split index out of bounds")

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def create(
        cls,
        total: int,
        seed: int = 42,
        *,
        validation_ratio: float = 0.2,
        held_out_ratio: float = 0.2,
    ) -> SplitManifest:
        if (
            total < 3
            or not math.isfinite(validation_ratio)
            or not math.isfinite(held_out_ratio)
            or validation_ratio < 0
            or held_out_ratio <= 0
            or validation_ratio + held_out_ratio >= 1
        ):
            raise ValueError("Invalid split parameters")
        indices = list(range(total))
        rng = np.random.default_rng([int(seed), 0])
        for i in range(total - 1, 0, -1):
            j = min(i, int(rng.random() * float(i + 1)))
            indices[i], indices[j] = indices[j], indices[i]

        held_count = max(1, math.floor(total * held_out_ratio))
        val_count = max(1, math.floor(total * validation_ratio)) if validation_ratio > 0 else 0
        train_count = total - held_count - val_count
        if train_count < 1:
            raise ValueError("Split leaves no training items")
        return cls(
            version=1,
            seed=int(seed),
            total=int(total),
            train=tuple(sorted(indices[:train_count])),
            validation=tuple(sorted(indices[train_count : train_count + val_count])),
            held_out=tuple(sorted(indices[train_count + val_count :])),
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = asdict(self)
        doc["digest"] = self.digest
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> SplitManifest:
        doc = json.loads(Path(path).read_text())
        expected_digest = doc.pop("digest", None)
        manifest = cls(
            version=int(doc["version"]),
            seed=int(doc["seed"]),
            total=int(doc["total"]),
            train=tuple(int(x) for x in doc["train"]),
            validation=tuple(int(x) for x in doc["validation"]),
            held_out=tuple(int(x) for x in doc["held_out"]),
        )
        if expected_digest is not None and manifest.digest != expected_digest:
            raise ValueError("Frozen split manifest digest mismatch")
        return manifest


class ShuffledFrameControl:
    """Deterministic negative control replacing live frames with permuted real frames."""

    def __init__(self, frames: np.ndarray, seed: int = 42):
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2 or not np.isfinite(arr).all():
            raise ValueError("ShuffledFrameControl requires at least two valid 2D frames")
        n = arr.shape[0]
        order = list(range(n))
        rng = np.random.default_rng([int(seed), 0])
        for i in range(n - 1, 0, -1):
            j = min(i, int(rng.random() * float(i + 1)))
            order[i], order[j] = order[j], order[i]
        if order == list(range(n)):
            order.append(order.pop(0))
        self.seed = int(seed)
        self._frames = arr[order].copy()

    def frame(self, step: int) -> np.ndarray:
        return self._frames[abs(int(step)) % len(self._frames)]


@dataclass(frozen=True)
class EpisodeOutcome:
    episode_id: int | str
    success: bool
    reward: float
    failure_reason: str | None = None


@dataclass(frozen=True)
class ConditionMetrics:
    name: str
    passed: int
    total: int
    success_rate: float
    mean_reward: float
    median_reward: float
    min_reward: float
    max_reward: float
    failures: tuple[dict[str, object], ...]

    @classmethod
    def from_outcomes(cls, name: str, outcomes: list[EpisodeOutcome]) -> ConditionMetrics:
        if not name.strip() or not outcomes:
            raise ValueError("Expected non-empty condition name and outcomes")
        rewards = np.asarray([o.reward for o in outcomes], dtype=np.float64)
        if not np.isfinite(rewards).all():
            raise ValueError("Non-finite evaluation reward")
        passed = sum(1 for o in outcomes if o.success)
        total = len(outcomes)
        failures = tuple(
            {
                "episode_id": o.episode_id,
                "reward": float(o.reward),
                "reason": o.failure_reason or "missed_criteria",
            }
            for o in outcomes
            if not o.success
        )
        return cls(
            name=name,
            passed=passed,
            total=total,
            success_rate=float(passed) / float(total),
            mean_reward=float(np.mean(rewards)),
            median_reward=float(np.median(rewards)),
            min_reward=float(np.min(rewards)),
            max_reward=float(np.max(rewards)),
            failures=failures,
        )


@dataclass(frozen=True)
class EvaluationReport:
    experiment_id: str
    split_digest: str | None
    conditions: tuple[ConditionMetrics, ...]

    def to_dict(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "split_digest": self.split_digest,
            "conditions": [asdict(c) for c in self.conditions],
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return path

    def summary_markdown(self) -> str:
        lines = [
            "| Condition | Passed | Success rate | Mean reward | Median reward |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for c in self.conditions:
            lines.append(
                f"| {c.name} | {c.passed}/{c.total} | {c.success_rate * 100:.1f}% "
                f"| {c.mean_reward:.4f} | {c.median_reward:.4f} |"
            )
        return "\n".join(lines)


def evaluate_controllers(
    experiment_id: str,
    cases: list[object],
    runners: dict[str, Callable[[object], EpisodeOutcome]],
    *,
    split_digest: str | None = None,
) -> EvaluationReport:
    """Run every controller/control condition across the same frozen case list."""
    if not experiment_id or not cases or not runners:
        raise ValueError("Expected non-empty experiment_id, cases and runners")
    metrics = []
    for name, runner in runners.items():
        outcomes = [runner(case) for case in cases]
        metrics.append(ConditionMetrics.from_outcomes(name, outcomes))
    return EvaluationReport(
        experiment_id=experiment_id,
        split_digest=split_digest,
        conditions=tuple(metrics),
    )
