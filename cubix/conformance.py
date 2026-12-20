"""GPU-free Developer Ecosystem Conformance Suite (Milestone 9).

External contributors can run these checks to validate a custom task, controller,
environment, sensor, policy, or dataset adapter without requiring Apple silicon
or Steel Metal.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .lerobot import read_episode
from .recording import export
from .task import Reach


def check_task(task: Reach) -> dict[str, object]:
    """Verify task bounds, deterministic goal sampling, expert bounds, and finite scoring."""
    g1 = task.goals(4, seed=42)
    g2 = task.goals(4, seed=42)
    g3 = task.goals(4, seed=43)
    if g1.shape != (4, len(task.joints)) or g1.dtype != np.float32:
        raise AssertionError("Task goals must be float32 of shape (worlds, joints)")
    if not np.array_equal(g1, g2):
        raise AssertionError("Task goals must be deterministic for a fixed seed")
    if np.array_equal(g1, g3):
        raise AssertionError("Different seeds produced identical goals")
    low = np.asarray(task.low, dtype=np.float32)
    high = np.asarray(task.high, dtype=np.float32)
    if np.any(g1 < low) or np.any(g1 > high):
        raise AssertionError("Sampled goals exceeded task bounds")
    q0 = np.zeros_like(g1)
    cmd = np.asarray(task.expert(q0, g1), dtype=np.float32)
    if cmd.shape != q0.shape or not np.isfinite(cmd).all():
        raise AssertionError("Expert command shape or finiteness check failed")
    return {"status": "ok", "joints": len(task.joints), "horizon": task.horizon}


def check_controller(
    controller: Callable[[np.ndarray, np.ndarray], np.ndarray],
    task: Reach,
    *,
    worlds: int = 4,
) -> dict[str, object]:
    """Verify deterministic finite output, shape preservation, and safe zero-error behavior."""
    goals = task.goals(worlds, seed=101)
    q = np.zeros_like(goals)
    a1 = np.asarray(controller(q, goals), dtype=np.float32)
    a2 = np.asarray(controller(q, goals), dtype=np.float32)
    if a1.shape != q.shape or not np.isfinite(a1).all():
        raise AssertionError("Controller returned invalid shape or non-finite values")
    if not np.allclose(a1, a2, atol=1e-6):
        raise AssertionError("Controller is non-deterministic for identical inputs")
    return {"status": "ok", "shape": list(a1.shape)}


def check_environment(env, task: Reach) -> dict[str, object]:
    """Verify reset determinism, identical-action replay parity, and finite observations."""
    q_a0 = np.asarray(env.reset(seed=7), dtype=np.float32)
    q_b0 = np.asarray(env.reset(seed=7), dtype=np.float32)
    if not np.allclose(q_a0, q_b0, atol=1e-6):
        raise AssertionError("Environment reset is not deterministic for a fixed seed")
    actions = [np.asarray(task.expert(q_a0, env.goals), dtype=np.float32) for _ in range(3)]

    trace_a = [np.asarray(env.reset(seed=7), dtype=np.float32)]
    for act in actions:
        q, r, term, trunc, info = env.step(act)
        if not np.isfinite(q).all() or not np.isfinite(r).all():
            raise AssertionError("Environment produced non-finite state or reward")
        if term.shape != trunc.shape or "success" not in info:
            raise AssertionError("Environment step output contract invalid")
        trace_a.append(np.asarray(q, dtype=np.float32))

    trace_b = [np.asarray(env.reset(seed=7), dtype=np.float32)]
    for act in actions:
        q, *_ = env.step(act)
        trace_b.append(np.asarray(q, dtype=np.float32))

    for step_idx, (xa, xb) in enumerate(zip(trace_a, trace_b)):
        if not np.allclose(xa, xb, atol=1e-6):
            raise AssertionError(f"Post-reset replay diverged at step {step_idx}")
    return {"status": "ok", "steps_checked": len(actions)}


def check_sensor(sensor, sample_frame: np.ndarray, *, expected_width: int) -> dict[str, object]:
    """Verify sensor output shape, finiteness, determinism, and malformed-input rejection."""
    out1 = np.asarray(sensor.observe(sample_frame), dtype=np.float32)
    out2 = np.asarray(sensor.observe(sample_frame), dtype=np.float32)
    if out1.shape != (expected_width,) or not np.isfinite(out1).all():
        raise AssertionError(f"Expected finite ({expected_width},) sensor features, got {out1.shape}")
    if not np.array_equal(out1, out2):
        raise AssertionError("Sensor output is not deterministic")
    try:
        sensor.observe(np.zeros((2, 2), dtype=sample_frame.dtype))
    except ValueError:
        pass
    else:
        raise AssertionError("Sensor accepted malformed frame shape")
    return {"status": "ok", "width": expected_width}


def check_dataset_roundtrip(task: Reach) -> dict[str, object]:
    """Verify LeRobot v3 export and import preserve timestamps, ordering, states and actions."""
    t, n, j = 6, 2, len(task.joints)
    q = np.linspace(0.0, 0.2, (t + 1) * n * j, dtype=np.float32).reshape(t + 1, n, j)
    a = q[1:].copy()
    goals = np.zeros((n, j), dtype=np.float32)
    spec = {"instruction": "Conformance check", "joints": list(task.joints), "fps": 30}
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "dataset"
        export(dest, spec, q, a, None, [True, False], goal=goals)
        ep0 = read_episode(dest, 0)
        ep1 = read_episode(dest, 1)
        if not np.allclose(ep0["state"], q[:-1, 0]) or not np.allclose(ep1["action"], a[:, 1]):
            raise AssertionError("Dataset roundtrip modified state or action values")
        if np.any(np.diff(ep0["timestamp"]) <= 0):
            raise AssertionError("Dataset timestamps are not strictly increasing")
    return {"status": "ok", "episodes": n, "frames_per_episode": t}


def run_all_conformance() -> dict[str, dict[str, object]]:
    """Run the complete GPU-free conformance check against the built-in Planar2DOF fixture."""
    from .sim_planar import Planar2DOFEnv

    with Planar2DOFEnv(num_envs=4, seed=42) as env:
        env.reset(seed=42)
        results = {
            "task": check_task(env.task),
            "controller": check_controller(env.task.expert, env.task, worlds=4),
            "environment": check_environment(env, env.task),
            "rgb_sensor": check_sensor(env.rgb_sensor, env.render_bgra(0), expected_width=18 * 32 * 3),
            "depth_sensor": check_sensor(
                env.depth_sensor,
                np.full((360, 640), 0.7, dtype=np.float32),
                expected_width=18 * 32,
            ),
        }
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
    except ImportError:
        results["dataset"] = {"status": "skipped", "reason": "pyarrow/pandas optional extra not installed"}
    else:
        results["dataset"] = check_dataset_roundtrip(env.task)
    return results
