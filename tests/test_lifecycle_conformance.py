"""Tests for WorldLifecycle, ObservationSchema, Planar2DOFEnv, task registry, and Conformance Suite."""

import numpy as np
import pytest

import cubix
from cubix.conformance import run_all_conformance
from cubix.env import WorldLifecycle
from cubix.sensors import (
    DepthGridSensor,
    MultiCameraObservation,
    ObservationSchema,
    RGBGridSensor,
    SensorChannel,
    SensorKind,
)


def test_world_lifecycle_independent_termination_and_truncation():
    life = WorldLifecycle(worlds=3, max_steps=3)
    s1 = life.record([1.0, -0.5, 0.2], [True, False, False], [True, False, False])
    assert s1.terminated.tolist() == [True, False, False]
    assert s1.truncated.tolist() == [False, False, False]
    assert s1.reset_mask.tolist() == [True, False, False]
    assert s1.completed_lengths == [1]
    life.apply_reset(s1.reset_mask)
    assert life.steps.tolist() == [0, 1, 1]

    s2 = life.record([0.3, -0.2, 0.4], [False, False, True], [False, False, True])
    assert s2.reset_mask.tolist() == [False, False, True]
    life.apply_reset(s2.reset_mask)

    s3 = life.record([0.1, 0.0, 0.1], [False, False, False], [False, False, False])
    # World 1 hits max_steps=3 and truncates independently while worlds 0 and 2 continue.
    assert s3.truncated.tolist() == [False, True, False]
    assert s3.reset_mask.tolist() == [False, True, False]
    assert life.total_completed == 3
    assert life.total_successes == 2


def test_observation_schema_depth_and_multi_camera():
    depth = np.full((360, 640), 0.6, dtype=np.float32)
    depth[0, 0] = np.nan
    sensor = DepthGridSensor(min_meters=0.1, max_meters=1.1)
    dgrid = sensor.observe(depth)
    assert dgrid.shape == (18 * 32,)
    assert abs(dgrid[1] - 0.5) < 1e-5
    assert dgrid[0] > 0.5

    schema = ObservationSchema(
        [
            SensorChannel("joints", SensorKind.JOINTS, 2),
            SensorChannel("depth", SensorKind.DEPTH_GRID, 18 * 32),
        ]
    )
    flat = schema.assemble({"joints": [0.1, -0.2], "depth": dgrid})
    assert flat.shape == (2 + 576,)
    np.testing.assert_allclose(schema.slice(flat, "joints"), [0.1, -0.2], atol=1e-6)

    rgb = RGBGridSensor().observe(np.zeros((360, 640, 4), dtype=np.uint8))
    multi = MultiCameraObservation(
        joints=np.array([0.1, -0.2], dtype=np.float32),
        cameras={"wrist": rgb, "fixed": rgb},
        simulation_time=0.25,
    )
    assert set(multi.cameras.keys()) == {"wrist", "fixed"}


def test_planar2dof_make_auto_reset_and_full_conformance():
    assert "Planar2DOF" in cubix.list_tasks()
    with cubix.make("Planar2DOF", num_envs=4, device="cpu", seed=42, auto_reset=True) as env:
        q = env.reset(seed=42)
        assert q.shape == (4, 2)
        for _ in range(45):
            q, rew, _, _, _ = env.step(env.task.expert(q, env.goals))
            assert np.isfinite(q).all() and np.isfinite(rew).all()
        assert env.lifecycle.total_completed >= 4
        assert env.lifecycle.total_successes >= 4
        assert env.render_rgb_grid(0).shape == (18 * 32 * 3,)
        assert env.render_depth_grid(0).shape == (18 * 32,)

    results = run_all_conformance()
    for section in ("task", "controller", "environment", "rgb_sensor", "depth_sensor"):
        assert results[section]["status"] == "ok"


def test_custom_task_registration():
    called = []

    def factory(**kwargs):
        called.append(kwargs)
        return "custom-env"

    cubix.register_task("CustomFixture", factory, overwrite=True)
    assert "CustomFixture" in cubix.list_tasks()
    assert cubix.make("CustomFixture", device="cpu", seed=9) == "custom-env"
    assert called[0]["seed"] == 9
    with pytest.raises(ValueError, match="already registered"):
        cubix.register_task("CustomFixture", factory)
