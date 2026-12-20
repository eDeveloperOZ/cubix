"""Tests for ACT action chunking, temporal ensembling, and portable safetensors checkpoints."""

import numpy as np
import pytest

from cubix.act import (
    ActionChunkBuffer,
    PortableACTPolicy,
    build_chunk_windows,
    load_safetensors_portable,
    save_safetensors_portable,
    validate_act_checkpoint,
)


def test_action_chunk_buffer_temporal_ensembling_and_bounds():
    buf = ActionChunkBuffer(
        joints=2,
        chunk_size=3,
        ensemble_decay=0.5,
        bounds=np.array([[-1.0, 1.0], [-0.5, 0.5]], dtype=np.float32),
    )
    a0 = buf.step(np.array([[0.2, 0.0], [0.4, 0.2], [0.6, 0.8]], dtype=np.float32))
    np.testing.assert_allclose(a0, [0.2, 0.0], atol=1e-6)

    a1 = buf.step(np.array([[0.5, 0.6], [0.7, 0.6], [0.9, 0.6]], dtype=np.float32))
    # Weighted mean of 0.5 (age 0, w=1) and 0.4 (age 1, w=exp(-0.5))
    w0, w1 = 1.0, np.exp(-0.5)
    expected_j0 = (w0 * 0.5 + w1 * 0.4) / (w0 + w1)
    assert abs(a1[0] - expected_j0) < 1e-5
    assert a1[1] <= 0.5 + 1e-6  # clipped by upper bound

    buf.reset()
    assert buf.current_step == 0
    with pytest.raises(ValueError):
        buf.next_action()


def test_chunk_windows_respect_episode_boundaries():
    ep1 = {
        "states": np.array([[0.0, 0.0], [0.1, 0.2]], dtype=np.float32),
        "actions": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
    }
    ep2 = {
        "states": np.array([[1.0, -1.0]], dtype=np.float32),
        "actions": np.array([[1.1, -0.9]], dtype=np.float32),
    }
    data = build_chunk_windows([ep1, ep2], chunk_size=3)
    assert data["states"].shape == (3, 2)
    assert data["chunks"].shape == (3, 6)
    # Last step of ep1 pads with ep1's final action, never leaking into ep2.
    np.testing.assert_allclose(data["chunks"][1], [0.2, 0.2, 0.2, 0.2, 0.2, 0.2], atol=1e-6)
    np.testing.assert_allclose(data["chunks"][2], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1], atol=1e-6)


def test_portable_act_safetensors_roundtrip_and_identity_checks(tmp_path):
    joints, hidden, chunk_size = 2, 16, 4
    rng = np.random.default_rng(7)
    tensors = {
        "q_center": np.zeros(joints, dtype=np.float32),
        "q_scale": np.ones(joints, dtype=np.float32),
        "limits": np.full(joints, 0.1, dtype=np.float32),
        "low": np.full(joints, -1.0, dtype=np.float32),
        "high": np.full(joints, 1.0, dtype=np.float32),
        "enc.0.weight": rng.normal(0, 0.1, (hidden, joints)).astype(np.float32),
        "enc.0.bias": np.zeros(hidden, dtype=np.float32),
        "enc.1.weight": rng.normal(0, 0.1, (hidden, hidden)).astype(np.float32),
        "enc.1.bias": np.zeros(hidden, dtype=np.float32),
        "head.weight": rng.normal(0, 0.1, (chunk_size * joints, hidden)).astype(np.float32),
        "head.bias": np.zeros(chunk_size * joints, dtype=np.float32),
    }
    meta = {
        "architecture": "ACT-v1",
        "chunk_size": str(chunk_size),
        "ensemble_decay": "0.1",
        "scene": "scene-hash-1",
        "task": "task-hash-1",
        "joints": "base_hinge,elbow_hinge",
    }
    ckpt = tmp_path / "ACT.safetensors"
    save_safetensors_portable(ckpt, tensors, meta)
    loaded_tensors, loaded_meta = load_safetensors_portable(ckpt)
    assert loaded_meta == meta
    for k, v in tensors.items():
        np.testing.assert_array_equal(loaded_tensors[k], v)

    policy = PortableACTPolicy(
        ckpt,
        joints=joints,
        identity={"scene": "scene-hash-1", "task": "task-hash-1"},
    )
    a0 = policy(np.array([0.1, -0.2], dtype=np.float32))
    a1 = policy(np.array([0.12, -0.18], dtype=np.float32))
    assert a0.shape == (joints,) and a1.shape == (joints,)
    assert np.isfinite(a0).all() and np.isfinite(a1).all()

    with pytest.raises(ValueError, match="mismatch"):
        validate_act_checkpoint(loaded_tensors, loaded_meta, joints=joints, identity={"scene": "wrong"})

    bad = dict(loaded_tensors)
    bad["head.bias"] = np.array([np.nan] * (chunk_size * joints), dtype=np.float32)
    with pytest.raises(ValueError, match="Invalid ACT tensor"):
        validate_act_checkpoint(bad, loaded_meta, joints=joints)
