"""Tests for RGBFrameSensor, Spatial Softmax VisualACT (ACT-v2), disjoint placement splits, and benchmark analysis."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cubix.act import save_safetensors_portable
from cubix.placement import assess
from cubix.placement_benchmark import (
    analyze_benchmark_run,
    generate_benchmark_plan,
    sha256_file,
    validate_benchmark_plan,
)
from cubix.sensors import RGBFrameSensor
from cubix.visual_act import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HIDDEN_DIM,
    SPATIAL_CHANNELS,
    SPATIAL_H,
    SPATIAL_W,
    VISUAL_DIM_PER_CAMERA,
    PortableVisualACTPolicy,
    ShuffledMultiFrameControl,
    camera_weight_keys,
    conv2d_nhwc,
    coordinate_grids,
    spatial_softmax,
)


def _make_visual_act_checkpoint(
    path: Path,
    *,
    cameras: list[str],
    joints: int = 6,
    chunk_size: int = 12,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    in_dim = len(cameras) * VISUAL_DIM_PER_CAMERA + joints * 2
    out_dim = chunk_size * joints
    tensors: dict[str, np.ndarray] = {
        "q_center": np.zeros(joints, dtype=np.float32),
        "q_scale": np.ones(joints, dtype=np.float32),
        "v_center": np.zeros(joints, dtype=np.float32),
        "v_scale": np.full(joints, 0.05, dtype=np.float32),
        "limits": np.full(joints, 0.25, dtype=np.float32),
        "low": np.full(joints, -1.5, dtype=np.float32),
        "high": np.full(joints, 1.5, dtype=np.float32),
        "dec.0.weight": rng.normal(0, 0.15, (HIDDEN_DIM, in_dim)).astype(np.float32),
        "dec.0.bias": np.zeros(HIDDEN_DIM, dtype=np.float32),
        "dec.1.weight": rng.normal(0, 0.15, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32),
        "dec.1.bias": np.zeros(HIDDEN_DIM, dtype=np.float32),
        "head.weight": rng.normal(0, 0.15, (out_dim, HIDDEN_DIM)).astype(np.float32),
        "head.bias": np.zeros(out_dim, dtype=np.float32),
    }
    for cam in cameras:
        ck = camera_weight_keys(cam)
        tensors[ck[0]] = rng.normal(0, 0.2, (16, 5, 5, 3)).astype(np.float32)
        tensors[ck[1]] = np.zeros(16, dtype=np.float32)
        tensors[ck[2]] = rng.normal(0, 0.2, (24, 3, 3, 16)).astype(np.float32)
        tensors[ck[3]] = np.zeros(24, dtype=np.float32)
        tensors[ck[4]] = rng.normal(0, 0.2, (SPATIAL_CHANNELS, 3, 3, 24)).astype(np.float32)
        tensors[ck[5]] = np.zeros(SPATIAL_CHANNELS, dtype=np.float32)

    meta = {
        "architecture": "ACT-v2",
        "cameras": ",".join(cameras),
        "chunk_size": str(chunk_size),
        "ensemble_decay": "0.05",
        "frame_height": str(FRAME_HEIGHT),
        "frame_width": str(FRAME_WIDTH),
        "scene": "test-scene",
        "task": "test-task",
    }
    return save_safetensors_portable(path, tensors, metadata=meta)


def _make_act_v1_checkpoint(path: Path, *, joints: int = 6, chunk_size: int = 8, seed: int = 5) -> Path:
    rng = np.random.default_rng(seed)
    in_dim = 1728 + joints
    hidden = 128
    out_dim = chunk_size * joints
    tensors = {
        "q_center": np.zeros(joints, dtype=np.float32),
        "q_scale": np.ones(joints, dtype=np.float32),
        "rgb_center": np.zeros(1728, dtype=np.float32),
        "rgb_scale": np.ones(1728, dtype=np.float32),
        "limits": np.full(joints, 0.25, dtype=np.float32),
        "low": np.full(joints, -1.5, dtype=np.float32),
        "high": np.full(joints, 1.5, dtype=np.float32),
        "enc.0.weight": rng.normal(0, 0.05, (hidden, in_dim)).astype(np.float32),
        "enc.0.bias": np.zeros(hidden, dtype=np.float32),
        "enc.1.weight": rng.normal(0, 0.05, (hidden, hidden)).astype(np.float32),
        "enc.1.bias": np.zeros(hidden, dtype=np.float32),
        "head.weight": rng.normal(0, 0.05, (out_dim, hidden)).astype(np.float32),
        "head.bias": np.zeros(out_dim, dtype=np.float32),
    }
    meta = {
        "architecture": "ACT-v1",
        "camera": "wrist_test",
        "chunk_size": str(chunk_size),
        "ensemble_decay": "0.05",
        "scene": "test-scene",
        "task": "test-task",
    }
    return save_safetensors_portable(path, tensors, metadata=meta)


def test_rgb_frame_sensor_exact_box_average():
    bgra = np.zeros((360, 640, 4), dtype=np.uint8)
    # Single red pixel at top-left -> 255 >> 6 == 3
    bgra[0, 0, 2] = 255
    # Single blue pixel at bottom-right -> 255 >> 6 == 3
    bgra[359, 639, 0] = 255
    # Full 8x8 green block at cell (1, 2) -> (64 * 128) >> 6 == 128
    bgra[8:16, 16:24, 1] = 128

    out = RGBFrameSensor().observe(bgra)
    assert out.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert out.dtype == np.uint8
    assert tuple(out[0, 0]) == (3, 0, 0)
    assert tuple(out[44, 79]) == (0, 0, 3)
    assert tuple(out[1, 2]) == (0, 128, 0)

    with pytest.raises(ValueError):
        RGBFrameSensor().observe(np.zeros((10, 10, 4), dtype=np.uint8))


def test_conv2d_nhwc_matches_naive_reference():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(2, 7, 9, 3)).astype(np.float32)
    w = rng.normal(size=(4, 3, 3, 3)).astype(np.float32)
    b = rng.normal(size=(4,)).astype(np.float32)
    got = conv2d_nhwc(x, w, b, stride=2, padding=1)

    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    expected = np.zeros((2, 4, 5, 4), dtype=np.float32)
    for n in range(2):
        for r in range(4):
            for c in range(5):
                patch = padded[n, r * 2 : r * 2 + 3, c * 2 : c * 2 + 3, :]
                for o in range(4):
                    expected[n, r, c, o] = float(np.sum(patch * w[o]) + b[o])
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_spatial_softmax_recovers_exact_keypoint_coordinates():
    pos_x, pos_y = coordinate_grids()
    logits = np.full((1, SPATIAL_H, SPATIAL_W, SPATIAL_CHANNELS), -20.0, dtype=np.float32)
    # Channel 0 peaks at top-left (0, 0) -> (-1, -1)
    logits[0, 0, 0, 0] = 20.0
    # Channel 1 peaks at bottom-right (11, 19) -> (+1, +1)
    logits[0, SPATIAL_H - 1, SPATIAL_W - 1, 1] = 20.0
    # Channel 2 peaks at (6, 10)
    logits[0, 6, 10, 2] = 20.0

    coords = spatial_softmax(logits, pos_x, pos_y)
    assert coords.shape == (1, VISUAL_DIM_PER_CAMERA)
    assert np.isclose(coords[0, 0], -1.0, atol=1e-5)
    assert np.isclose(coords[0, SPATIAL_CHANNELS + 0], -1.0, atol=1e-5)
    assert np.isclose(coords[0, 1], 1.0, atol=1e-5)
    assert np.isclose(coords[0, SPATIAL_CHANNELS + 1], 1.0, atol=1e-5)
    assert np.isclose(coords[0, 2], 10.0 / 19.0 * 2.0 - 1.0, atol=1e-5)
    assert np.isclose(coords[0, SPATIAL_CHANNELS + 2], 6.0 / 11.0 * 2.0 - 1.0, atol=1e-5)


@pytest.mark.parametrize("cameras", [[], ["wrist"], ["wrist", "fixed"]])
def test_portable_visual_act_modes_velocity_and_sensitivity(tmp_path: Path, cameras: list[str]):
    ckpt = _make_visual_act_checkpoint(tmp_path / "model.safetensors", cameras=cameras)
    policy = PortableVisualACTPolicy(ckpt, joints=6, identity={"scene": "test-scene"})
    assert list(policy.cameras) == cameras

    q0 = np.array([0.1, -0.2, 0.3, -0.1, 0.05, 0.4], dtype=np.float32)
    q1 = q0 + np.array([0.05, -0.04, 0.02, 0.01, -0.03, 0.0], dtype=np.float32)

    frame_a = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    frame_a[10:18, 12:20, 0] = 230
    frame_b = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    frame_b[28:36, 56:64, 0] = 230

    frames_a = {c: frame_a for c in cameras}
    frames_b = {c: frame_b for c in cameras}

    policy.reset()
    a0 = policy(q0, frames_a)
    a1 = policy(q1, frames_a)
    assert a0.shape == (6,) and np.isfinite(a0).all()
    assert a1.shape == (6,) and np.isfinite(a1).all()

    # Reset reproduces identical sequence
    policy.reset()
    np.testing.assert_allclose(policy(q0, frames_a), a0, atol=1e-6)

    # Visual policies respond meaningfully to moving the object in the frame
    if cameras:
        policy.reset()
        a0_moved = policy(q0, frames_b)
        assert float(np.max(np.abs(a0_moved - a0))) > 1e-4

        with pytest.raises(ValueError):
            policy(q0, {})


def test_shuffled_multi_frame_control_is_deterministic_derangement():
    rng = np.random.default_rng(99)
    wrist = rng.integers(0, 256, size=(8, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    fixed = rng.integers(0, 256, size=(8, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    ctrl_a = ShuffledMultiFrameControl({"wrist": wrist, "fixed": fixed}, ["wrist", "fixed"], seed=42)
    ctrl_b = ShuffledMultiFrameControl({"wrist": wrist, "fixed": fixed}, ["wrist", "fixed"], seed=42)

    same_as_identity = 0
    for step in range(8):
        fa = ctrl_a.frames(step)
        fb = ctrl_b.frames(step)
        np.testing.assert_array_equal(fa["wrist"], fb["wrist"])
        np.testing.assert_array_equal(fa["fixed"], fb["fixed"])
        if np.array_equal(fa["wrist"], wrist[step]):
            same_as_identity += 1
    assert same_as_identity < 8


def test_disjoint_placement_plan_generation_and_validation():
    plan = generate_benchmark_plan(
        train_count=20,
        recovery_count=5,
        held_out_count=8,
        seed=42,
        container="bowl",
        cube_half_range_mm=(10.0, 10.0),
        bin_half_range_mm=(6.0, 6.0),
        min_separation_mm=2.0,
    )
    validate_benchmark_plan(plan)
    rec = [t for t in plan["train"] if t["recovery"]]
    assert len(rec) == 5
    for item in rec:
        assert 12 <= item["perturbStart"] <= 45
        assert 10 <= item["perturbDuration"] <= 19
        assert len(item["perturbRad"]) == 6
        assert item["perturbRad"][5] == 0.0

    # Inject an overlap and verify rejection
    bad = json.loads(json.dumps(plan))
    bad["train"][0]["cubeXMM"] = bad["heldOut"][0]["cubeXMM"]
    bad["train"][0]["cubeYMM"] = bad["heldOut"][0]["cubeYMM"]
    bad["train"][0]["binXMM"] = bad["heldOut"][0]["binXMM"]
    bad["train"][0]["binYMM"] = bad["heldOut"][0]["binYMM"]
    with pytest.raises(ValueError, match="overlaps held-out"):
        validate_benchmark_plan(bad)


def test_visual_benchmark_prepare_and_report_end_to_end(tmp_path: Path):
    run_dir = tmp_path / "bench"
    script = Path(__file__).resolve().parent / "visual_benchmark.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "prepare",
            str(run_dir),
            "--preset",
            "quick",
            "--train",
            "8",
            "--recovery",
            "2",
            "--held-out",
            "4",
            "--steps",
            "10",
            "--baseline-steps",
            "10",
        ],
        check=True,
    )

    spec = json.loads((run_dir / "benchmark_plan.json").read_text())
    held_out = spec["plan"]["heldOut"]
    models_dir = run_dir / "models"
    models_dir.mkdir()

    # Write synthetic frozen checkpoints & SHA-256 digests
    ckpts = {
        "baseline_act_v1": _make_act_v1_checkpoint(models_dir / "baseline_act_v1.safetensors"),
        "joints_only": _make_visual_act_checkpoint(models_dir / "joints_only.safetensors", cameras=[]),
        "wrist_cnn": _make_visual_act_checkpoint(models_dir / "wrist_cnn.safetensors", cameras=["wrist"]),
        "multicam_cnn": _make_visual_act_checkpoint(
            models_dir / "multicam_cnn.safetensors", cameras=["wrist", "fixed"]
        ),
    }
    digests = {}
    for name, path in ckpts.items():
        h = sha256_file(path)
        (models_dir / f"{name}.sha256").write_text(h + "\n")
        digests[name] = h

    (run_dir / "collection_summary.json").write_text(
        json.dumps({"collected": 8, "attempted": 8, "recoveryCollected": 2, "recoveryAttempted": 2})
    )

    # Synthesize valid physical traces + exact matching policy inputs for forward parity check
    from cubix.act import PortableACTPolicy

    policies = {
        "baseline_act_v1": PortableACTPolicy(ckpts["baseline_act_v1"], joints=6),
        "joints_only": PortableVisualACTPolicy(ckpts["joints_only"], joints=6),
        "wrist_cnn": PortableVisualACTPolicy(ckpts["wrist_cnn"], joints=6),
        "multicam_cnn": PortableVisualACTPolicy(ckpts["multicam_cnn"], joints=6),
    }

    rng = np.random.default_rng(123)
    for cond in spec["evalConditions"]:
        model_name = cond.removesuffix("_shuffled")
        pol = policies[model_name]
        cond_dir = run_dir / "eval" / cond
        cond_dir.mkdir(parents=True)
        for idx, layout in enumerate(held_out):
            q = np.zeros((249, 1, 6), dtype=np.float32)
            # Make shoulder_pan track cubeYMM for multicam_cnn so spatial adaptation is measurable
            if cond == "multicam_cnn":
                q[20:100, 0, 0] = float((layout["cubeYMM"] + 46.0) * 0.005)
                q[20:100, 0, 1] = float((layout["cubeXMM"] - 215.0) * 0.005)
            q[:40, 0, 5] = 0.7
            q[90:, 0, 5] = 0.2

            pol.reset()
            actions = np.zeros((248, 1, 6), dtype=np.float32)
            inputs_arrays: dict[str, np.ndarray] = {}
            if model_name == "baseline_act_v1":
                rgb = rng.uniform(0.0, 1.0, (248, 1728)).astype(np.float32)
                for t in range(248):
                    actions[t, 0] = pol(q[t, 0], rgb[t])
                inputs_arrays["rgb"] = rgb
            else:
                cams = pol.cameras
                cam_data = {
                    c: rng.integers(0, 256, size=(248, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    for c in cams
                }
                for t in range(248):
                    actions[t, 0] = pol(q[t, 0], {c: cam_data[c][t] for c in cams})
                inputs_arrays.update(cam_data)

            # Build valid placement samples (succeed for multicam_cnn, miss for others)
            samples = np.zeros((249, 1, 9), dtype=np.float32)
            cx, cy = layout["cubeXMM"] / 1000.0, layout["cubeYMM"] / 1000.0
            bx, by = layout["binXMM"] / 1000.0, layout["binYMM"] / 1000.0
            samples[:, 0, 0] = cx
            samples[:, 0, 1] = cy
            samples[:, 0, 2] = 0.315
            samples[:, 0, 3] = bx
            samples[:, 0, 4] = by
            samples[:, 0, 5] = 0.300
            samples[:, 0, 8] = 1.0
            if cond == "multicam_cnn":
                samples[80:160, 0, 2] = 0.380
                samples[80:160, 0, 6] = 1.0
                samples[200:, 0, 0] = bx
                samples[200:, 0, 1] = by
                samples[200:, 0, 2] = 0.320
                samples[200:, 0, 7] = 1.0
            success, reward = assess(samples, 15)
            save_safetensors_portable(
                cond_dir / f"{layout['id']}.safetensors",
                {
                    "q": q,
                    "action": actions,
                    "samples": samples,
                    "reward": reward.astype(np.float32),
                    "success": success.astype(np.float32),
                },
                metadata={"model_sha256": digests[model_name], "condition": cond},
            )
            if idx == 0 and inputs_arrays:
                save_safetensors_portable(cond_dir / f"{layout['id']}.inputs.safetensors", inputs_arrays)

    summary = analyze_benchmark_run(run_dir)
    by_cond = {c["condition"]: c for c in summary["conditions"]}
    assert by_cond["multicam_cnn"]["placed"] == 4
    assert by_cond["joints_only"]["placed"] == 0
    assert by_cond["multicam_cnn"]["parity_checked_trials"] == 1
    assert by_cond["multicam_cnn"]["max_parity_error_rad"] < 1e-5
    assert (run_dir / "benchmark_scores.csv").is_file()
    assert (run_dir / "benchmark_report.md").is_file()

    # Tampering with a frozen checkpoint must be rejected
    orig = ckpts["multicam_cnn"].read_bytes()
    ckpts["multicam_cnn"].write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analyze_benchmark_run(run_dir)
