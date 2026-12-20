"""Verify Python matches the shared cross-language golden fixture verified by Swift RuntimeChecks."""

import json
from pathlib import Path

import numpy as np

from cubix.act import ActionChunkBuffer
from cubix.env import WorldLifecycle
from cubix.evaluate import SplitManifest
from cubix.objectives import score_relative, score_stages

GOLDEN = Path(__file__).resolve().parent / "golden/runtime_vectors.json"


def test_golden_parity_matches_python_reference():
    doc = json.loads(GOLDEN.read_text())

    for item in doc["reset_streams"]:
        rng = np.random.default_rng([item["seed"], item["round"]])
        got = [float(rng.random()) for _ in range(len(item["values"]))]
        assert got == item["values"]

    cfg = doc["action_chunking"]
    buf = ActionChunkBuffer(
        joints=cfg["joints"],
        chunk_size=cfg["chunk_size"],
        ensemble_decay=cfg["decay"],
    )
    for chunk, expected in zip(cfg["chunks"], cfg["expected"]):
        actual = buf.step(np.asarray(chunk, dtype=np.float32))
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    rel = doc["relative_poses"]
    rel_ok, rel_rew, _ = score_relative(rel["frames"], rel["tolerances"], rel["hold"])
    assert rel_ok.tolist() == rel["expected_success"]
    np.testing.assert_allclose(rel_rew, rel["expected_reward"], atol=1e-5)

    st = doc["multi_stage"]
    st_ok, st_rew, st_det = score_stages(st["frames"], st["stages"], st["hold"])
    assert st_ok.tolist() == st["expected_success"]
    assert [d["stages_completed"] for d in st_det] == st["expected_completed"]
    np.testing.assert_allclose(st_rew, st["expected_reward"], atol=1e-5)

    lc = doc["lifecycle"]
    life = WorldLifecycle(worlds=lc["worlds"], max_steps=lc["max_steps"])
    for step in lc["steps"]:
        out = life.record(step["rewards"], step["terminated"], step["successes"])
        assert out.truncated.tolist() == step["expected_truncated"]
        assert out.reset_mask.tolist() == step["expected_reset_mask"]
        life.apply_reset(out.reset_mask)
    assert life.total_completed == lc["expected_total_completed"]
    assert life.total_successes == lc["expected_total_successes"]

    sp = doc["split_manifest"]
    manifest = SplitManifest.create(
        total=sp["total"],
        seed=sp["seed"],
        validation_ratio=sp["validation_ratio"],
        held_out_ratio=sp["held_out_ratio"],
    )
    assert list(manifest.train) == sp["train"]
    assert list(manifest.validation) == sp["validation"]
    assert list(manifest.held_out) == sp["held_out"]

    from cubix.placement_benchmark import generate_benchmark_plan
    from cubix.sensors import RGBFrameSensor

    rf = doc["rgb_frame"]
    rng = np.random.default_rng([rf["seed"], 0])
    raw = np.fromiter((min(255, int(float(rng.uniform()) * 256.0)) for _ in range(360 * 2560)), dtype=np.uint8)
    frame_flat = RGBFrameSensor().observe(raw.reshape(360, 640, 4)).reshape(-1)
    assert [int(frame_flat[i]) for i in rf["sample_indices"]] == rf["expected_bytes"]

    pp = doc["placement_plan"]
    plan = generate_benchmark_plan(
        train_count=pp["train_count"],
        recovery_count=pp["recovery_count"],
        held_out_count=pp["held_out_count"],
        seed=pp["seed"],
        container=pp["container"],
        cube_half_range_mm=tuple(pp["cube_half_range_mm"]),
        bin_half_range_mm=tuple(pp["bin_half_range_mm"]),
        min_separation_mm=pp["min_separation_mm"],
    )
    assert plan["heldOut"] == pp["held_out"]
    assert plan["train"] == pp["train"]

