"""Tests for frozen splits, shuffled-RGB negative controls, and multi-condition evaluation reports."""

import numpy as np
import pytest

from cubix.evaluate import (
    EpisodeOutcome,
    ShuffledFrameControl,
    SplitManifest,
    evaluate_controllers,
)
from cubix.sim_planar import Planar2DOFEnv


def test_frozen_split_manifest_integrity_and_tamper_rejection(tmp_path):
    split = SplitManifest.create(total=20, seed=42, validation_ratio=0.2, held_out_ratio=0.2)
    assert len(split.train) == 12
    assert len(split.validation) == 4
    assert len(split.held_out) == 4
    assert set(split.train).isdisjoint(split.validation)
    assert set(split.train).isdisjoint(split.held_out)
    assert set(split.validation).isdisjoint(split.held_out)

    path = split.save(tmp_path / "split.json")
    restored = SplitManifest.load(path)
    assert restored == split

    # Tampering with a frozen split must fail digest verification.
    path.write_text(path.read_text().replace('"seed": 42', '"seed": 43'))
    with pytest.raises(ValueError, match="digest mismatch"):
        SplitManifest.load(path)


def test_shuffled_frame_control_and_evaluation_report_on_planar_2dof(tmp_path):
    with Planar2DOFEnv(num_envs=1, seed=42) as env:
        env.reset(seed=42)
        frames = []
        for _ in range(6):
            frames.append(env.render_rgb_grid(0))
            env.step(env.task.expert(env.q, env.goals))
        stack = np.stack(frames, axis=0)

    ctrl1 = ShuffledFrameControl(stack, seed=42)
    ctrl2 = ShuffledFrameControl(stack, seed=42)
    for t in range(6):
        np.testing.assert_array_equal(ctrl1.frame(t), ctrl2.frame(t))
    # Must differ from identity sequence on at least one frame.
    assert any(not np.array_equal(ctrl1.frame(t), stack[t]) for t in range(6))

    # Compare hold vs scripted expert vs shuffled-control baseline on held-out seeds.
    split = SplitManifest.create(total=10, seed=7, validation_ratio=0.2, held_out_ratio=0.3)
    held_out_seeds = [100 + i for i in split.held_out]

    def run_policy(seed: int, kind: str) -> EpisodeOutcome:
        with Planar2DOFEnv(num_envs=1, seed=seed) as sim:
            q = sim.reset(seed=seed)
            total_r = 0.0
            passed = False
            for _ in range(sim.task.horizon):
                action = q if kind == "hold" else sim.task.expert(q, sim.goals)
                q, r, _, _, info = sim.step(action)
                total_r += float(r[0])
                if bool(info["success"][0]):
                    passed = True
                    break
            return EpisodeOutcome(episode_id=seed, success=passed, reward=total_r)

    report = evaluate_controllers(
        "planar2dof-heldout",
        held_out_seeds,
        {
            "hold_baseline": lambda s: run_policy(s, "hold"),
            "scripted_expert": lambda s: run_policy(s, "expert"),
        },
        split_digest=split.digest,
    )
    saved = report.save(tmp_path / "report.json")
    assert saved.is_file()
    md = report.summary_markdown()
    assert "scripted_expert" in md and "hold_baseline" in md
    by_name = {c.name: c for c in report.conditions}
    assert by_name["scripted_expert"].passed == len(held_out_seeds)
    assert by_name["hold_baseline"].passed == 0
    assert len(by_name["hold_baseline"].failures) == len(held_out_seeds)
