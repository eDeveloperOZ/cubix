"""Independent CPU audit after the headless Swift process exits. No training."""

import json
from pathlib import Path
import sys

import av
import numpy as np


def pixels(path):
    with av.open(str(path)) as stream:
        rgb = next(stream.decode(video=0)).to_ndarray(format="rgb24")
    assert rgb.shape == (360, 640, 3)
    return rgb


def cube(rgb):
    # Diagnostic red mask for this preset only. No simulated coordinates.
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    y, x = np.where((r > 95) & (r > 2 * g) & (r > 2 * b))
    return len(x), np.array([x.mean(), y.mean()]) if len(x) else None


def audit(path, layout, mode):
    episode = json.loads((path / "episode.json").read_text())
    observations = json.loads((path / "observations.json").read_text())
    frames = episode["frames"]
    assert episode["label"] == layout["id"] + "/" + mode
    assert len(frames) == len(observations) == 61
    assert episode["substeps"] == 16 and episode["iterations"] == 48
    assert episode["camera"]["id"] == "fixed_table"
    assert episode["calibration"] == "pending"
    commands = np.asarray(episode["actions_rad"], dtype=np.float32)
    expected = np.tile(np.asarray(layout["reset"], dtype=np.float32), (60, 1))
    if mode == "pulse":
        expected[10:30, 0] += np.float32(0.03)
    if mode == "motion":
        expected = np.asarray(layout["commands"], dtype=np.float32)
    assert commands.shape == (60, 6)
    np.testing.assert_array_equal(commands, expected)
    counts = []
    for k, (row, frame) in enumerate(zip(observations, frames, strict=True)):
        assert set(row) == {"frame", "time_s", "image", "q_rad", "grid"}
        assert row["frame"] == frame["frame"] == k
        assert row["time_s"] == frame["time_s"]
        assert abs(frame["time_s"] - k / 30) < 1e-5
        assert row["q_rad"] == frame["q_rad"] and len(row["q_rad"]) == 6
        assert frame["gripper_rad"] == row["q_rad"][5]
        assert isinstance(frame["robot_cube_contact"], bool)
        assert row["image"] == f"{k:03d}.png"
        rgb = pixels(path / row["image"])
        # Reconstruct all pooled cells from the lossless RGB independently.
        sums = rgb.reshape(18, 20, 32, 20, 3).sum(axis=(1, 3), dtype=np.int32)
        grid = sums.astype(np.float32) / np.float32(400) / np.float32(255)
        np.testing.assert_array_equal(grid.ravel(), np.asarray(row["grid"], np.float32))
        count, center = cube(rgb)
        counts.append(count)
        if k == 0:
            assert center is not None
            start_center = center
    print(episode["label"], "red pixels reset/min/end", counts[0], min(counts), counts[-1],
          "center", start_center.round(2))
    return frames[0], episode["camera"], start_center


def check(plan, root):
    layouts = json.loads(plan.read_text())
    assert len(layouts) == 2
    samples = []
    for i, layout in enumerate(layouts):
        for mode in ("hold", "pulse", "motion"):
            frame, camera, center = audit(root / f"{mode}-{i}", layout, mode)
            if mode == "hold":
                samples.append((frame, camera, center))
            else:
                assert (frame, camera) == samples[i][:2]
                assert np.linalg.norm(center - samples[i][2]) < 1
    a, b = samples
    assert a[1] == b[1] and a[0]["q_rad"] == b[0]["q_rad"]
    assert a[0]["cube_mm"] != b[0]["cube_mm"]
    displacement = np.linalg.norm(a[2] - b[2])
    assert displacement > 1
    print(f"366 aligned frames, reset centroid displacement {displacement:.2f} pixels")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
