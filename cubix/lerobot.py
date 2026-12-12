"""Read one numeric LeRobotDataset v3 episode without importing LeRobot or Torch."""

import json
from pathlib import Path

import numpy as np


def read_episode(root: Path, episode: int):
    import pyarrow.dataset as ds

    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0" or episode < 0:
        raise ValueError("Expected LeRobotDataset v3.0 and a nonnegative episode")
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate")
    fields = ("observation.state", "action")
    dataset = ds.dataset(root / "data", format="parquet")
    rows = dataset.to_table(
        columns=["frame_index", "timestamp", *fields],
        filter=ds.field("episode_index") == episode,
    ).sort_by("frame_index")
    if not rows.num_rows:
        raise ValueError("Episode not found")
    frames = rows["frame_index"].to_numpy()
    if not np.array_equal(frames, np.arange(rows.num_rows)):
        raise ValueError("Missing or duplicate frames")
    stamps = rows["timestamp"].to_numpy()
    if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError("Expected increasing finite timestamps")
    result = dict(frame_index=frames, timestamp=stamps, fps=fps, episode_index=episode)
    for field, key in zip(fields, ("state", "action")):
        spec = info["features"][field]
        array = np.asarray(rows[field].to_pylist(), dtype=np.float32)
        if (
            array.ndim != 2
            or list(array.shape[1:]) != spec["shape"]
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid numeric vector for {field}")
        names = spec.get("names") or []
        if isinstance(names, dict):
            # PushT groups feature names under "motors". Keep group order as stored.
            if not all(isinstance(group, list) for group in names.values()):
                raise ValueError(f"Invalid feature group for {field}")
            names = [name for group in names.values() for name in group]
        if not isinstance(names, list):
            raise ValueError(f"Invalid feature names for {field}")
        if names and (
            len(names) != array.shape[1] or not all(isinstance(n, str) for n in names)
        ):
            raise ValueError(f"Invalid feature names for {field}")
        result[key] = array
        result[key + "_names"] = np.asarray(names, dtype=str)
    # Preserve original feature metadata. Action semantics and units vary by robot.
    result["info_json"] = json.dumps(info, ensure_ascii=False)
    return result
