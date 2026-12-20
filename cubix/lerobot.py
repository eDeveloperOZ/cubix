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


def list_episodes(root: Path) -> list[int]:
    """List sorted episode indices available in a local LeRobotDataset v3.0 folder."""
    import pyarrow.dataset as ds

    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        raise ValueError("Expected LeRobotDataset v3.0")
    dataset = ds.dataset(root / "data", format="parquet")
    col = dataset.to_table(columns=["episode_index"])["episode_index"].to_numpy()
    return sorted({int(x) for x in col.tolist()})


def read_dataset(root: Path, episodes: list[int] | None = None) -> list[dict]:
    """Read multiple episodes from a local LeRobotDataset v3.0 folder."""
    ids = list_episodes(root) if episodes is None else list(episodes)
    return [read_episode(root, ep) for ep in ids]


def trim_episode(episode: dict, start: int, end: int | None = None) -> dict:
    """Slice an episode to `[start, end)` and rebase frame indices and timestamps."""
    length = len(episode["state"])
    stop = length if end is None else int(end)
    begin = int(start)
    if begin < 0 or stop > length or begin >= stop:
        raise ValueError(f"Invalid trim range [{begin}, {stop}) for episode length {length}")
    stamps = np.asarray(episode["timestamp"][begin:stop], dtype=np.float64)
    rebased = (stamps - stamps[0]).astype(np.float32)
    trimmed = dict(episode)
    trimmed["state"] = np.asarray(episode["state"][begin:stop], dtype=np.float32).copy()
    trimmed["action"] = np.asarray(episode["action"][begin:stop], dtype=np.float32).copy()
    trimmed["frame_index"] = np.arange(stop - begin, dtype=np.int64)
    trimmed["timestamp"] = rebased
    return trimmed


def filter_episodes(
    episodes: list[dict],
    *,
    min_frames: int = 1,
    max_frames: int | None = None,
    fps: float | None = None,
    fps_tolerance: float = 0.5,
) -> list[dict]:
    """Filter episodes by length and sampling rate without mutating source entries."""
    kept = []
    for ep in episodes:
        n = len(ep["state"])
        if n < min_frames:
            continue
        if max_frames is not None and n > max_frames:
            continue
        if fps is not None and abs(float(ep["fps"]) - fps) > fps_tolerance:
            continue
        kept.append(ep)
    return kept


def merge_datasets(roots: list[Path], output: Path, *, instruction: str | None = None) -> Path:
    """Merge compatible local LeRobotDataset v3.0 folders into a single new dataset."""
    from .recording import export_episodes

    if not roots:
        raise ValueError("Provide at least one source dataset")
    first_info = json.loads((Path(roots[0]) / "meta/info.json").read_text())
    if first_info.get("codebase_version") != "v3.0":
        raise ValueError("Expected LeRobotDataset v3.0")
    fps = float(first_info["fps"])
    state_spec = first_info["features"]["observation.state"]
    joints = state_spec.get("names")
    if isinstance(joints, dict):
        joints = [name for group in joints.values() for name in group]
    if not joints:
        joints = [f"j{i}" for i in range(int(state_spec["shape"][0]))]

    merged: list[dict] = []
    for root in roots:
        root = Path(root)
        info = json.loads((root / "meta/info.json").read_text())
        if abs(float(info["fps"]) - fps) > 1e-4:
            raise ValueError("Cannot merge datasets with different fps")
        if info["features"]["observation.state"]["shape"] != state_spec["shape"]:
            raise ValueError("Cannot merge datasets with different state dimensions")
        for ep in read_dataset(root):
            q = ep["state"]
            a = ep["action"]
            # Reconstruct q_{t+1} tail pad from final action so export_episodes gets (T+1, J).
            q_full = np.concatenate([q, a[-1:]], axis=0)
            merged.append(
                {
                    "q": q_full,
                    "action": a,
                    "goal": a[-1],
                    "success": True,
                }
            )
    task = {
        "instruction": instruction or "Merged Cubix dataset",
        "joints": list(joints),
        "fps": int(round(fps)),
        "robot_type": first_info.get("robot_type", "cubix"),
    }
    return export_episodes(Path(output), task, merged)
