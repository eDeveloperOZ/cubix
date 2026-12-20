"""Write small, local LeRobotDataset v3.0 recordings without a training stack."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

SHARD = "chunk-000/file-000.parquet"
TASK = "Pick up the cube and place it in the bowl."


def stats(columns):
    result = {}
    for name, values in columns.items():
        a = values.astype(np.float64).reshape(len(values), -1)
        result[name] = {
            key: getattr(a, key)(axis=0).tolist()
            for key in ("min", "max", "mean", "std")
        }
        result[name]["count"] = [len(values)]
    return result


def export(
    dataset, task, q, actions, position, success, *, video=None, goal=None, camera=None
):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    if dataset.exists():
        raise FileExistsError(dataset)
    t, n, j = actions.shape
    instruction = task.get("instruction", TASK)
    if goal is not None:
        if goal.shape != (n, j) or not np.isfinite(goal).all():
            raise ValueError("Expected one finite goal per episode")
    elif (
        position is None
        or position.shape != (t + 1, n, len(task.get("objects", ("cube", "bowl"))), 3)
        or not np.isfinite(position).all()
    ):
        raise ValueError("Invalid object states")
    if (
        not t
        or not n
        or len(success) != n
        or j != len(task["joints"])
        or q.shape != (t + 1, n, j)
        or not all(np.isfinite(x).all() for x in (q, actions))
    ):
        raise ValueError("Invalid episode arrays")

    def episodes(a):
        return a.swapaxes(0, 1).reshape(t * n, -1).astype("float32")

    frames = np.tile(np.arange(t, dtype="int64"), n)
    done = frames == t - 1
    columns = {
        "observation.state": episodes(q[:-1]),
        "action": episodes(actions),
        "timestamp": (frames / task["fps"]).astype("float32"),
        "frame_index": frames,
        "episode_index": np.repeat(np.arange(n, dtype="int64"), t),
        "index": np.arange(n * t, dtype="int64"),
        "task_index": np.zeros(n * t, dtype="int64"),
        "next.done": done,
        "next.success": done & np.repeat(np.asarray(success, dtype=bool), t),
    }
    names = {
        "observation.state": task["joints"],
        "action": task["joints"],
        "observation.environment_state": [
            f"{body}.{axis}"
            for body in task.get("objects", ("cube", "bowl"))
            for axis in "xyz"
        ],
    }
    if goal is None:
        columns["observation.environment_state"] = episodes(position[:-1])
    else:
        columns["observation.goal"] = np.repeat(goal.astype("float32"), t, axis=0)
        names["observation.goal"] = task["joints"]
    features = {
        k: dict(dtype=str(a.dtype), shape=list(a.shape[1:]) or [1], names=names.get(k))
        for k, a in columns.items()
    }
    info = dict(
        codebase_version="v3.0",
        robot_type=task.get("robot_type", "so101"),
        fps=task["fps"],
        total_frames=n * t,
        total_episodes=n,
        total_tasks=1,
        chunks_size=1000,
        data_files_size_in_mb=100,
        video_files_size_in_mb=200,
        splits={"train": f"0:{n}"},
        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        video_path=None,
        features=features,
    )
    rows = []
    for i in range(n):
        start, end = i * t, (i + 1) * t
        row = {
            "episode_index": i,
            "tasks": [instruction],
            "length": t,
            "dataset_from_index": start,
            "dataset_to_index": end,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for k, summary in stats({k: a[start:end] for k, a in columns.items()}).items():
            for key, value in summary.items():
                row[f"stats/{k}/{key}"] = value
        rows.append(row)

    dataset.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dataset.parent) as tmp:
        root = Path(tmp) / "recording"
        data = root / "data" / SHARD
        meta = root / "meta"
        episodes_path = meta / "episodes" / SHARD
        data.parent.mkdir(parents=True)
        episodes_path.parent.mkdir(parents=True)
        table = pa.table(
            {
                k: pa.FixedSizeListArray.from_arrays(a.ravel(), a.shape[1])
                if a.ndim == 2
                else pa.array(a)
                for k, a in columns.items()
            }
        )
        summary = stats(columns)
        if video is not None:
            from .video import attach

            attach(
                root,
                video,
                info,
                rows,
                summary,
                camera or ("wrist" if goal is None else "scene"),
            )
        pq.write_table(table, data)
        pq.write_table(pa.Table.from_pylist(rows), episodes_path)
        pd.DataFrame({"task_index": [0]}, index=[instruction]).to_parquet(
            meta / "tasks.parquet", engine="pyarrow"
        )
        for name, obj in [("info", info), ("stats", summary)]:
            (meta / f"{name}.json").write_text(
                json.dumps(obj, indent=2, allow_nan=False) + "\n"
            )
        (root / "README.md").write_text("""---
tags: [robotics, lerobot, cubix]
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*/*.parquet
---

# Cubix · Simulated robot episodes

Recorded in Steel Metal. Each row pairs the pre-step joint
angles with absolute joint position targets (radians). Joint goals use radians. Tabletop
environment values, when present, are object and destination XYZ in metres. The terminal row marks task success or
failure. Check meta/info.json for available camera streams. Inspect the episodes and set licensing before sharing.
""")
        root.rename(dataset)
    return dataset


def export_run(folder, run, output):
    from .tabletop import source_id

    if json.loads((run / "replay.json").read_text()).get("source_id") != source_id(
        folder
    ):
        raise ValueError(
            "Run the tabletop experiment again for this scene before export"
        )
    task = json.loads((folder / "task.json").read_text())
    scores = json.loads((run / "results.json").read_text())["expert"]
    with np.load(run / "expert.npz", allow_pickle=False) as d:
        export(
            output,
            task,
            d["q"],
            d["action"],
            d["position"],
            [s["success"] for s in scores],
        )
    print(output)


def export_episodes(
    dataset: Path,
    task: dict,
    episodes: list[dict],
    *,
    splits: dict[str, str] | None = None,
) -> Path:
    """Export variable-length episodes into one LeRobotDataset v3.0 folder with explicit splits."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    dataset = Path(dataset)
    if dataset.exists():
        raise FileExistsError(dataset)
    if not episodes:
        raise ValueError("Expected at least one episode")

    joints = list(task["joints"])
    fps = float(task["fps"])
    instruction = task.get("instruction", TASK)

    states_all = []
    actions_all = []
    goals_all = []
    timestamps_all = []
    frame_indices_all = []
    ep_indices_all = []
    done_all = []
    success_all = []
    has_goals = all("goal" in ep and ep["goal"] is not None for ep in episodes)

    lengths = []
    for ep_idx, ep in enumerate(episodes):
        q = np.asarray(ep["q"], dtype=np.float32)
        a = np.asarray(ep["action"], dtype=np.float32)
        if q.ndim != 2 or a.ndim != 2 or a.shape[1] != len(joints) or q.shape != (a.shape[0] + 1, len(joints)):
            raise ValueError(f"Invalid shapes in episode {ep_idx}")
        if not np.isfinite(q).all() or not np.isfinite(a).all() or a.shape[0] == 0:
            raise ValueError(f"Empty or non-finite episode {ep_idx}")
        t = a.shape[0]
        lengths.append(t)
        states_all.append(q[:-1])
        actions_all.append(a)
        if has_goals:
            g = np.asarray(ep["goal"], dtype=np.float32).reshape(len(joints))
            if not np.isfinite(g).all():
                raise ValueError(f"Non-finite goal in episode {ep_idx}")
            goals_all.append(np.repeat(g[None, :], t, axis=0))
        frames = np.arange(t, dtype=np.int64)
        frame_indices_all.append(frames)
        timestamps_all.append((frames / fps).astype(np.float32))
        ep_indices_all.append(np.full(t, ep_idx, dtype=np.int64))
        done = frames == (t - 1)
        done_all.append(done)
        success_all.append(done & bool(ep.get("success", False)))

    total_frames = int(sum(lengths))
    columns: dict[str, np.ndarray] = {
        "observation.state": np.concatenate(states_all, axis=0),
        "action": np.concatenate(actions_all, axis=0),
        "timestamp": np.concatenate(timestamps_all, axis=0),
        "frame_index": np.concatenate(frame_indices_all, axis=0),
        "episode_index": np.concatenate(ep_indices_all, axis=0),
        "index": np.arange(total_frames, dtype=np.int64),
        "task_index": np.zeros(total_frames, dtype=np.int64),
        "next.done": np.concatenate(done_all, axis=0),
        "next.success": np.concatenate(success_all, axis=0),
    }
    names: dict[str, list[str]] = {
        "observation.state": joints,
        "action": joints,
    }
    if has_goals:
        columns["observation.goal"] = np.concatenate(goals_all, axis=0)
        names["observation.goal"] = joints

    features = {
        k: {"dtype": str(a.dtype), "shape": list(a.shape[1:]) or [1], "names": names.get(k)}
        for k, a in columns.items()
    }
    info = {
        "codebase_version": "v3.0",
        "robot_type": task.get("robot_type", "cubix"),
        "fps": int(round(fps)),
        "total_frames": total_frames,
        "total_episodes": len(episodes),
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "splits": dict(splits) if splits is not None else {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "features": features,
    }

    rows = []
    cursor = 0
    for i, t in enumerate(lengths):
        start, end = cursor, cursor + t
        cursor = end
        row = {
            "episode_index": i,
            "tasks": [instruction],
            "length": t,
            "dataset_from_index": start,
            "dataset_to_index": end,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for k, summary in stats({k: a[start:end] for k, a in columns.items()}).items():
            for key, value in summary.items():
                row[f"stats/{k}/{key}"] = value
        rows.append(row)

    dataset.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dataset.parent) as tmp:
        root = Path(tmp) / "recording"
        data = root / "data" / SHARD
        meta = root / "meta"
        episodes_path = meta / "episodes" / SHARD
        data.parent.mkdir(parents=True)
        episodes_path.parent.mkdir(parents=True)
        table = pa.table(
            {
                k: pa.FixedSizeListArray.from_arrays(a.ravel(), a.shape[1]) if a.ndim == 2 else pa.array(a)
                for k, a in columns.items()
            }
        )
        summary = stats(columns)
        pq.write_table(table, data)
        pq.write_table(pa.Table.from_pylist(rows), episodes_path)
        pd.DataFrame({"task_index": [0]}, index=[instruction]).to_parquet(
            meta / "tasks.parquet", engine="pyarrow"
        )
        for name, obj in [("info", info), ("stats", summary)]:
            (meta / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        (root / "README.md").write_text(
            "# Cubix · Multi-episode LeRobotDataset v3.0\n\n"
            "Exported locally by Cubix. Inspect `meta/info.json` for splits, units and features.\n"
        )
        root.rename(dataset)
    return dataset
