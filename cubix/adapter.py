"""Optional one-shot file converters for native Studio."""

import json
from pathlib import Path
import sys
import numpy as np


def convert(file):
    from .recording import export
    import mlx.core as mx

    weights, meta = mx.load(str(file), return_metadata=True)
    data = {key: np.array(a) for key, a in weights.items()}
    if "success" in data:
        data["success"] = data["success"].astype(bool)
    if file.name.startswith("demo-"):
        doc = json.loads((file.parent / "task.json").read_text())
        task = doc["task"]
        position = None
        names = ["object", "destination"]
        if task.get("objects"):
            names = [item["id"] for item in task["objects"]]
            position = data["samples"][..., :3]
        elif task.get("placement"):
            position = data["samples"][..., :6].reshape(len(data["q"]), 1, 2, 3)
        spec = dict(
            instruction=task["instruction"],
            joints=doc["joints"],
            fps=int(meta["fps"]),
            robot_type="steel_editor",
            objects=names,
        )
        camera = meta.get("camera", "scene")
        if "rgb" in data:
            data["camera"] = camera
        data["manual"] = meta["manual"] == "true"
        export(
            file.parent / "datasets" / file.stem[5:],
            spec,
            data["q"],
            data["action"],
            position,
            data["success"],
            goal=data.get("goal"),
            camera=camera,
            video=file.with_suffix(".mp4") if "rgb" in data else None,
        )
    np.savez_compressed(file.with_suffix(".npz"), **data)


def main(operation, *paths):
    if operation == "tabletop":
        from .recording import export

        folder, dest, video = paths
        data = json.load(sys.stdin)
        root = Path(dest)
        result = json.loads((root.parent.parent / "latest.json").read_text())
        export(
            root,
            json.loads((Path(folder) / "task.json").read_text()),
            np.array(data["q"], dtype="f")[:, None],
            np.array(data["action"], dtype="f")[:, None],
            np.array(data["position"], dtype="f")[:, None],
            [result["success"]],
            video=Path(video) if video else None,
        )
        result["script_index"] = data["demo"] if result["model"] == "Demo" else None
        (root / "meta/cubix.json").write_text(json.dumps(result))
    elif operation == "convert":
        convert(Path(paths[0]))
    elif operation == "episode":
        # Older projects may have only a NumPy archive. Inspect it read-only.
        with np.load(paths[0], allow_pickle=False) as d:
            print(json.dumps({
                "frames": len(d["action"]) if "action" in d else None,
                "camera": str(d["camera"].item()) if "camera" in d else None,
                "manual": bool(d["manual"].item()) if "manual" in d else None,
                "passed": bool(d["success"].item()) if "success" in d else None,
            }))
    elif operation == "import":
        import mlx.core as mx

        with np.load(paths[0], allow_pickle=False) as d:
            meta = {"camera": d["camera"].item()} if "camera" in d else {}
            keys = ["q", "action", "goal", "rgb", "success"]
            mx.save_safetensors(
                paths[1],
                {k: mx.array(d[k].astype("f")) for k in keys if k in d},
                metadata=meta,
            )
    else:
        raise ValueError("Unknown adapter operation")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception as exc:
        print(exc)
        sys.exit(1)
