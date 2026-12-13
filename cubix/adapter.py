"""Optional one-shot file converters and calibrated planner for native Studio."""

import json
from pathlib import Path
import sys
import numpy as np


def plan(project, model):
    from .placement import Placement, layouts
    from .kinematics import build
    from .tabletop import interpolate

    doc = json.loads((project / "cubix-task.json").read_text())
    spec = Placement(project, doc["task"], doc["joints"], model)
    request = json.load(sys.stdin)
    bias = request["bias"]
    points, shifts = layouts(
        spec.entities, spec.goal, len(bias), request["iteration"], request["vary"]
    )
    paths = []
    for xy, offset in zip(points, bias):
        keys = build(
            model, xy[:2] / 1000, (xy[2:] + offset) / 1000, release_z=spec.release_z
        )["keyframes"]
        paths.append(
            interpolate(
                [k["time"] for k in keys], np.array([k["joints"] for k in keys]), 30
            )
        )
    return dict(
        plan=np.stack(paths, axis=1).tolist(),
        shifts=shifts.tolist(),
        xy=points.tolist(),
    )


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
    if operation == "plan":
        print(json.dumps(plan(*map(Path, paths)), allow_nan=False))
    elif operation == "tabletop":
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
