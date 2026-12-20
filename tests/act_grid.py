"""Prepare and independently score the frozen SO-101 wrist ACT grid."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np

from cubix.act import PortableACTPolicy, load_safetensors_portable as read
from cubix.placement import assess

ANCHORS = ((215, -46), (209, -46))
CONTROLS = ("expert", "open215", "open209", "demoRGB", "teacher")


def plan():
    trials = []

    def add(x, y, mode="live", repeat=1):
        trials.append(dict(x=x, y=y, mode=mode, repeatID=repeat, name=f"{mode}_{x}_{y}_{repeat}"))

    for point in ANCHORS:
        add(*point)
    positions = [(x, y) for x in range(207, 224, 2) for y in range(-54, -37, 4)
                 if (x, y) not in ANCHORS]
    random.Random(4215).shuffle(positions)
    for i, point in enumerate(positions):
        add(*point)
        if i == 20:
            for anchor in reversed(ANCHORS):
                add(*anchor, repeat=2)
    for anchor in ANCHORS:
        add(*anchor, repeat=3)
    for mode in CONTROLS:
        for anchor in ANCHORS:
            add(*anchor, mode=mode)
    return trials


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(source):
    files = list(source.glob("Scenes/*/experiments/*/ACT.safetensors"))
    if len(files) != 1:
        raise ValueError("Expected the Transfer project from authoring.sh visualPlacement")
    return files[0]


def validate_trace(data):
    for key, shape in {"q": (249, 1, 6), "action": (248, 1, 6), "samples": (249, 1, 9),
                       "success": (1,), "reward": (1,)}.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid placement trace: {key}")
    success, reward = assess(data["samples"], 15)
    np.testing.assert_array_equal(data["success"], success)
    np.testing.assert_allclose(data["reward"], reward, atol=1e-5, rtol=0)
    return bool(success[0])


def prepare(run, source):
    if run.resolve().is_relative_to(source.resolve()) or any(run.iterdir()):
        raise ValueError("Use an empty output directory outside the source project")
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Expected a self-contained project without symbolic links")
    model = checkpoint(source)
    demos = list(model.parent.glob("demo-*.safetensors"))
    if len(demos) != 1:
        raise ValueError("Expected one successful demonstration")
    demo, info = read(demos[0])
    _, meta = read(model)
    if not validate_trace(demo) or demo["rgb"].shape != (248, 1728) or not np.isfinite(demo["rgb"]).all():
        raise ValueError("Invalid wrist demonstration")
    if not info["camera"].startswith("wrist_") or any(
        info[k] != meta[k] for k in ("camera", "task", "scene", "joints", "fps")
    ):
        raise ValueError("Mismatched checkpoint and demonstration")
    np.testing.assert_allclose(demo["samples"][0, 0, :2] * 1000, ANCHORS[0], atol=0.001, rtol=0)
    PortableACTPolicy(model, joints=6)
    expected = digest(model)
    shutil.copytree(source, run / "Transfer")
    shutil.copyfile(demos[0], run / "demo.safetensors")
    (run / "weights.sha256").write_text(expected + "\n")
    (run / "plan.json").write_text(json.dumps(plan(), indent=2) + "\n")
    print("Frozen ACT SHA-256", expected)


def verify_inputs(run, source=None):
    expected = (run / "weights.sha256").read_text().strip()
    model = checkpoint(run / "Transfer")
    for path in [model] if source is None else [model, checkpoint(source)]:
        if digest(path) != expected:
            raise ValueError("Frozen ACT checkpoint changed")
        demo, = path.parent.glob("demo-*.safetensors")
        if digest(demo) != digest(run / "demo.safetensors"):
            raise ValueError("Demonstration changed")
    if json.loads((run / "plan.json").read_text()) != plan():
        raise ValueError("Unexpected trial plan")
    for trial in plan():
        stem = run / trial["name"]
        if not stem.with_suffix(".safetensors").is_file():
            raise ValueError(f"Missing trial {stem.name}")
    return model


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def closure(data):
    jaw = data["q"][:, 0, -1]
    return first((np.arange(len(jaw)) > np.argmax(jaw[:45])) & (jaw < 0.4))


def report(run, source=None):
    from cubix.kinematics import MID, pose

    model = verify_inputs(run, source)
    policy = PortableACTPolicy(model, joints=6)
    demo, info = read(run / "demo.safetensors")

    def predict(data, images):
        if images.shape != (248, 1728) or not np.isfinite(images).all():
            raise ValueError("Invalid RGB inputs")
        policy.reset()
        return np.stack([policy(q, image) for q, image in zip(data["q"][:-1, 0], images, strict=True)])

    tapes = {"teacher": predict(demo, demo["rgb"]), "expert": demo["action"][:, 0]}
    rows, pinch = [], []
    scene = Path(__file__).resolve().parents[1] / "examples/tabletop/scene.xml"
    for trial in plan():
        name, mode = trial["name"], trial["mode"]
        xy = trial["x"], trial["y"]
        data, meta = read(run / f"{name}.safetensors")
        if any(meta[k] != info[k] for k in ("scene", "task", "joints", "fps")):
            raise ValueError(f"Wrong evaluation fixture for {name}")
        success = validate_trace(data)
        s = data["samples"][:, 0]
        np.testing.assert_allclose(s[0, :2] * 1000, xy, atol=0.001, rtol=0)
        np.testing.assert_allclose(s[0, 2:], demo["samples"][0, 0, 2:], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(data["q"][0], demo["q"][0])
        actions = data["action"][:, 0]
        reference = None
        if mode == "live":
            if trial["repeatID"] == 1:
                position, rotation = pose(scene, data["q"][50, 0])
                pinch.append((position + rotation.apply(MID))[:2] * 1000)
                if xy in ANCHORS:
                    tapes[f"open{xy[0]}"] = actions
            if xy in ANCHORS:
                reference = predict(data, read(run / f"{name}.inputs")[0]["rgb"])
        elif mode == "demoRGB":
            reference = predict(data, demo["rgb"])
        else:
            reference = tapes[mode]
        if reference is not None:
            np.testing.assert_allclose(actions, reference, atol=2e-5, rtol=0, err_msg=name)

        contact = s[:, 6] == 1
        rise = s[:, 2] - s[0, 2]
        lifted = contact & (rise > 0.020)
        rows.append(dict(
            **trial, new_position=int(xy not in ANCHORS), success=int(success),
            reward=float(data["reward"][0]), bilateral_frames=int(contact.sum()),
            first_bilateral=first(contact), first_lift=first(lifted), lifted=int(lifted.any()),
            closure_frame=closure(data), cube_dx60_mm=round(float(s[60, 0] - s[0, 0]) * 1000, 3),
            peak_mm=round(float(rise.max()) * 1000, 3),
            final_xy_mm=round(float(np.linalg.norm(s[-1, :2] - s[-1, 3:5])) * 1000, 3),
        ))

    with (run / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    new = [r for r in rows if r["new_position"]]
    print("Verified", len(rows), "trials. New positions", len(new),
          "bilateral", sum(r["bilateral_frames"] > 0 for r in new),
          "lifted", sum(r["lifted"] for r in new), "placed", sum(r["success"] for r in new))
    print("Pinch XY range at frame 50 (mm)", np.ptp(pinch, axis=0), "demo closure", closure(demo))
    for r in rows:
        if not r["new_position"]:
            print(r["name"], "placed", r["success"], "closure", r["closure_frame"],
                  "peak mm", r["peak_mm"], "final XY mm", r["final_xy_mm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "report"))
    parser.add_argument("run", type=Path)
    parser.add_argument("source", type=Path, nargs="?")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.source is None:
            parser.error("prepare requires the Transfer project directory")
        prepare(args.run, args.source)
    else:
        report(args.run, args.source)
