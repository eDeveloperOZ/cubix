"""An initial-position-conditioned SO-101 trajectory and its contact-based evaluation."""

import hashlib
import json
import math
from pathlib import Path
import numpy as np


def interpolate(times, points, fps):
    times = np.asarray(times)
    if times[0] != 0 or not np.all(np.diff(times) > 0) or len(points) != len(times):
        raise ValueError("Expected increasing keyframes starting at zero")
    ticks = np.arange(math.ceil(times[-1] * fps)) / fps
    i = np.searchsorted(times, ticks, side="right") - 1
    u = ((ticks - times[i]) / (times[i + 1] - times[i]))[:, None]
    return (points[i] + (points[i + 1] - points[i]) * u * u * (3 - 2 * u)).astype("f")


def fit(offsets, actions, output):
    """Least-squares imitation per tick, with orthogonal quadratic features on a symmetric grid."""
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("A Metal GPU is required")
    mx.set_default_device(mx.gpu)
    if sorted(offsets) != sorted(-o for o in offsets) or len(set(offsets)) < 3:
        raise ValueError("Expected a symmetric grid with at least three positions")
    scale = max(offsets)
    x = mx.array(offsets, dtype=mx.float32) / scale
    square_mean = mx.mean(x * x)
    basis = mx.stack([mx.ones_like(x), x, x * x - square_mean], axis=1)
    y = mx.array(actions)
    if y.shape[1] != len(offsets) or not mx.isfinite(y).all().item():
        raise ValueError("Invalid demonstration batch")
    flat = y.transpose(1, 0, 2).reshape(len(offsets), -1)
    weights = (basis.T @ flat) / mx.sum(basis * basis, axis=0)[:, None]
    mx.save_safetensors(
        str(output),
        dict(
            weights=weights.reshape(3, y.shape[0], y.shape[2]),
            scale=mx.array([scale], dtype=mx.float32),
            square_mean=square_mean.reshape(1),
        ),
    )


def predict(path, offsets):
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("A Metal GPU is required")
    mx.set_default_device(mx.gpu)
    model = mx.load(str(path))
    x = mx.array(offsets, dtype=mx.float32) / model["scale"]
    if mx.max(mx.abs(x)).item() > 1:
        raise ValueError("Position outside training range")
    basis = mx.stack([mx.ones_like(x), x, x * x - model["square_mean"]], axis=1)
    return np.array(basis @ model["weights"].transpose(1, 0, 2))


def consecutive(mask):
    run = best = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def assess(task, cube, bowl, contacts, release):
    """Positions include the initial sample. Each contact row describes one completed frame."""
    fps = task["fps"]
    height = cube[1:, 2] - cube[0, 2]
    relative = cube[1:] - bowl[1:]
    horizontal = np.linalg.norm(relative[:, :2], axis=1)
    left, right, ground, rim, bowl_ground = contacts.T
    held = left & right & ~ground & ~rim
    continuous = consecutive((height >= task["lift_m"]) & held)
    above = bool(
        held[release] and horizontal[release] < 0.023 and relative[release, 2] > 0.044
    )
    stable = (
        (horizontal < 0.023)
        & (np.abs(relative[:, 2] - 0.020) < 0.007)
        & rim
        & bowl_ground
        & ~(left | right | ground)
    )
    tail = math.ceil(fps * task["settle_s"])
    settled = bool(
        len(stable) >= tail and stable[-tail:].all() and release < len(stable) - tail
    )
    return dict(
        peak_mm=round(float(height.max()) * 1000, 2),
        bilateral_frames=continuous,
        above_bowl_at_release=above,
        settled=settled,
        success=bool(
            continuous >= math.ceil(fps * task["hold_s"]) and above and settled
        ),
    )


def object_indices(links):
    # The MJCF names both the fixed body and the moving jaw's joint "gripper".
    # Steel's joint-first lookup would count the moving finger twice.
    indices = []
    for name in ("cube", "bowl", "gripper", "moving_jaw_so101_v1"):
        matches = [link.index for link in links if link.name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one body named {name}")
        indices.append(matches[0])
    if len(set(indices)) != 4:
        raise ValueError("Each contact body must have a distinct index")
    return indices


def simulate(scene, task, offsets, actions, *, placements=None):
    """Each world has a distinct initial cube position. The controller never writes cube poses after reset."""
    import steel_metal as sm

    n = len(offsets)
    if actions.shape[1:] != (n, len(task["joints"])) or not np.isfinite(actions).all():
        raise ValueError("Expected finite time x worlds x joint targets")
    with sm.Sim(
        sm.load(scene),
        n,
        dt=1 / (task["fps"] * task["substeps"]),
        substeps=task["substeps"],
        iterations=task["iterations"],
        contacts="pipeline",
        observables="contact_f",
        preset="scene",
        max_rows_per_world=256,
        max_contact_pairs_per_world=96,
    ) as sim:
        cube, bowl, left, right = object_indices(sim.links)
        layouts = [sim.joint(k).layout for k in task["joints"]]
        coords = [j.coords.start for j in layouts]
        dofs = [j.dofs.start for j in layouts]
        bounds = np.array([j.limits for j in layouts]).T
        if (actions < bounds[0]).any() or (actions > bounds[1]).any():
            raise ValueError("Target outside joint limits")
        q = sim.joint_q.numpy().copy()
        original = sim.body_position.numpy()[:, [cube, bowl], :2].copy()
        desired = original.copy()
        if placements is None:
            desired[:, 0, 1] += np.asarray(offsets) * 0.001
            delta = desired - original
        else:
            positions_mm = np.asarray(placements, dtype="f").reshape(n, 2, 2)
            desired = positions_mm / 1000
            # Match Studio's integer millimetre reset before conversion to metres.
            origin_mm = np.rint(original * 1000)
            if not np.allclose(original, origin_mm / 1000, rtol=0, atol=1e-7):
                raise ValueError("Expected tabletop origins in whole millimetres")
            delta = (positions_mm - origin_mm) / 1000
        for index, name in enumerate(("cube_free", "bowl_free")):
            start = sim.coord_slice(name).start
            q[:, start : start + 2] += delta[:, index]
        sim.set_state(q)
        sim.reset()
        xyz = sim.body_position.numpy()
        if not np.allclose(xyz[:, [cube, bowl], :2], desired, atol=1e-6):
            raise ValueError(
                "Object reset positions differ from the requested placements"
            )
        links = xyz.shape[1]
        qs = [sim.joint_q.numpy()[:, coords].copy()]
        positions = [xyz[:, [cube, bowl], :3].copy()]
        rotations = [sim.body_rotation.numpy()[:, [cube, bowl], :].copy()]
        flags = np.zeros((len(actions), n, 5), dtype=bool)
        pairs = {
            frozenset(pair): k
            for k, pair in enumerate(
                [(cube, left), (cube, right), (cube, -1), (cube, bowl), (bowl, -1)]
            )
        }
        for step, targets in enumerate(actions):
            sim.target_pos.numpy()[:, dofs] = targets
            sim.step()
            qs.append(sim.joint_q.numpy()[:, coords].copy())
            positions.append(xyz[:, [cube, bowl], :3].copy())
            rotations.append(sim.body_rotation.numpy()[:, [cube, bowl], :].copy())
            for row in sim.contact_forces:
                pair = frozenset(
                    int(b) % links if b >= 0 else -1
                    for b in (row["body_a"], row["body_b"])
                )
                if pair in pairs:
                    flags[step, int(row["world"]), pairs[pair]] = True
        if not all(np.isfinite(a).all() for a in (qs, positions, rotations)):
            raise ValueError("Simulation produced non-finite poses")
        return dict(
            q=np.stack(qs),
            position=np.stack(positions),
            rotation=np.stack(rotations),
            contacts=flags,
            action=actions,
            offset_mm=np.array(offsets),
        )


def source_id(folder):
    digest = hashlib.sha256()
    for name in (
        "task.json",
        "scene.xml",
        "keyframes.json",
        "meshes.json",
        "assets/bowl.obj",
    ):
        digest.update(hashlib.sha256((folder / name).read_bytes()).digest())
    return digest.hexdigest()


def capture_index(folder, run, output):
    """Associate every image with its state, in simulator time."""
    import xml.etree.ElementTree as ET

    trace = json.loads((run / "replay.json").read_text())
    lens = ET.parse(folder / "scene.xml").find(
        ".//body[@name='wrist_camera']/camera[@name='wrist_rgb']"
    )
    if lens is None:
        raise ValueError("No wrist camera")
    frames = []
    for i in range(0, len(trace["q"]), 4):
        name = f"wrist_{i:04d}.png"
        if not (output / name).is_file():
            raise ValueError(f"Missing {name}")
        frames.append(
            dict(
                file=name,
                state_index=i,
                time_s=i / trace["fps"],
                joints_rad=trace["q"][i],
                cube_m=trace["objects"][i][0],
                bowl_m=trace["objects"][i][1],
            )
        )
    meta = dict(
        camera="wrist_rgb",
        parent="wrist_camera",
        width=720,
        height=480,
        fov_y_deg=float(lens.get("fovy")),
        position_m=list(map(float, lens.get("pos").split())),
        quat_wxyz=list(map(float, lens.get("quat").split())),
        frames=frames,
    )
    (output / "index.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


def experiment(folder: Path, run: Path):
    task = json.loads((folder / "task.json").read_text())
    plans = json.loads((folder / "keyframes.json").read_text())
    train, test = task["train_y_mm"], task["test_y_mm"]
    if (
        not train
        or not test
        or any(
            task[key] <= 0
            for key in ("fps", "substeps", "iterations", "lift_m", "hold_s", "settle_s")
        )
    ):
        raise ValueError("Missing offsets or invalid timing and thresholds")
    if (
        set(train) & set(test)
        or test[0] != 0
        or task["version"] != 1
        or task["task"] != "pick_place"
    ):
        raise ValueError(
            "Use disjoint offsets and put the scene's original position first in evaluation"
        )
    run.mkdir(parents=True, exist_ok=True)
    scene = folder / "scene.xml"
    release = math.ceil(
        task["fps"] * plans["times"][plans["phases"].index("Release") - 1]
    )
    actions = np.stack(
        [
            interpolate(plans["times"], np.array(plans["plans"][str(y)]), task["fps"])
            for y in train
        ],
        axis=1,
    )
    weights = run / "transfer.safetensors"
    report = {}
    for split, offsets in (("expert", train), ("mlx", test)):
        if split == "mlx":
            if not all(row["success"] for row in report["expert"]):
                raise ValueError(
                    "Expert failed. Inspect results.json before fitting a policy."
                )
            fit(train, actions, weights)
            actions = predict(weights, test)
        data = simulate(scene, task, offsets, actions)
        np.savez_compressed(run / f"{split}.npz", **data)
        report[split] = []
        for i, y in enumerate(offsets):
            result = assess(
                task,
                data["position"][:, i, 0],
                data["position"][:, i, 1],
                data["contacts"][:, i],
                release,
            )
            report[split].append(dict(offset_mm=y, **result))
            print(split, y, result, flush=True)
        (run / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    trace = dict(
        source_id=source_id(folder),
        joints=task["joints"],
        fps=task["fps"],
        substeps=task["substeps"],
        iterations=task["iterations"],
        action=actions[:, 0].tolist(),
        q=data["q"][:, 0].tolist(),
        objects=data["position"][:, 0].tolist(),
        contacts=data["contacts"][:, 0].tolist(),
    )
    (run / "replay.json").write_text(json.dumps(trace, allow_nan=False) + "\n")
    return report
