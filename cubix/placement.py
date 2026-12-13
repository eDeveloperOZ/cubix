"""Goal-conditioned pick and place. Units at the editor boundary are metres."""

import json
import numpy as np

from .tabletop import interpolate
from .workspace import mlx

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def layouts(entities, goal, count, iteration, vary):
    """Return XY in arm coordinates and offsets from the authored scene, both in mm."""
    by_id = {item["id"]: item for item in entities}
    arm, cube, bin_ = [by_id.get(goal[key]) for key in ("arm", "object", "destination")]
    if not arm or not cube or not bin_ or cube == bin_:
        raise ValueError("Select an arm, a cube and a distinct container")
    if (
        arm["kind"] != "robot"
        or not arm.get("fixedBase")
        or cube.get("boxSize") != [0.03] * 3
        or cube.get("fixedBase")
        or bin_["kind"] != "object"
        or bin_.get("boxSize")
        or bin_.get("fixedBase")
    ):
        raise ValueError("Use a fixed SO-101, a movable 30 mm cube and a bowl or tray")
    table = by_id.get(arm.get("support"))
    if any(
        item.get("support") != arm.get("support")
        or any(item["rotationDegrees"])
        or abs(item["position"][2] - arm["position"][2]) > 1e-6
        for item in (arm, cube, bin_)
    ) or (table and any(table["rotationDegrees"])):
        raise ValueError(
            "Keep the arm, cube and container unrotated on the same level surface"
        )
    radii = np.asarray(
        [goal[k] for k in ("cubeX", "cubeY", "goalX", "goalY")], dtype=float
    )
    if not np.all((radii >= 0) & (radii <= 50)) or not 0 <= goal["seed"] <= 999999:
        raise ValueError("Use 0–50 mm variations and a seed from 0 to 999999")
    base = np.tile(arm["position"][:2], 2) * 1000
    center = np.array(cube["position"][:2] + bin_["position"][:2]) * 1000
    rng = np.random.default_rng([goal["seed"], iteration])
    shifts = rng.uniform(-radii, radii, (count, 4)) if vary else np.zeros((count, 4))
    points = center + shifts
    sizes = np.array(cube["halfFootprint"] + bin_["halfFootprint"]) * 1000
    if table:
        limit = np.tile(table["halfFootprint"], 2) * 1000 - sizes
        if np.any(
            abs(center - np.tile(table["position"][:2], 2) * 1000) + radii
            > limit + 1e-5
        ):
            raise ValueError(
                "The reset area crosses the table edge. Reduce variation or move the objects."
            )
    if np.all(
        abs(center[:2] - center[2:]) <= sizes[:2] + sizes[2:] + radii[:2] + radii[2:]
    ):
        raise ValueError("Separate the cube and container reset areas")
    for other in entities:
        if other in (arm, cube, bin_, table) or other["kind"] == "table":
            continue
        dist = abs(center - np.tile(other["position"][:2], 2) * 1000)
        margin = sizes + radii + np.tile(other["halfFootprint"], 2) * 1000
        if (dist <= margin).reshape(2, 2).all(axis=1).any():
            raise ValueError("Move other objects outside the reset areas")
    return points - base, shifts


def assess(samples, hold):
    # Every frame contains the two world positions, bilateral contact, exclusive
    # container contact and the Z component of the container's up vector.
    cube, target = samples[:, :, :3], samples[:, :, 3:6]
    lifted = ((cube[:, :, 2] - cube[0, :, 2] > 0.020) & (samples[:, :, 6] == 1)).any(
        axis=0
    )
    delta = cube[-hold:] - target[-hold:]
    error = np.linalg.norm(delta[:, :, :2], axis=2)
    inside = (error <= 0.012) & (abs(delta[:, :, 2] - 0.020) <= 0.003)
    released = (samples[-hold:, :, 7] == 1) & (samples[-hold:, :, 8] >= 0.98)
    stable = (np.ptp(samples[-hold:, :, :6], axis=0) < 0.002).all(axis=1)
    success = lifted & (inside & released).all(axis=0) & stable
    reward = lifted.astype(float) + success * 2 - np.minimum(error.mean(axis=0) * 25, 1)
    return success, reward


class Placement:
    def __init__(self, project, task, joints, model):
        self.entities = json.loads((project / "editor.json").read_text())["entities"]
        self.goal = task["placement"]
        self.model = model
        if (
            [j.split("/")[-1] for j in joints] != JOINTS
            or task["horizon"] != 248
            or not 6 <= task["hold"] <= 30
        ):
            raise ValueError(
                "Placement needs a calibrated SO-101 and a 248-frame motion"
            )
        layouts(self.entities, self.goal, 1, 0, False)
        # Resolve the selected embedded model, independent of display name or color.
        # The lower tray rim allows opening closer to its floor, reducing bounce.
        models = {p.stem: p for p in project.glob("*.json") if not p.is_symlink()}
        selected = models.get(self.goal["destination"])
        if selected is None:
            raise ValueError("The destination model is missing")
        labels = json.loads(selected.read_text())["joints"]["label"]
        heights = {"bowl_free": 0.066, "tray_free": 0.042}
        if len(labels) != 1 or labels[0] not in heights:
            raise ValueError("Choose a Cubix bowl or tray")
        self.release_z = heights[labels[0]]

    def reset_for_rgb(self):
        # Live feedback starts from the saved scene without running the IK planner.
        self.iteration = 0
        self.xy, _ = layouts(self.entities, self.goal, 1, 0, False)

    def start(self, m, run):
        from .kinematics import build

        count, kind = m["worlds"], m["kind"]
        if kind not in ("Train", "Evaluate", "Demonstrate") or not 1 <= count <= 16:
            raise ValueError("Invalid placement run")
        training = kind == "Train"
        self.iteration = m["round"] if training else 0
        self.xy, shifts = layouts(
            self.entities,
            self.goal,
            count,
            self.iteration,
            training or (kind == "Evaluate" and m.get("vary")),
        )
        self.path = run / "Placement.safetensors"
        if training:
            if count < 2:
                raise ValueError("Train with at least two worlds")
            mx = mlx()
            if self.iteration == 1:
                mx.random.seed(self.goal["seed"])
                self.mean = mx.zeros((1, 2))
            # Cross-entropy search with one unperturbed candidate each round.
            scale = 4.0 / self.iteration**0.5
            noise = mx.random.normal((count - 1, 2)) * scale
            self.candidates = mx.clip(
                mx.concatenate([self.mean, self.mean + noise]), -12, 12
            )
            bias = np.array(self.candidates)
        elif kind == "Evaluate":
            if m["policy"] != "Placement" or not self.path.is_file():
                raise ValueError("Train this placement first")
            bias = np.array(mlx().load(str(self.path))["release_mm"])
        else:
            bias = np.zeros((count, 2))
        paths = []
        for xy, offset in zip(self.xy, np.broadcast_to(bias, (count, 2))):
            frames = build(
                self.model,
                xy[:2] / 1000,
                (xy[2:] + offset) / 1000,
                release_z=self.release_z,
            )["keyframes"]
            paths.append(
                interpolate(
                    [k["time"] for k in frames],
                    np.array([k["joints"] for k in frames]),
                    30,
                )
            )
        return dict(
            shifts=shifts.tolist(),
            plan=np.stack(paths, axis=1).tolist(),
            message=f"{kind} · place inside · {count} worlds",
        )

    def finish(self, m, data, run, hold):
        samples = np.asarray(m["samples"], dtype="f")
        if samples.shape != (249, len(self.xy), 9) or not np.isfinite(samples).all():
            raise ValueError("Missing or invalid object observations")
        arm = next(item for item in self.entities if item["id"] == self.goal["arm"])
        observed = samples[0, :, [0, 1, 3, 4]].T - np.tile(arm["position"][:2], 2)
        if not np.allclose(observed * 1000, self.xy, atol=0.02):
            raise ValueError("Reset positions do not match the authored scene")
        ok, reward = assess(samples, hold)
        data.update(samples=samples, success=ok, reward=reward, xy_mm=self.xy)
        if self.iteration:
            mx = mlx()
            elite = mx.argsort(-mx.array(reward.astype("f")))[: max(1, len(ok) // 2)]
            # A rigid translation of the release point is a first-order model
            # of where a grasped cube lands. Estimate the correction from the
            # best returns, clipping errors from missed or bouncing grasps.
            delta = samples[-hold:, :, :2] - samples[-hold:, :, 3:5]
            miss = mx.mean(mx.array(delta), axis=0) * 1000
            corrected = self.candidates - mx.clip(miss, -10, 10)
            estimate = mx.mean(corrected[elite], axis=0, keepdims=True)
            self.mean = mx.clip(0.5 * self.mean + 0.5 * estimate, -8, 8)
            data.update(
                candidates_mm=np.array(self.candidates), release_mm=np.array(self.mean)
            )
            if m["last"]:
                mx.save_safetensors(str(self.path), {"release_mm": self.mean})
            np.savez_compressed(run / f"placement-round-{self.iteration}.npz", **data)
        return ok
