"""One Steel frame per control tick. Scene timing belongs to the Newton folder."""

import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np

from .task import Reach


def fingerprint(scene: Path, task: Path):
    h = hashlib.sha256()
    for file in (scene / "scene.json", scene / "scene.bin", task):
        h.update(hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def _compatible_options(original):
    """Mirror SteelInput.options, including defaults in old editor snapshots."""
    options = original.copy()
    defaults = {
        "frictionEnabled": True,
        "patchWrenchContacts": False,
        "staticFrictionMaxRecoveryVelocity": 0.02,
        "contactFrictionPositionIterations": -1,
        "contactFrictionGapMax": "Infinity",
        "contactSharedAnchor": False,
        "contactFrictionSharedAnchor": False,
        "freeRigidRollingFriction": None,
        "freeRigidTorsionalFriction": None,
        "contactProbeKernels": False,
    }
    for key, default in defaults.items():
        saved = options.pop(key, default)
        if saved != default or isinstance(saved, bool) != isinstance(default, bool):
            raise ValueError(f"Unsupported legacy friction setting: {key}")
    model = options.get("frictionModel")
    names = {
        "newtonBisection": "bisection",
        "newtonBisectionDeSaxce": "bisectionDeSaxce",
        "newtonCoulombNewton": "coulombNewton",
    }
    if model == "newtonFixedNormal":
        fallback = 0 if options.get("contactCompliance") is True else 0.2
        beta = options.pop("authoredFrictionAnchorBeta", fallback)
        if type(beta) not in (int, float) or beta not in (0, 0.2):
            raise ValueError("Unsupported legacy friction anchor")
        options["frictionModel"] = "patch" if beta else "point"
    elif model in names:
        beta = options.pop("authoredFrictionAnchorBeta", 0)
        if type(beta) not in (int, float) or beta != 0:
            raise ValueError("Unsupported legacy coupled friction anchor")
        options["frictionModel"] = names[model]
    elif model == "steelMetal" or str(model).startswith("newton"):
        raise ValueError(f"Unsupported legacy friction model: {model}")
    elif "authoredFrictionAnchorBeta" in options:
        raise ValueError("Unsupported legacy friction anchor")
    return options


def _load_scene(load, scene: Path, doc):
    """The C API reads folders. Adapt older Cubix overrides in a temporary view."""
    original = doc.get("steel_metal_solver") or {}
    options = _compatible_options(original)
    if options == original:
        return load(str(scene))
    with tempfile.TemporaryDirectory(prefix="cubix-scene-") as folder:
        root = Path(folder)
        (root / "scene.bin").symlink_to((scene / "scene.bin").resolve())
        (root / "scene.json").write_text(
            json.dumps(dict(doc, steel_metal_solver=options), allow_nan=False)
        )
        return load(folder)


class Steel:
    def __init__(self, scene: Path, task: Reach, worlds: int):
        import steel_metal as sm

        doc = json.loads((scene / "scene.json").read_text())
        self.fps = doc["fps"]
        self.substeps = doc["substeps"]
        if self.fps <= 0 or self.substeps <= 0 or worlds < 1:
            raise ValueError("Invalid timing or world count")
        self.sim = sm.Sim(
            _load_scene(sm.load, scene, doc),
            worlds=worlds,
            preset="scene",
            dt=1 / (self.fps * self.substeps),
            substeps=self.substeps,
            iterations=doc["iterations"],
            max_rows_per_world=256,
        )
        try:
            joints = [self.sim.joint(name).layout for name in task.joints]
            if any(
                not j.driven
                or j.dofs.stop - j.dofs.start != 1
                or j.coords.stop - j.coords.start != 1
                for j in joints
            ):
                raise ValueError("Expected driven single-axis joints")
            self.coords = [j.coords.start for j in joints]
            self.dofs = [j.dofs.start for j in joints]
            self.bounds = np.array([j.limits for j in joints], dtype="f").T
            if np.any(task.low < self.bounds[0]) or np.any(task.high > self.bounds[1]):
                raise ValueError("Task exceeds joint limits")
        except Exception:
            self.sim.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.sim.close()

    def observe(self):
        return self.sim.joint_q.numpy()[:, self.coords].copy()

    def reset(self):
        self.sim.reset()
        return self.observe()

    def step(self, targets):
        if (
            not np.isfinite(targets).all()
            or (targets < self.bounds[0]).any()
            or (targets > self.bounds[1]).any()
        ):
            raise ValueError("Invalid command or joint limit exceeded")
        self.sim.target_pos.numpy()[:, self.dofs] = targets
        self.sim.step()
        return self.observe()

    def rollout_mlx(self, task, policy, goals):
        """Read Steel buffers directly, snapshot selected columns before each step."""
        import mlx.core as mx
        from .task import score

        self.sim.reset()
        q = self.sim.joint_q.mlx()
        template = self.sim.target_pos.mlx()
        coords = mx.array(self.coords)
        dofs = mx.array(self.dofs)
        goal = mx.array(goals)
        lower, upper = (mx.array(row) for row in self.bounds)
        states = [mx.take(q, coords, axis=1)]
        actions = []
        for _ in range(task.horizon):
            action = policy(states[-1], goal)
            if action.shape != goal.shape:
                raise ValueError("Invalid policy shape")
            targets = mx.array(template)
            targets[:, dofs] = mx.clip(action, lower, upper)
            mx.eval(states[-1], action, targets)
            self.sim.step(target_pos=targets)
            actions.append(action)
            states.append(mx.take(q, coords, axis=1))
        states, actions = mx.stack(states), mx.stack(actions)
        if not (
            mx.isfinite(states).all()
            & mx.isfinite(actions).all()
            & (actions >= lower).all()
            & (actions <= upper).all()
        ).item():
            raise ValueError("Non-finite observation or invalid target")
        result = score(task, states, actions, goal)
        mx.eval(*result.values())
        return {key: np.array(value) for key, value in result.items()}
