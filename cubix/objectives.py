"""Object-pose milestones and a reward-driven joint trajectory baseline."""

import json

import numpy as np

from .workspace import mlx


def validate(project, goals):
    items = json.loads((project / "editor.json").read_text())["entities"]
    movable = {
        item["id"]
        for item in items
        if item["kind"] == "object" and not item.get("fixedBase")
    }
    if not goals:
        raise ValueError("Add at least one target in Task before proceeding")
    for goal in goals:
        if goal["id"] not in movable:
            raise ValueError("Select distinct movable objects for the goal")
        movable.remove(goal["id"])
        pose = np.asarray([goal["position"], goal["rotation"]], float)
        if (
            pose.shape != (2, 3)
            or not np.isfinite(pose).all()
            or pose[0, 2] < 0
            or not 1 <= goal["millimeters"] <= 200
            or not 1 <= goal["degrees"] <= 180
        ):
            raise ValueError("Invalid target pose or tolerance")


def score(samples, goals, hold):
    """Require ordered arrivals and a simultaneous final hold in each world."""
    # Channels per target: body XYZ (m), translation error (mm), angular error
    # (degrees), and approach distance (m) if the robot has a gripper.
    position = samples[..., 3] / np.array([g["millimeters"] for g in goals])
    angle = samples[..., 4] / np.array([g["degrees"] for g in goals])
    angle *= np.array([g["matchRotation"] for g in goals])
    inside = (position <= 1) & (angle <= 1)
    # The latest entry starts immediately after the last out-of-tolerance frame.
    # Targets satisfied throughout count as already met at reset.
    arrival = np.max(
        np.where(inside, 0, np.arange(len(samples))[:, None, None] + 1), axis=0
    )
    ordered = np.diff(arrival, axis=1) >= 0
    success = inside[-hold:].all(axis=(0, 2)) & ordered.all(axis=1)
    error = np.log1p(position + angle)
    progress = np.mean(error[0] - error[-hold:].mean(axis=0), axis=1)
    approach = np.min(samples[..., 5], axis=0).mean(axis=1)
    milestones = np.cumprod(inside[-hold:].all(axis=0), axis=1).mean(axis=1)
    reward = progress + milestones - approach - (~ordered).sum(axis=1) + 3 * success
    return success, reward


class Trajectory:
    """Cross-entropy search over smooth joint position splines, no object scripts."""

    def __init__(self, task, bounds, run):
        self.task = task
        self.bounds = bounds
        self.path = run / "Trajectory.safetensors"

    def start(self, m):
        if m["kind"] == "Demonstrate":
            if not m["manual"]:
                raise ValueError("Use manual controls to demonstrate a scene goal")
            return dict(message="Recording manual demonstration")
        mx = mlx()
        horizon = self.task["horizon"]
        if m["kind"] == "Evaluate":
            if m["policy"] != "Trajectory" or not self.path.exists():
                raise ValueError("Train a trajectory first")
            commands = mx.load(str(self.path))["commands"]
            return dict(
                plan=np.array(commands)[:, None, :].tolist(),
                message="Playing trained joint trajectory",
            )
        n = m["worlds"]
        if m["kind"] != "Train" or not 2 <= n <= 16:
            raise ValueError("Select at least two training worlds")
        start = np.asarray(m["initial"], dtype="f")
        knots = 8
        if m["round"] == 1:
            mx.random.seed(42)
            self.best = -np.inf
            self.mean = mx.zeros((1, knots, len(self.bounds)))
            # Center search on a successful operator trajectory when available.
            baseline = np.repeat(start[:1], horizon, axis=0)
            for file in sorted(self.path.parent.glob("demo-*.npz")):
                with np.load(file, allow_pickle=False) as episode:
                    if episode["success"].all():
                        baseline = episode["action"][:, 0]
                        break
            self.baseline = mx.array(baseline)
        spread = 0.32 / np.sqrt(m["round"])
        noise = mx.random.normal((n - 1, knots, len(self.bounds))) * float(spread)
        self.candidates = mx.concatenate([self.mean, self.mean + noise])
        # Interpolate offsets smoothly from zero and hold the final command.
        t = (
            np.minimum(np.arange(horizon) / max(1, horizon - self.task["hold"]), 1)
            * knots
        )
        i = np.minimum(t.astype(int), knots - 1)
        u = mx.array(((t - i) ** 2 * (3 - 2 * (t - i))).astype("f"))[None, :, None]
        offsets = mx.concatenate(
            [mx.zeros((n, 1, len(self.bounds))), self.candidates], axis=1
        )
        commands = (
            self.baseline
            + offsets[:, mx.array(i.astype("i"))] * (1 - u)
            + offsets[:, mx.array((i + 1).astype("i"))] * u
        )
        self.commands = mx.clip(
            commands, mx.array(self.bounds[:, 0]), mx.array(self.bounds[:, 1])
        )
        return dict(
            plan=np.array(self.commands).transpose(1, 0, 2).tolist(),
            message=f"Pose search · round {m['round']} · {n} worlds",
        )

    def finish(self, reward, last):
        mx = mlx()
        elite = mx.argsort(-mx.array(reward.astype("f")))[: max(1, len(reward) // 2)]
        self.mean = mx.mean(self.candidates[elite], axis=0, keepdims=True)
        mx.eval(self.mean)
        if reward.max() > self.best:
            self.best = float(reward.max())
            self.best_commands = self.commands[int(reward.argmax())]
            mx.eval(self.best_commands)
        if last:
            mx.save_safetensors(str(self.path), dict(commands=self.best_commands))
