"""Object-pose milestones and a reward-driven joint trajectory baseline."""

import json

import numpy as np

from .workspace import mlx


def validate(project, goals):
    items = json.loads((project / "editor.json").read_text())["entities"]
    all_ids = {item["id"] for item in items}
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
        ref = goal.get("relativeTo")
        if ref is not None and (ref == goal["id"] or ref not in all_ids):
            raise ValueError("Invalid relative reference entity")
        req_contact = goal.get("requireContact")
        if req_contact is not None and not isinstance(req_contact, bool):
            raise ValueError("requireContact must be a boolean")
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


def score_relative(samples, tolerances, hold):
    """Score 7-channel relative-pose trajectories matching CubixRuntime.ManipulationObjective.

    `samples` has shape `(frames, worlds, targets, 7)` or `(frames, worlds, targets * 7)` with:
    `[relX, relY, relZ, posErrMM, angErrDeg, approachM, contactFlag]`.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[2] != len(tolerances) * 7:
            raise ValueError("Expected 7 channels per target")
        arr = arr.reshape(arr.shape[0], arr.shape[1], len(tolerances), 7)
    if (
        arr.ndim != 4
        or not tolerances
        or arr.shape[2:] != (len(tolerances), 7)
        or hold <= 0
        or arr.shape[0] <= hold
        or not np.isfinite(arr).all()
    ):
        raise ValueError("Invalid relative-pose episode dimensions")

    frames, worlds, targets, _ = arr.shape
    tail_start = frames - hold
    success_out = np.zeros(worlds, dtype=bool)
    reward_out = np.zeros(worlds, dtype=np.float32)
    details = []

    for w in range(worlds):
        previous = 0
        order_violations = 0
        contact_violations = 0
        milestones = 0
        reward = 0.0
        for j, tol in enumerate(tolerances):
            mm = float(tol["mm"])
            deg = tol.get("degrees")
            req_contact = bool(tol.get("require_contact", False))
            if mm <= 0 or not np.isfinite(mm):
                raise ValueError("Invalid distance tolerance")
            if deg is not None and (float(deg) <= 0 or float(deg) > 180 or not np.isfinite(deg)):
                raise ValueError("Invalid angle tolerance")
            arrival = 0
            approach = float("inf")
            for i in range(frames):
                row = arr[i, w, j]
                pos_ratio = float(row[3]) / mm
                ang_ratio = 0.0 if deg is None else float(row[4]) / float(deg)
                contact_ok = (not req_contact) or (float(row[6]) >= 0.5)
                satisfied = pos_ratio <= 1.0 and ang_ratio <= 1.0 and contact_ok
                if not satisfied:
                    arrival = i + 1
                if req_contact and i >= tail_start and not contact_ok:
                    contact_violations += 1
                approach = min(approach, float(row[5]))
                err = pos_ratio + ang_ratio + (0.0 if contact_ok else 1.0)
                if i == 0:
                    reward += np.log1p(err)
                if i >= tail_start:
                    reward -= np.log1p(err) / float(hold)
            reward -= approach
            if arrival < previous:
                order_violations += 1
            previous = arrival
            if milestones == j and arrival <= tail_start:
                milestones += 1

        ok = milestones == targets and order_violations == 0 and contact_violations == 0
        shaped = (reward + float(milestones)) / float(targets) - float(order_violations)
        success_out[w] = ok
        reward_out[w] = np.float32(shaped) + np.float32(3.0 if ok else 0.0)
        details.append(
            {
                "success": ok,
                "reward": float(reward_out[w]),
                "stages_completed": milestones,
                "order_violations": order_violations,
                "contact_violations": contact_violations,
            }
        )
    return success_out, reward_out, details


def score_stages(samples, stages, hold):
    """Score ordered multi-stage manipulation trajectories matching CubixRuntime."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[2] % 7 != 0:
            raise ValueError("Expected multiple of 7 channels")
        arr = arr.reshape(arr.shape[0], arr.shape[1], arr.shape[2] // 7, 7)
    if (
        arr.ndim != 4
        or not stages
        or arr.shape[3] != 7
        or hold <= 0
        or arr.shape[0] <= hold
        or not np.isfinite(arr).all()
    ):
        raise ValueError("Invalid stage episode dimensions")

    frames, worlds, targets, _ = arr.shape
    for stage in stages:
        if not (0 <= int(stage["target_index"]) < targets) or not (1 <= int(stage.get("min_hold", 1)) <= frames):
            raise ValueError("Invalid stage target index or min_hold")

    tail_start = frames - hold
    success_out = np.zeros(worlds, dtype=bool)
    reward_out = np.zeros(worlds, dtype=np.float32)
    details = []

    for w in range(worlds):
        cursor = 0
        completed = 0
        order_violations = 0
        contact_violations = 0
        progress_sum = 0.0
        tail_satisfied = True

        for stage in stages:
            idx = int(stage["target_index"])
            mm = float(stage["mm"])
            deg = stage.get("degrees")
            req_contact = bool(stage.get("require_contact", False))
            min_hold = int(stage.get("min_hold", 1))
            hold_until_end = bool(stage.get("hold_until_end", True))

            streak = 0
            first_window_end = None
            first_any = None
            start_err = 0.0
            best_err = float("inf")
            tail_ok = True

            for i in range(frames):
                row = arr[i, w, idx]
                pos_ratio = float(row[3]) / mm
                ang_ratio = 0.0 if deg is None else float(row[4]) / float(deg)
                contact_ok = (not req_contact) or (float(row[6]) >= 0.5)
                satisfied = pos_ratio <= 1.0 and ang_ratio <= 1.0 and contact_ok
                err = pos_ratio + ang_ratio + (0.0 if contact_ok else 1.0)
                if i == 0:
                    start_err = err
                best_err = min(best_err, err)

                if satisfied:
                    streak += 1
                    if streak >= min_hold:
                        if first_any is None:
                            first_any = i
                        if first_window_end is None and i >= cursor:
                            first_window_end = i
                else:
                    streak = 0
                    if hold_until_end and i >= tail_start:
                        tail_ok = False
                        if req_contact and not contact_ok:
                            contact_violations += 1

            progress_sum += np.log1p(start_err) - np.log1p(best_err)
            if first_window_end is not None:
                completed += 1
                cursor = first_window_end
            elif first_any is not None:
                order_violations += 1
            if hold_until_end and not tail_ok:
                tail_satisfied = False

        ok = (
            completed == len(stages)
            and order_violations == 0
            and tail_satisfied
            and contact_violations == 0
        )
        shaped = (progress_sum + float(completed)) / float(len(stages)) - float(order_violations)
        success_out[w] = ok
        reward_out[w] = np.float32(shaped) + np.float32(3.0 if ok else 0.0)
        details.append(
            {
                "success": ok,
                "reward": float(reward_out[w]),
                "stages_completed": completed,
                "order_violations": order_violations,
                "contact_violations": contact_violations,
            }
        )
    return success_out, reward_out, details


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
