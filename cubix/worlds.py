"""Training on a frozen editor scene. Steel owns physics, Python owns learning."""

import hashlib
import json
import uuid
import numpy as np

from .workspace import mlx
from . import objectives, rgb_policy

STEP = 0.05
METHODS = ("Imitation", "RL")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def validate(task, bounds):
    target = np.asarray(task["target"], dtype="f")
    if (
        not task["instruction"].strip()
        or target.shape != (len(bounds),)
        or not np.isfinite(target).all()
        or np.any(target < bounds[:, 0] - 1e-6)
        or np.any(target > bounds[:, 1] + 1e-6)
        or not 0 < task["tolerance"] <= 1
        or not 1 <= task["hold"] <= task["horizon"] <= 600
    ):
        raise ValueError("Check the instruction, angles, tolerance and horizon")
    return target


def score(states, goal, task):
    errors = np.abs(states[1:] - goal)
    success = (errors[-task["hold"] :] <= task["tolerance"]).all(axis=(0, 2))
    # Penalize sustained tracking error and reward a stable final pose.
    reward = -np.mean(errors, axis=(0, 2)) + success.astype("f")
    return success, reward


class Experiment:
    def __init__(self, root, tmp=None, model=None):
        self.model = model
        self.tmp = tmp
        self.root = root
        self.project = None

    def dispatch(self, m):
        name = m["project"]
        if str(uuid.UUID(name)).upper() != name:
            raise ValueError("Invalid project")
        folder = self.root / name
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Project folder unavailable")
        op = m["op"].removeprefix("world.")
        if op == "open":
            self.project = None
            h = hashlib.sha256()
            for file in sorted([*folder.glob("*.json"), folder / "scene.bin"]):
                if file.name == "cubix-task.json":
                    continue
                h.update(file.name.encode())
                h.update(hashlib.sha256(file.read_bytes()).digest())
            self.scene = digest([h.hexdigest(), m["joints"], m["bounds"]])
            self.bounds = np.asarray(m["bounds"], dtype="f")
            self.joints = m["joints"]
            self.project = folder
            self.taskfile = folder / "cubix-task.json"
            self.task = None
            if self.taskfile.exists():
                doc = json.loads(self.taskfile.read_text())
                if doc["scene"] == self.scene:
                    return self.configure(doc["task"])
            return {"episodes": 0, "policies": []}
        if folder != self.project:
            raise ValueError("Reopen the project")
        if op == "configure":
            return self.configure(m["task"])
        if self.task is None:
            raise ValueError("Configure the task first")
        if op == "rgbTrain":
            fit = rgb_policy.fit(self.run, m["camera"])
            return dict(
                message=f"RGB · {fit['frames']} frames · training MSE {fit['mse']:.3g}",
                **self.summary(),
            )
        if op == "rgbLoad":
            camera, self.predict = rgb_policy.load(self.run, self.bounds)
            if self.placement:
                self.placement.reset_for_rgb()
            self.kind, self.method = "Evaluate", "RGB"
            self.goals = self.target[None, :]
            return dict(
                camera=camera, message="RGB policy · live camera and joint angles"
            )
        if op == "rgbAct":
            image = rgb_policy.frame(self.tmp / "live.bgra")
            return dict(
                targets=self.predict(image, np.asarray(m["q"], dtype="f")).tolist()
            )
        if op == "start":
            return self.start(m)
        if op == "act":
            return {"targets": self.act(np.asarray(m["q"], dtype="f")).tolist()}
        if op == "finish":
            return self.finish(m)
        raise ValueError("Unknown experiment operation")

    def configure(self, task):
        target = validate(task, self.bounds)
        placement = None
        if task.get("placement"):
            from .placement import Placement

            placement = Placement(self.project, task, self.joints, self.model)
        if "objects" in task:
            if placement:
                raise ValueError("Choose a single goal type")
            objectives.validate(self.project, task["objects"])
        self.placement = placement
        self.target = target
        self.task = task
        doc = dict(scene=self.scene, task=task, joints=self.joints, version=1)
        self.run = self.project / "experiments" / digest(doc)
        self.run.mkdir(parents=True, exist_ok=True)
        self.trajectory = (
            objectives.Trajectory(task, self.bounds, self.run)
            if task.get("objects")
            else None
        )
        for p in (self.taskfile, self.run / "task.json"):
            p.write_text(json.dumps(doc, indent=2) + "\n")
        return dict(task=task, message="Task saved with the scene", **self.summary())

    def summary(self):
        methods = (
            ("Trajectory",)
            if self.trajectory
            else ("Placement",)
            if self.placement
            else METHODS
        )
        return dict(
            episodes=len(list(self.run.glob("demo-*.npz"))),
            policies=[
                method
                for method in (*methods, "RGB")
                if (self.run / f"{method}.safetensors").is_file()
            ],
        )

    def start(self, m):
        self.kind = m["kind"]
        if self.trajectory:
            self.manual = m["manual"]
            self.goals = np.zeros((m["worlds"], len(self.target)))
            self.method = "Trajectory"
            return self.trajectory.start(m)
        if self.placement:
            self.manual = m.get("manual", False)
            self.goals = np.zeros((m["worlds"], len(self.target)))
            self.method = "Placement"
            return self.placement.start(m, self.run)
        self.method = m["method"]
        self.manual = m["manual"]
        n = self.n = m["worlds"]
        self.goals = np.broadcast_to(self.target, (n, len(self.target))).copy()
        if self.kind == "Evaluate":
            self.method = m["policy"]
            if self.method not in self.summary()["policies"]:
                raise ValueError("Train a policy for this scene and task first")
            path = self.run / f"{self.method}.safetensors"
            if self.method == "Imitation":
                from .learn import load

                self.policy = load(path, STEP)
            else:
                mx = mlx()
                self.gains = mx.load(str(path))["gain"]
        elif self.kind == "Train":
            if self.method == "RL":
                if n < 2:
                    raise ValueError("Select at least two worlds for RL")
                mx = mlx()
                if m["round"] == 1:
                    mx.random.seed(42)
                    self.mean = mx.array(0.16)
                # One Gaussian sample per episode. REINFORCE with a shared
                # baseline learns the gain of a bounded feedback controller.
                self.noise = mx.random.normal((n, 1))
                self.gains = mx.clip(self.mean + 0.10 * self.noise, 0.02, 0.85)
                mx.eval(self.gains)
            elif self.method == "Imitation":
                # Vary goals along the path from the start to the authored target.
                initial = np.asarray(m["initial"], dtype="f")
                self.goals = (
                    initial
                    + (self.goals - initial)
                    * np.linspace(1, 0.55, n, dtype="f")[:, None]
                )
            else:
                raise ValueError("Unsupported training method")
        elif self.kind != "Demonstrate":
            raise ValueError("Unknown mode")
        if self.kind == "Train":
            return dict(message=f"Training · {n} worlds · round {m['round']}")
        return dict(
            message="Recording episode"
            if self.kind == "Demonstrate"
            else "Evaluating saved policy"
        )

    def act(self, q):
        if q.shape != self.goals.shape or not np.isfinite(q).all():
            raise ValueError("Invalid joint observation")
        error = self.goals - q
        if self.kind == "Evaluate" and self.method == "Imitation":
            action = np.array(self.policy(q, self.goals))
        elif self.kind != "Demonstrate" and self.method == "RL":
            mx = mlx()
            action = q + np.array(mx.clip(mx.array(error) * self.gains, -STEP, STEP))
        else:
            action = q + np.clip(error * 0.35, -STEP, STEP)
        return np.clip(action, self.bounds[:, 0], self.bounds[:, 1])

    def finish(self, m):
        states = np.asarray(m["q"], dtype="f")
        actions = np.asarray(m["action"], dtype="f")
        if (
            states.shape != (self.task["horizon"] + 1, *self.goals.shape)
            or actions.shape != states[:-1].shape
            or not np.isfinite(states).all()
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Incomplete episode")
        data = dict(q=states, action=actions)
        position = None
        names = ["object", "destination"]
        if self.trajectory:
            goals = self.task["objects"]
            samples = np.asarray(m["samples"], dtype="f")
            if (
                samples.shape != (*states.shape[:2], 6 * len(goals))
                or not np.isfinite(samples).all()
            ):
                raise ValueError("Invalid object observations")
            samples = samples.reshape(*states.shape[:2], len(goals), 6)
            ok, reward = objectives.score(samples, goals, self.task["hold"])
            position = samples[:, :, :, :3]
            names = [g["id"] for g in goals]
            data.update(samples=samples, success=ok, reward=reward)
        elif self.placement:
            ok = self.placement.finish(m, data, self.run, self.task["hold"])
        else:
            ok, reward = score(states, self.goals, self.task)
            data.update(goal=self.goals, success=ok, reward=reward)
        label = self.kind
        if self.placement:
            position = data["samples"][:, :, :6].reshape(len(states), -1, 2, 3)
        if self.kind == "Demonstrate":
            from .recording import export

            uid = uuid.uuid4().hex
            fps = (
                30
                if position is not None
                else json.loads((self.project / "scene.json").read_text())["fps"]
            )
            spec = dict(
                joints=self.joints,
                instruction=self.task["instruction"],
                fps=fps,
                robot_type="steel_editor",
                objects=names,
            )
            camera = rgb_policy.camera_id(m.get("camera", "scene"))
            if m.get("video"):
                data.update(
                    camera=camera,
                    rgb=np.stack(
                        [
                            rgb_policy.frame(self.tmp / f"{camera}-{i}.bgra")
                            for i in range(len(actions))
                        ]
                    ),
                )
            export(
                self.run / "datasets" / uid,
                spec,
                states,
                actions,
                position,
                ok,
                goal=self.goals if position is None else None,
                camera=camera,
                video=self.tmp if m.get("video") else None,
            )
            np.savez_compressed(
                self.run / f"demo-{uid}.npz", **data, manual=self.manual
            )
            label = "Episode saved"
        elif self.method == "RGB":
            label = "Live RGB evaluation"
            np.savez_compressed(self.run / "RGB-evaluation.npz", **data)
        elif self.trajectory:
            if self.kind == "Train":
                self.trajectory.finish(reward, m["last"])
            label = f"Trajectory {self.kind} · reward {reward.mean():.2f}"
            np.savez_compressed(self.run / f"Trajectory-{self.kind}.npz", **data)
        elif self.placement:
            if self.kind == "Evaluate":
                np.savez_compressed(self.run / "Placement-evaluation.npz", **data)
            label = f"Placement {self.kind} · reward {data['reward'].mean():.2f}"
        elif self.kind == "Train":
            path = self.run / f"{self.method}.safetensors"
            if self.method == "Imitation":
                from .learn import train

                batches = [data]
                for p in sorted(self.run.glob("demo-*.npz")):
                    with np.load(p, allow_pickle=False) as d:
                        if d["success"].all():
                            batches.append({k: d[k] for k in ("q", "action", "goal")})
                samples = {
                    k: np.concatenate(
                        [b[k] for b in batches], axis=0 if k == "goal" else 1
                    )
                    for k in ("q", "action", "goal")
                }
                if np.max(np.abs(samples["q"][:-1] - samples["goal"])) < 1e-6:
                    raise ValueError("Move the target away from the starting pose")
                fit = train(samples, STEP, path, seed=42)
                label = f"Imitation fitted · MSE {fit['final_mse']:.5f}"
            else:
                mx = mlx()
                returns = mx.array(reward[:, None])
                advantage = (returns - mx.mean(returns)) / (mx.std(returns) + 1e-6)
                self.mean = mx.clip(
                    self.mean + 0.006 * mx.mean(advantage * self.noise) / 0.10,
                    0.02,
                    0.85,
                )
                if m["last"]:
                    mx.save_safetensors(str(path), dict(gain=self.mean.reshape(1)))
                label = f"RL · gain {self.mean.item():.3f} · reward {reward.mean():.3f}"
            np.savez_compressed(self.run / f"{self.method}-train.npz", **data)
        else:
            label = f"{self.method} evaluation"
            np.savez_compressed(self.run / f"{self.method}-evaluation.npz", **data)
        outcome = "lifted and settled" if self.placement else "reached and held"
        return dict(
            message=f"{label} · {ok.sum()}/{len(ok)} {outcome}",
            success=int(ok.sum()),
            **self.summary(),
        )
