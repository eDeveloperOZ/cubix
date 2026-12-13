"""Studio's in-process Swift bridge. Commands share the CLI task and model."""

from pathlib import Path
import ctypes as c
import json
import os
from tempfile import TemporaryDirectory
import uuid

import numpy as np
from . import workspace
from .tabletop import interpolate, assess


class Session:
    def __init__(self, folder, run, tmp):
        from .worlds import Experiment

        self.worlds = Experiment(run.resolve() / "projects", tmp, folder / "scene.xml")
        self.folder, self.run, self.tmp = folder, run, tmp
        self.task = json.loads((folder / "task.json").read_text())
        self.grid = json.loads((folder / "grid.json").read_text())
        self.schedule = json.loads((folder / "keyframes.json").read_text())
        self.path = run / "xy.safetensors"
        self.run.mkdir(parents=True, exist_ok=True)

    def request(self, msg):
        kind = msg["op"]
        if kind.startswith("world."):
            return self.worlds.dispatch(msg)
        p = msg["mm"]
        workspace.validate([p])
        if kind in {"calibrate", "testVision"}:
            from .vision import fit, test

            if kind == "calibrate":
                workspace.train(self.folder, self.path)
                fit(self.tmp, self.grid, self.run)
                return {"message": "Calibrated on 25 wrist images"}
            return {"message": test(self.folder, self.tmp, self.run)}
        if kind == "train":
            workspace.train(self.folder, self.path)
            return {"message": "Fitted 25 layouts on the GPU"}
        if kind == "export":
            from .recording import export

            dataset = self.run / "datasets" / uuid.uuid4().hex[:12]
            q = np.array(msg["q"], dtype="f")
            commands = np.array(msg["action"], dtype="f")
            position = np.array(msg["position"], dtype="f")
            result = self.metrics(msg)
            export(
                dataset,
                self.task,
                q[:, None],
                commands[:, None],
                position[:, None],
                [result["success"]],
                video=self.tmp if msg.get("video") else None,
            )
            (dataset / "meta/cubix.json").write_text(
                json.dumps(
                    dict(
                        result,
                        script_index=msg["demo"] if msg["model"] == "Demo" else None,
                    ),
                    indent=2,
                )
                + "\n"
            )
            return {"message": "Saved " + dataset.name, "path": str(dataset.resolve())}
        if kind == "score":
            return self.metrics(msg)
        if kind not in {"plan", "retarget"}:
            raise ValueError("Unknown studio operation")
        if msg["model"] == "Vision":
            from .vision import estimate

            xy = estimate(self.tmp / "input.bgra", self.run)
            actions = workspace.commands(self.folder, self.path, [[*xy, *p[2:]]])[:, 0]
        elif msg["model"] in {"XY", "Track"}:
            actions = workspace.commands(self.folder, self.path, [p])[:, 0]
        else:
            # Deliberately fixed reference for comparison. Never use a held-out expert as MLX output.
            index = msg["demo"]
            if not 0 <= index < len(self.grid):
                raise ValueError("Unknown demonstration")
            actions = interpolate(
                self.schedule["times"],
                np.asarray(self.grid[index]["q"]),
                self.task["fps"],
            )
        return {"action": actions.tolist()}

    def metrics(self, msg):
        pos = np.asarray(msg["position"], dtype="f")
        flags = np.asarray(msg["contacts"], dtype=bool)
        release = int(
            np.ceil(
                self.task["fps"]
                * self.schedule["times"][self.schedule["phases"].index("Release") - 1]
            )
        )
        result = assess(self.task, pos[:, 0], pos[:, 1], flags, release)
        result["mm"] = msg["mm"]
        result["corrections"] = msg.get("corrections", 0)
        result["model"] = msg["model"]
        (self.run / "latest.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    def process(self):
        try:
            reply = self.request(json.loads((self.tmp / "input.json").read_text()))
            (self.tmp / "output.json").write_text(json.dumps(reply, allow_nan=False))
            return 0
        except Exception as exc:
            (self.tmp / "output.json").write_text(json.dumps({"message": str(exc)}))
            print(exc, flush=True)
            return 1


def open_studio(folder, run, movie=None):
    root = Path(os.environ["STEEL_METAL_PATH"]).resolve()
    os.environ["STEEL_METAL_RESOURCES"] = str(root / "Viewer/.build/release")
    lib = c.CDLL(
        str(
            Path(os.getenv("CUBIX_VIEWER_LIB", ".build/libCubixViewer.dylib")).resolve()
        )
    )
    callback = c.CFUNCTYPE(c.c_int32)
    func = lib.cubix_studio
    func.argtypes = [c.c_char_p, callback]
    func.restype = c.c_int32
    with TemporaryDirectory(prefix="cubix-") as tmp:
        from .catalog import prepare

        prepare(folder / "scene.xml", Path(tmp))
        session = Session(folder, run, Path(tmp))
        config = dict(
            calibrated=(run / "vision.safetensors").is_file()
            and session.path.is_file(),
            validation=json.loads((folder / "validation.json").read_text()),
            projects=str(session.worlds.root),
            scene=str((folder / "scene.xml").resolve()),
            joints=session.task["joints"],
            lift_m=session.task["lift_m"],
            hold_s=session.task["hold_s"],
            settle_s=session.task["settle_s"],
            fps=session.task["fps"],
            iterations=session.task["iterations"],
            substeps=session.task["substeps"],
            demos=[row["mm"] for row in session.grid],
            trained=session.path.exists(),
            low=workspace.LOW.tolist(),
            high=workspace.HIGH.tolist(),
            movie=str(movie.resolve()) if movie else None,
        )
        if movie:
            movie.mkdir(parents=True, exist_ok=False)
        (session.tmp / "config.json").write_text(json.dumps(config))
        if func(os.fsencode(tmp), callback(session.process)):
            raise SystemExit("Studio could not complete the run")
