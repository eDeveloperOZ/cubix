"""Optional Swift viewer. Both live and replay modes use the same Steel session."""

import ctypes as c
import json
import hashlib
import os
from pathlib import Path
import numpy as np

from .steel import fingerprint
from .task import Reach


def view(args):
    trace_file = args.run / "replay.json"
    trace = json.loads(trace_file.read_text())
    task = Reach.load(args.task)
    if trace["fingerprint"] != fingerprint(args.scene, args.task) or trace[
        "joints"
    ] != list(task.joints):
        raise ValueError("Replay belongs to a different task or scene")
    if len(trace["action"]) != task.horizon or not 0 <= args.seconds < float("inf"):
        raise ValueError("Invalid horizon or viewer duration")
    model = goal = None
    if not args.replay:
        from .learn import load

        weights = args.run / "policy.safetensors"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != trace["checkpoint"]:
            raise ValueError("Re-evaluate this model before viewing it")
        model = load(weights, task.max_delta_rad)
        goal = np.array(trace["goal"], dtype="f")[None, :]
        if goal.shape != (1, len(task.joints)) or not np.isfinite(goal).all():
            raise ValueError("Invalid goal")

    launch(args.scene, trace_file, args.check, args.seconds, model, goal)


def launch(scene, trace_file, check, seconds, model=None, goal=None):
    root = Path(os.environ["STEEL_METAL_PATH"]).resolve()
    os.environ["STEEL_METAL_RESOURCES"] = str(root / "Viewer/.build/release")
    lib = Path(os.getenv("CUBIX_VIEWER_LIB", ".build/libCubixViewer.dylib")).resolve()
    run = c.CDLL(str(lib)).cubix_view
    ptr = c.POINTER(c.c_float)
    callback = c.CFUNCTYPE(c.c_int32, ptr, ptr, c.c_int32)
    run.argtypes = [c.c_char_p, c.c_char_p, callback, c.c_int32, c.c_double]
    run.restype = c.c_int32
    errors = []
    if model is None:
        driver = callback()
    else:

        @callback
        def driver(raw_state, raw_target, n):
            try:
                state = np.ctypeslib.as_array(raw_state, shape=(1, n))
                np.ctypeslib.as_array(raw_target, shape=(1, n))[:] = model(state, goal)
                return 0
            except BaseException as exc:
                errors.append(exc)
                return 1

    result = run(
        os.fsencode(scene.resolve()),
        os.fsencode(trace_file.resolve()),
        driver,
        not check,
        seconds,
    )
    if errors:
        raise errors[0]
    if result != 0:
        raise RuntimeError(f"Viewer failed with status {result}")
