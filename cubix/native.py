"""Synchronous NumPy access to Cubix's Swift Steel session."""

import ctypes as c
import os
from pathlib import Path
import threading
import weakref

import numpy as np

from .task import Reach


class Environment:
    def __init__(self, scene, task, worlds, seed):
        root = Path(__file__).resolve().parents[1]
        self.task = Reach.load(Path(task) if task else root / "examples/so101.json")
        if type(worlds) is not int or not 1 <= worlds <= 64:
            raise ValueError("Expected 1 to 64 worlds")
        self.shape = (worlds, len(self.task.joints))
        self.seed = seed
        self.lock = threading.Lock()
        self.steps = self.task.horizon
        self.goals = self.task.goals(worlds, seed)
        if "STEEL_METAL_RESOURCES" not in os.environ:
            if "STEEL_METAL_PATH" not in os.environ:
                raise RuntimeError("Source scripts/setup.sh or set STEEL_METAL_PATH")
            os.environ["STEEL_METAL_RESOURCES"] = str(
                Path(os.environ["STEEL_METAL_PATH"]) / "Viewer/.build/release"
            )
        lib = c.CDLL(
            os.getenv("CUBIX_RUNTIME_LIB", root / ".build/libCubixSteel.dylib")
        )
        lib.cubix_create.argtypes = [c.c_char_p, c.c_char_p, c.c_int32]
        lib.cubix_create.restype = c.c_void_p
        lib.cubix_step.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int32]
        lib.cubix_step.restype = c.c_int32
        lib.cubix_close.argtypes = [c.c_void_p]
        lib.cubix_close.restype = None
        self._lib = lib
        self.abi_version = 1
        if hasattr(lib, "cubix_abi_version"):
            lib.cubix_abi_version.argtypes = []
            lib.cubix_abi_version.restype = c.c_int32
            self.abi_version = int(lib.cubix_abi_version())
        if hasattr(lib, "cubix_joint_limits"):
            lib.cubix_joint_limits.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int32]
            lib.cubix_joint_limits.restype = c.c_int32
        if hasattr(lib, "cubix_body_poses"):
            lib.cubix_body_poses.argtypes = [c.c_void_p, c.c_char_p, c.c_void_p, c.c_int32]
            lib.cubix_body_poses.restype = c.c_int32
        self.advance = lib.cubix_step
        self.handle = lib.cubix_create(
            os.fsencode(scene), "\n".join(self.task.joints).encode(), worlds
        )
        if not self.handle:
            raise ValueError("Cannot load scene or resolve task joints")
        self._close = weakref.finalize(self, lib.cubix_close, self.handle)

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Return actuator `(low, high)` bounds in radians (ABI v2, falling back to task bounds)."""
        with self.lock:
            if not self._close.alive:
                raise RuntimeError("Closed environment")
            if self.abi_version >= 2 and hasattr(self._lib, "cubix_joint_limits"):
                n = self.shape[1]
                low = np.empty(n, dtype=np.float32)
                high = np.empty(n, dtype=np.float32)
                if self._lib.cubix_joint_limits(self.handle, low.ctypes.data, high.ctypes.data, n) == 0:
                    return low, high
            return np.asarray(self.task.low, dtype=np.float32), np.asarray(self.task.high, dtype=np.float32)

    def body_poses(self, names: list[str] | tuple[str, ...]) -> np.ndarray:
        """Read description-frame body poses `[worlds, bodies, 7]` (`xyz + wxyz`) via C ABI v2."""
        if not names:
            raise ValueError("Provide at least one body name")
        with self.lock:
            if not self._close.alive:
                raise RuntimeError("Closed environment")
            if self.abi_version < 2 or not hasattr(self._lib, "cubix_body_poses"):
                raise RuntimeError("libCubixSteel ABI v2 required for body_poses; rebuild with scripts/build-runtime.sh")
            out = np.empty((self.shape[0], len(names), 7), dtype=np.float32)
            encoded = "\n".join(names).encode("utf-8")
            status = self._lib.cubix_body_poses(self.handle, encoded, out.ctypes.data, out.size)
            if status:
                raise ValueError(f"Failed to read body poses (status {status})")
            return out

    def _read(self, action=None):
        if not self._close.alive:
            raise RuntimeError("Closed environment")
        out = np.empty(self.shape, dtype=np.float32)
        ptr = None if action is None else action.ctypes.data
        if self.advance(self.handle, ptr, out.ctypes.data, out.size):
            raise ValueError("Steel step failed. Check joint limits and reset")
        return out

    def reset(self, seed=None):
        with self.lock:
            goals = self.task.goals(self.shape[0], self.seed if seed is None else seed)
            q = self._read()
            self.goals = goals
            self.steps = 0
            self.streak = np.zeros(self.shape[0], dtype=int)
            return q

    def step(self, actions):
        with self.lock:
            if self.steps >= self.task.horizon:
                raise RuntimeError("Call reset before stepping")
            a = np.require(actions, dtype=np.float32, requirements=["C", "A"])
            if a.shape != self.shape or not np.isfinite(a).all():
                raise ValueError("Invalid actions")
            q = self._read(a)
            self.steps += 1
            error = np.abs(q - self.goals)
            self.streak = (self.streak + 1) * (error <= self.task.tolerance_rad).all(1)
            done = np.full(self.shape[0], self.steps == self.task.horizon)
            success = done & (self.streak >= self.task.hold_frames)
            return q, -error.mean(1), done, np.zeros_like(done), {"success": success}

    def close(self):
        with self.lock:
            self._close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
