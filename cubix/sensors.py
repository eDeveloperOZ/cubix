"""Versioned multi-sensor contracts matching `CubixRuntime/Sensor.swift`."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np


class SensorKind(str, Enum):
    RGB_GRID = "rgb_grid"
    DEPTH_GRID = "depth_grid"
    JOINTS = "joints"
    JOINT_VELOCITIES = "joint_velocities"
    OBJECT_POSES = "object_poses"
    CONTACTS = "contacts"


@dataclass(frozen=True)
class SensorChannel:
    id: str
    kind: SensorKind
    width: int
    version: int = 1

    def __post_init__(self) -> None:
        if not self.id or self.width <= 0 or self.version < 1:
            raise ValueError("Invalid sensor channel")


class ObservationSchema:
    """Ordered schema assembling and slicing typed pre-step sensor channels."""

    def __init__(self, channels: list[SensorChannel], version: int = 1):
        if version < 1 or not channels or len({c.id for c in channels}) != len(channels):
            raise ValueError("Invalid observation schema")
        self.version = int(version)
        self.channels = tuple(channels)

    @property
    def total_width(self) -> int:
        return sum(c.width for c in self.channels)

    def assemble(self, values: dict[str, np.ndarray | list[float]]) -> np.ndarray:
        parts = []
        for ch in self.channels:
            if ch.id not in values:
                raise ValueError(f"Missing sensor channel: {ch.id}")
            vec = np.asarray(values[ch.id], dtype=np.float32).reshape(-1)
            if vec.shape != (ch.width,) or not np.isfinite(vec).all():
                raise ValueError(f"Invalid vector for channel {ch.id}")
            parts.append(vec)
        return np.concatenate(parts, axis=0)

    def slice(self, flat: np.ndarray, channel_id: str) -> np.ndarray:
        arr = np.asarray(flat, dtype=np.float32).reshape(-1)
        if arr.shape != (self.total_width,) or not np.isfinite(arr).all():
            raise ValueError("Invalid observation vector size")
        offset = 0
        for ch in self.channels:
            if ch.id == channel_id:
                return arr[offset : offset + ch.width].copy()
            offset += ch.width
        raise ValueError(f"Unknown channel: {channel_id}")


class ImageSensor(Protocol):
    def observe(self, frame: np.ndarray) -> np.ndarray: ...


class RGBGridSensor:
    """20x20 mean-pooled RGB sensor (640x360 BGRA8 top-first -> 18x32x3 Float32 HWC)."""

    channel_width = 18 * 32 * 3

    def observe(self, bgra: np.ndarray) -> np.ndarray:
        arr = np.asarray(bgra, dtype=np.uint8)
        if arr.shape != (360, 640, 4):
            raise ValueError("Expected 360x640x4 BGRA8 frame")
        rgb = arr[:, :, :3][:, :, ::-1]
        return rgb.reshape(18, 20, 32, 20, 3).mean(axis=(1, 3), dtype=np.float32).reshape(-1) / np.float32(255.0)


class RGBFrameSensor:
    """Exact 8x8 box-averaged RGB8 sensor (640x360 BGRA8 top-first -> 45x80x3 UInt8 HWC).

    Uses integer floor division (`sum >> 6`) for bit-for-bit parity with `CubixRuntime.RGBFrame`.
    """

    height = 45
    width = 80
    byte_count = height * width * 3

    def observe(self, bgra: np.ndarray) -> np.ndarray:
        arr = np.asarray(bgra, dtype=np.uint8)
        if arr.shape != (360, 640, 4):
            raise ValueError("Expected 360x640x4 BGRA8 frame")
        rgb = arr[:, :, 2::-1].astype(np.uint32)
        blocks = rgb.reshape(self.height, 8, self.width, 8, 3)
        return (blocks.sum(axis=(1, 3)) >> 6).astype(np.uint8)


class DepthGridSensor:
    """20x20 mean-pooled normalized depth sensor matching `CubixRuntime.DepthGrid`."""

    channel_width = 18 * 32

    def __init__(self, min_meters: float = 0.05, max_meters: float = 2.0):
        if (
            not np.isfinite(min_meters)
            or not np.isfinite(max_meters)
            or min_meters < 0
            or max_meters <= min_meters
        ):
            raise ValueError("Invalid depth range")
        self.min_meters = float(min_meters)
        self.max_meters = float(max_meters)

    def observe(self, depth: np.ndarray) -> np.ndarray:
        arr = np.asarray(depth, dtype=np.float32)
        if arr.shape != (360, 640):
            raise ValueError("Expected 360x640 Float32 depth frame")
        valid = np.isfinite(arr) & (arr > 0)
        clamped = np.where(valid, np.clip(arr, self.min_meters, self.max_meters), self.max_meters).astype(np.float32)
        means = clamped.reshape(18, 20, 32, 20).mean(axis=(1, 3), dtype=np.float32).reshape(-1)
        return (means - np.float32(self.min_meters)) / np.float32(self.max_meters - self.min_meters)


@dataclass(frozen=True)
class MultiCameraObservation:
    joints: np.ndarray
    cameras: dict[str, np.ndarray]
    simulation_time: float = 0.0

    def __post_init__(self) -> None:
        if self.joints.ndim != 1 or self.joints.size == 0 or not np.isfinite(self.joints).all():
            raise ValueError("Invalid joints in MultiCameraObservation")
        if not self.cameras or not np.isfinite(self.simulation_time) or self.simulation_time < 0:
            raise ValueError("Invalid cameras or simulation_time")
        for key, feat in self.cameras.items():
            if not key or feat.size == 0 or not np.isfinite(feat).all():
                raise ValueError(f"Invalid camera features for {key}")
