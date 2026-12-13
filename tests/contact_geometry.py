"""Independent visual overlap estimate in the moving bowl's local frame."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from cubix.kinematics import model, vec


@lru_cache
def vertices(scene, body):
    """Read the unscaled binary STL vertices used by the rendered links, in mm."""
    parts = []
    for geom in model(scene).findall(f".//body[@name='{body}']/geom[@type='mesh']"):
        triangles = np.fromfile(
            scene.parent / "assets" / (geom.get("mesh") + ".stl"),
            dtype=[("normal", "<3f"), ("xyz", "<f4", (3, 3)), ("flags", "<u2")],
            offset=84,
        )
        points = np.unique(triangles["xyz"].reshape(-1, 3), axis=0)
        rotation = Rotation.from_quat(vec(geom.get("quat")), scalar_first=True)
        parts.append(rotation.apply(points) + vec(geom.get("pos")))
    return np.vstack(parts) * 1000


@lru_cache
def section(scene):
    lines = (scene.parent / "assets/bowl.obj").read_text().splitlines()
    points = np.array([vec(line[2:]) for line in lines if line.startswith("v ")])
    return points[(points[:, 0] >= 0) & (points[:, 1] == 0)][:, [0, 2]] * 1000


def penetration(points, profile):
    """Peak interior distance to the revolved OBJ profile (ignore the rotation axis)."""
    r = np.hypot(points[:, 0], points[:, 1])
    z = points[:, 2]
    keep = (z > 0) & (z < profile[:, 1].max()) & (r < profile[:, 0].max())
    if not keep.any():
        return 0.0
    r, z = r[keep], z[keep]
    inside = np.zeros(len(r), dtype=bool)
    distance = np.full(len(r), np.inf)
    for (x, y), (u, v) in zip(profile, profile[1:]):
        dx, dy = u - x, v - y
        if dy:
            inside ^= ((y > z) != (v > z)) & (r < x + (z - y) * dx / dy)
        t = np.clip(((r - x) * dx + (z - y) * dy) / (dx**2 + dy**2), 0, 1)
        distance = np.minimum(distance, np.hypot(r - x - dx * t, z - y - dy * t))
    return float(distance[inside].max(initial=0))


def overlaps(scene, bodies):
    """bodies[frame, link, xyz + xyzw] as measured, including the free bowl."""
    bowl_inv = Rotation.from_quat(bodies[:, -1, 3:]).inv()
    profile = section(scene)
    result = np.zeros(len(bodies))
    for i, name in enumerate(
        ["upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"], 1
    ):
        points = vertices(scene, name)
        center = (points.max(0) + points.min(0)) / 2
        radius = np.linalg.norm(points - center, axis=1).max()
        rot = bowl_inv * Rotation.from_quat(bodies[:, i, 3:])
        origin = bowl_inv.apply(bodies[:, i, :3] - bodies[:, -1, :3]) * 1000
        centers = origin + rot.apply(center)
        for frame in np.where(centers[:, 2] < radius + profile[:, 1].max())[0]:
            if np.linalg.norm(centers[frame, :2]) <= radius + profile[:, 0].max():
                cloud = rot[frame].apply(points) + origin[frame]
                result[frame] = max(result[frame], penetration(cloud, profile))
    return result
