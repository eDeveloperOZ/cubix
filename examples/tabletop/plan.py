"""Compute the calibrated SO-101 joint targets for the tabletop arrangement."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

DIRECTORY = Path(__file__).resolve().parent

MID = np.array([0.007, -0.00022, -0.091])


def vec(value):
    return np.fromstring(value, sep=" ")


def pose(q):
    position, rotation = np.zeros(3), Rotation.identity()
    body = ET.parse(DIRECTORY / "scene.xml").find(".//body[@name='base']")
    for name, angle in zip(
        ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper"], q
    ):
        body = body.find(f"body[@name='{name}']")
        position += rotation.apply(vec(body.get("pos")))
        rotation = (
            rotation
            * Rotation.from_quat(vec(body.get("quat")), scalar_first=True)
            * Rotation.from_rotvec([0, 0, angle])
        )
    return position, rotation


def upright_pose(target, seed, limits, yaw=0.0):
    def error(angles):
        position, rotation = pose(angles)
        pinch_point = position + rotation.apply(MID)
        return np.r_[
            (pinch_point - target) * 10.0,
            rotation.apply([0, 0, 1]) - [0, 0, 1],
            rotation.apply([1, 0, 0]) - [np.cos(yaw), np.sin(yaw), 0],
        ]

    solution = least_squares(error, seed, bounds=limits)
    if (
        np.linalg.norm(solution.fun[:3]) > 0.025
        or np.linalg.norm(solution.fun[3:]) > 0.06
    ):
        raise ValueError("Target out of reach; move the objects closer to the arm")
    return solution.x


def build(cube_xy=None, bowl_xy=None, yaw=0.0):
    scene = ET.parse(DIRECTORY / "scene.xml")

    def body(name):
        return vec(scene.find(f".//body[@name='{name}']").get("pos"))

    base = body("base")
    cube = (
        body("cube") if cube_xy is None else np.r_[cube_xy, base[2] + 0.0152]
    ) - base
    bowl = (body("bowl") if bowl_xy is None else np.r_[bowl_xy, base[2]]) - base
    joint_names = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    ]
    limits = np.array(
        [
            vec(scene.find(f".//joint[@name='{name}']").get("range"))
            for name in joint_names
        ]
    ).T
    # Clear the rim with the entire cube, then lower close to the bowl before opening.
    above_cube = [*cube[:2], 0.084]
    grip = [*cube[:2], cube[2] + 0.0014]
    above_bowl = [*bowl[:2], 0.084]
    # Clear the rim before opening. The bowl is fixed at its initial target XY.
    release = [*bowl[:2], 0.066]
    opened, closed = 0.70, -0.16
    seed = np.array([0, 0, 0, 1.45, 0])
    up_cube = upright_pose(above_cube, seed, limits, yaw)
    # Descend beside the cube first. A direct descent puts the fixed pad on
    # its top edge before the moving jaw can enclose it.
    side = cube[:2] - 0.009 * np.array([np.cos(yaw), np.sin(yaw)])
    outside = upright_pose([*side, 0.06], up_cube, limits, yaw)
    beside = upright_pose([*side, grip[2]], outside, limits, yaw)
    grip_cube = upright_pose(grip, up_cube, limits, yaw)
    up_bowl = upright_pose(above_bowl, up_cube, limits)
    over_bowl = upright_pose(release, up_bowl, limits)
    neutral = np.zeros(5)
    points = [
        (0, "Ready", neutral, 0),
        (0.5, "Open", neutral, opened),
        (1.45, "Approach", outside, opened),
        (2.25, "Lower", beside, opened),
        (2.8, "Align", grip_cube, opened),
        (3.4, "Grasp", grip_cube, closed),
        (3.7, "Grasp", grip_cube, closed),
        (4.444, "Lift", up_cube, closed),
        (4.692, "Hold", up_cube, closed),
        (5.622, "Carry", up_bowl, closed),
        (5.994, "Lower over bowl", over_bowl, closed),
        (6.366, "Release", over_bowl, opened),
        (6.583, "Release", over_bowl, opened),
        (7.203, "Retreat", up_bowl, opened),
        (8.25, "Complete", up_bowl, opened),
    ]
    result = dict(
        fps=30,
        substeps=16,
        iterations=48,
        keyframes=[
            dict(time=t, phase=phase, joints=np.round(np.r_[q, jaw], 8).tolist())
            for t, phase, q, jaw in points
        ],
    )
    return result


if __name__ == "__main__":
    task = json.loads((DIRECTORY / "task.json").read_text())
    # Generate a small reusable fixture, with no SciPy dependency at runtime.
    initial = ET.parse(DIRECTORY / "scene.xml").find(".//body[@name='cube']")
    x, y, _ = vec(initial.get("pos"))
    plans = {}
    for offset in task["train_y_mm"]:
        plan = build([x, y + offset / 1000])["keyframes"]
        plans[str(offset)] = [k["joints"] for k in plan]
    output = {
        "times": [k["time"] for k in plan],
        "phases": [k["phase"] for k in plan],
        "plans": plans,
    }
    (DIRECTORY / "keyframes.json").write_text(json.dumps(output, indent=2) + "\n")
