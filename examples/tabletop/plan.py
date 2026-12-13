"""Regenerate the tabletop fixture with the same IK as Studio."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from cubix import kinematics

DIRECTORY = Path(__file__).resolve().parent


def build(cube_xy=None, bowl_xy=None, yaw=0.0):
    return kinematics.build(DIRECTORY / "scene.xml", cube_xy, bowl_xy, yaw)


if __name__ == "__main__":
    task = json.loads((DIRECTORY / "task.json").read_text())
    # Generate a small reusable fixture, with no SciPy dependency at runtime.
    initial = ET.parse(DIRECTORY / "scene.xml").find(".//body[@name='cube']")
    x, y, _ = kinematics.vec(initial.get("pos"))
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
