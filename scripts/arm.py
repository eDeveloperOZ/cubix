"""Extract the calibrated preset from the verified tabletop MJCF."""

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

root = Path(sys.argv[1])
scene = ET.parse(root / "scene.xml")
joints = json.loads((root / "task.json").read_text())["joints"]


def vector(element, key):
    return list(map(float, element.get(key).split()))


limits = [vector(scene.find(f".//joint[@name='{name}']"), "range") for name in joints]
(root / "limits.json").write_text(json.dumps(limits))
links = []
for name, bounds in zip(joints[:-1], limits[:-1], strict=True):
    body = scene.find(f".//joint[@name='{name}']/..")
    links.append(
        dict(
            position=vector(body, "pos"), quaternion=vector(body, "quat"), limits=bounds
        )
    )
(root / "arm.json").write_text(json.dumps(dict(links=links)))
