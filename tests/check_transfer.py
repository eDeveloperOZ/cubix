"""Replay previously saved tabletop models on the same calibration layout."""

import json
from pathlib import Path
import sys

import numpy as np
from cubix import tabletop, workspace

run = Path(sys.argv[1])
report = json.loads((run / "vision-results.json").read_text())
point = report["mm"][1]
visual = [*report["predicted"][1], *point[2:]]
xy = workspace.commands(Path("examples/tabletop"), run / "xy.safetensors", [point, visual])
tutorial = tabletop.predict(run / "transfer.safetensors", [0]).reshape(248, 6)
for name, commands in [("Transfer", tutorial), ("XY", xy[:, 0]), ("Vision", xy[:, 1])]:
    actual = np.array(json.loads((run / f"{name}-check.json").read_text()), dtype="f")
    assert actual.shape == commands.shape == (248, 6)
    print(name, "maximum command difference", np.abs(actual - commands).max())
    np.testing.assert_allclose(actual, commands, atol=1e-5, rtol=0)
