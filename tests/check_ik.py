"""Read RuntimeChecks output. No simulation or Metal required."""

import json
import sys
import numpy as np
from cubix.kinematics import build

errors = []
for line in sys.stdin:
    if not line.startswith("[["):
        continue
    i = len(errors)
    data = json.loads(line)
    xy = np.array(data[0]) / 1000
    shift = np.random.default_rng([42, i // 8]).uniform(-8, 8, (4, 4))[i % 8 // 2]
    np.testing.assert_allclose(data[0], shift + [215, -46, 215, 75], atol=1e-12, rtol=0)
    oracle = build("examples/tabletop/scene.xml", xy[:2], xy[2:], release_z=data[1][0])
    errors.append(
        np.abs(
            np.array(data[2:]) - [row["joints"] for row in oracle["keyframes"]]
        ).max()
    )
assert len(errors) == 40 and max(errors) < 1e-5
print("40 planner comparisons, maximum error", max(errors), "rad")
