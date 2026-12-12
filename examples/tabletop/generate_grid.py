"""Regenerate the paired IK training grid with SciPy, offline."""

import itertools
import json
from functools import lru_cache
import plan

if __name__ == "__main__":
    plan.ET.parse = lru_cache(None)(plan.ET.parse)
    grid = list(itertools.product(range(190, 241, 12), range(-85, -24, 15)))
    # A separate permutation keeps both full XY grids and varies transfer distance.
    bowl = list(itertools.product(range(190, 241, 12), range(65, 106, 10)))
    rows = []
    for i, cube in enumerate(grid):
        target = bowl[(i * 7 + 3) % len(bowl)]
        frame = plan.build([x / 1000 for x in cube], [x / 1000 for x in target])[
            "keyframes"
        ]
        rows.append({"mm": [*cube, *target], "q": [k["joints"] for k in frame]})
    path = plan.DIRECTORY / "grid.json"
    path.write_text(
        "[\n"
        + ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
        + "\n]\n"
    )
