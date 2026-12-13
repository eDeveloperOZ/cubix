"""Audit an installed suite's outputs from a separate interpreter on the CPU."""

import json
from pathlib import Path
import sys

import av
import numpy as np
from check_native_artifacts import check

trial = Path(sys.argv[1])
for name in ["job", "standalone", "tray", "1", "reach", "reopen"]:
    root = trial / name
    if name in {"reach", "reopen"} and not root.exists():
        continue
    check(root)
    if name != "reopen":
        assert not list(root.rglob("*.npz")), name
        assert not list(root.rglob("*.parquet")), name

for name in ["tutorial", "camera", "feedback"]:
    root = trial / name
    result = json.loads((root / "latest.json").read_text())
    assert result["success"] and result["settled"]
    assert not (root / "datasets").exists()
    if name == "feedback":
        assert result["corrections"] > 0

with av.open(str(trial / "camera/wrist.mp4")) as video:
    stamps = [float(f.pts * f.time_base) for f in video.decode(video=0)]
np.testing.assert_allclose(stamps, np.arange(248) / 30, atol=1e-5, rtol=0)
print("Native tabletop scoring and 248 wrist timestamps passed")
