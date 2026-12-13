"""Compare a native rollout to the corresponding Python trace on the same reset."""

from pathlib import Path
import sys

import numpy as np

from check_native_artifacts import read


def compare(native, reference):
    a = read(native)
    with np.load(reference, allow_pickle=False) as b:
        np.testing.assert_array_equal(a["success"], b["success"])
        for name in ["goal", "xy_mm", "candidates_mm", "release_mm"]:
            if name in a:
                np.testing.assert_allclose(a[name], b[name], atol=1e-5, rtol=0)
        differences = {}
        for name in ["q", "action", "reward"]:
            np.testing.assert_allclose(a[name], b[name], atol=1e-5, rtol=0)
            differences[name] = float(np.max(np.abs(a[name] - b[name])))
        print(native.stem, differences)


if __name__ == "__main__":
    native, original = map(Path, sys.argv[1:])
    if native.is_file():
        compare(native, original)
    else:
        files = sorted(native.glob("placement-round-*.safetensors"))
        assert files and len(files) == len(list(original.glob("placement-round-*.npz")))
        for path in [*files, native / "Placement-evaluation.safetensors"]:
            compare(path, original / (path.stem + ".npz"))
