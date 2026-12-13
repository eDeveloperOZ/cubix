"""Compare independent training runs, separately from same-weight inference."""

from pathlib import Path
import sys
import numpy as np
from check_native_artifacts import read


def one(root, name):
    (path,) = list(root.rglob(name))
    return path


def compare(native, original):
    for name in ["Imitation", "RL"]:
        for mode in ["train", "evaluation"]:
            stem = f"{name}-{mode}"
            a = read(one(native, stem + ".safetensors"))
            with np.load(one(original, stem + ".npz"), allow_pickle=False) as b:
                np.testing.assert_array_equal(a["goal"], b["goal"])
                np.testing.assert_array_equal(a["success"], b["success"])
                for key in ["q", "action", "reward"]:
                    delta = float(np.max(np.abs(a[key] - b[key])))
                    print(stem, key, delta)
                    assert delta <= 1e-5


def weights(native, original):
    for filename in ["xy", "vision", "Trajectory", "Placement", "RL", "Imitation"]:
        if not list(native.rglob(filename + ".safetensors")):
            continue
        a, b = [
            read(one(path, filename + ".safetensors")) for path in [native, original]
        ]
        assert set(a) == set(b)
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1e-5, rtol=0)
        print(
            filename,
            "weight max absolute differences",
            {k: float(np.max(np.abs(a[k] - b[k]))) for k in a},
        )


if __name__ == "__main__":
    native, original = map(Path, sys.argv[1:])
    weights(native, original)
    if list(native.rglob("RL.safetensors")):
        compare(native, original)
