"""Recorded wrist input, identical bytes. Time preprocessing without disk reads."""

from pathlib import Path
import subprocess
import sys
import time
import av
import numpy as np


def reference(frame):
    image = frame[:, :, :3][:, :, ::-1]
    return (
        image.reshape(18, 20, 32, 20, 3).mean(axis=(1, 3), dtype="f").reshape(-1) / 255
    )


def compare(path):
    with av.open(str(path)) as source:
        frame = next(source.decode(video=0)).to_ndarray(format="bgra")
    assert frame.shape == (360, 640, 4)
    timings = []
    for _ in range(105):
        start = time.perf_counter_ns()
        output = reference(frame)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    result = subprocess.run(
        [".build/release/RuntimeChecks", "--pixels"],
        input=frame.tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    actual = np.frombuffer(result.stdout, dtype="<f4")
    np.testing.assert_array_equal(actual, output)
    print(
        "NumPy p50 p95 ms", np.quantile(timings[5:], [0.5, 0.95], method="inverted_cdf")
    )
    print("All", len(output), "features match")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
