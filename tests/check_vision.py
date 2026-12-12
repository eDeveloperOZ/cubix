"""Evaluate the vision estimates on the true held-out layouts in a separate process."""

import sys
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import av
from cubix.workspace import evaluate
from cubix.video import KEY


def check(run):
    report = json.loads((run / "vision-results.json").read_text())
    truth = report["mm"]
    observed = [
        [*pred, *p[2:]] for pred, p in zip(report["predicted"], truth, strict=True)
    ]
    assert len(truth) == 16
    for dataset in (run / "datasets").iterdir():
        meta = json.loads((dataset / "meta/info.json").read_text())
        if KEY not in meta["features"]:
            continue
        path = dataset / meta["video_path"].format(
            video_key=KEY, chunk_index=0, file_index=0
        )
        with av.open(str(path)) as stream:
            stamps = [float(f.pts * f.time_base) for f in stream.decode(video=0)]
        rows = pq.read_table(dataset / "data")
        assert len(stamps) == len(rows) == 248
        np.testing.assert_allclose(
            stamps, rows["timestamp"].to_numpy(), rtol=0, atol=1e-5
        )
        print("Aligned 248 pre-action images", flush=True)
        break
    else:
        raise AssertionError("Missing wrist recording")
    results = evaluate(Path("examples/tabletop"), run, truth, observations=observed)
    print("Vision success", sum(r["success"] for r in results), "/", len(results))
    assert all(r["success"] for r in results)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
