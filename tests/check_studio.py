"""Compare a saved Studio episode with a batch that includes its initial layout."""

import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


def check(dataset, batch):
    score = json.loads((dataset / "meta/cubix.json").read_text())
    assert score["model"] == "XY" and score["success"]
    table = pq.read_table(dataset / "data").sort_by("index")
    assert table["next.success"][-1].as_py()
    with np.load(batch / "xy.npz", allow_pickle=False) as data:
        matches = np.flatnonzero((data["initial_mm"] == score["mm"]).all(axis=1))
        assert len(matches) == 1, "Choose a batch containing this layout once"
        index = matches[0]
        for key, name in [
            ("action", "action"),
            ("observation.state", "q"),
            ("observation.environment_state", "position"),
        ]:
            measured = np.asarray(table[key].to_pylist(), dtype="f")
            expected = data[name][: len(data["action"]), index].reshape(
                len(data["action"]), -1
            )
            np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-5)
            print(
                key, "maximum absolute difference", np.max(np.abs(measured - expected))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    check(args.dataset, args.batch)
