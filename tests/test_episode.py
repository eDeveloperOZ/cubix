"""Optional NPZ metadata stays readable without a simulation or a conversion."""

import json

import numpy as np

from cubix.adapter import main


def test_episode_details(tmp_path, capsys):
    path = tmp_path / "demo-old.npz"
    np.savez_compressed(
        path,
        action=np.zeros((60, 1, 6)),
        camera="wrist_old",
        manual=True,
        success=[False],
    )
    before = path.read_bytes()
    main("episode", path)
    assert json.loads(capsys.readouterr().out) == {
        "camera": "wrist_old",
        "manual": True,
        "passed": False,
        "frames": 60,
    }
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
