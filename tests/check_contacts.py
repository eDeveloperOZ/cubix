"""Reproducible SO-101 contact probes using the Studio catalog and joint units."""

import json
import math
from pathlib import Path
import sys

import numpy as np

from cubix.kinematics import build, model, upright_pose, vec
from cubix.tabletop import assess, interpolate

SCENE = Path("examples/tabletop/scene.xml")


def plans(folder):
    limits = np.array(
        [vec(j.get("range")) for j in model(SCENE).findall(".//worldbody//joint")[:5]]
    ).T

    def vertical(x, z):
        return np.r_[upright_pose(SCENE, [x, 0.075, z], [0, 0, 0, 1.45, 0], limits), 0]

    def sweep(*keys):
        times, targets = zip((0, np.zeros(6)), *keys)
        return interpolate(times, np.array(targets), 30)

    above = vertical(0.215, 0.084)
    inside = vertical(0.215, 0.027)
    bottom = vertical(0.215, 0.0145)
    pushed = vertical(0.184, 0.027)
    palm = [-0.35, 0.8, 0.6, -1.4, 0.05, 0]
    wrist = [-0.35, 0.99, 0.04, -1.03, 0.05, 0]
    trials = [
        sweep((4, np.zeros(6))),
        sweep((1.4, above), (2.4, inside), (4, inside)),
        sweep((1.4, above), (2.4, inside), (3.2, bottom), (4, bottom)),
        sweep(
            (1.4, vertical(0.126, 0.084)),
            (2.3, vertical(0.126, 0.027)),
            (3.5, pushed),
            (4, pushed),
        ),
        sweep((1.4, [-0.35, 0.5, 0.6, -1.1, 0.05, 0]), (3.2, palm), (4, palm)),
        sweep((1.4, [-0.35, 0.5, 0.04, -0.54, 0.05, 0]), (3.2, wrist), (4, wrist)),
    ]
    keys = build(SCENE)["keyframes"]
    grasp = interpolate(
        [k["time"] for k in keys], np.array([k["joints"] for k in keys]), 30
    )
    for name, actions in (
        ("probes", np.stack(trials, axis=1)),
        ("grasp", grasp[:, None]),
    ):
        (folder / f"{name}.json").write_text(json.dumps(dict(actions=actions.tolist())))


def report(file):
    from contact_geometry import overlaps

    print(file.name)
    results = []
    for i, rows in enumerate(zip(*json.loads(file.read_text()), strict=True)):
        bodies = np.array([r["bodies"] for r in rows])
        assert np.isfinite(bodies).all()
        bowl = bodies[:, -1, :3] * 1000
        displacement = np.linalg.norm(bowl[:, :2] - bowl[0, :2], axis=1)
        hits = sum(bool(r["pairs"]) for r in rows)
        parts = {p for r in rows for p in r["pairs"]}
        depth = max(r["depthMM"] for r in rows)
        visual = overlaps(SCENE, bodies)
        print(
            f"world {i} | contacts {hits} | peak XY {displacement.max():.3f} mm "
            f"| peak depth {depth:.3f} mm | STL {visual.max():.3f} mm "
            f"| samples over 0.5 mm {(visual > 0.5).sum()} | {sorted(parts)}"
        )
        results.append((parts, displacement, visual, depth, bodies))
    return results


def audit_probes(file, legacy=False):
    from scipy.spatial.transform import Rotation

    data = report(file)
    assert len(data) == 6
    for parts, motion, visual, depth, bodies in data:
        assert len(bodies) == 121
        if not legacy:
            assert visual.max() < 0.5 and depth < 1.0
    for parts, motion, *_ in data[:2]:
        assert not parts and motion.max() < 0.1

    # Compare the bottom face center of the fixed pad to the bowl origin in mm.
    def tip(i):
        hand, bowl = data[i][-1][-1, [4, -1]]
        center = Rotation.from_quat(hand[3:]).apply([-12, -0.22, -105])
        return (hand[:3] - bowl[:3]) * 1000 + center

    print("Pad tip relative to bowl (mm)", tip(1), tip(2))
    assert np.linalg.norm(tip(1)[:2]) < 26 and 8 < tip(1)[2] < 18
    assert "fixed_pad/bowl_bottom" in data[2][0] and 4 < tip(2)[2] < 7
    assert data[3][1][-1] > 20
    if legacy:
        assert all(data[i][2].max() > 1 for i in (3, 4, 5))
        assert not data[5][0]
    else:
        for index, part in enumerate(["moving_shank", "palm", "wrist_"], 3):
            assert any(
                p.startswith(part) and "/bowl_wall_" in p for p in data[index][0]
            )
    return data


def audit_grasp(file):
    rows = [f[0] for f in json.loads(file.read_text())]
    assert len(rows) == 249
    cube = np.array([r["bodies"][-2][:3] for r in rows])
    bowl = np.array([r["bodies"][-1][:3] for r in rows])
    contacts = np.array(
        [
            [
                "gripper" in r["cubeLinks"],
                "moving_jaw_so101_v1" in r["cubeLinks"],
                "Worktable" in r["cubeLinks"],
                "bowl" in r["cubeLinks"],
                "Worktable" in r["bowlLinks"],
            ]
            for r in rows[1:]
        ]
    )
    task = json.loads(SCENE.with_name("task.json").read_text())
    keys = build(SCENE)["keyframes"]
    start = next(i for i, k in enumerate(keys) if k["phase"] == "Release")
    release = math.ceil(task["fps"] * keys[start - 1]["time"])
    result = assess(task, cube, bowl, contacts, release)
    print(
        "Grasp",
        result,
        "settled cube relative to bowl (mm)",
        (cube[-1] - bowl[-1]) * 1000,
    )
    assert result["success"]
    assert all(set(r["cubeLinks"]) == {"bowl"} for r in rows[-30:])
    assert np.ptp((cube - bowl)[-30:], axis=0).max() < 0.001


def audit(folder):
    live = audit_probes(folder / "live.json")
    audit_grasp(folder / "grip.json")
    if (folder / "old").is_dir():
        audit_probes(folder / "old.json", legacy=True)
        upgraded = audit_probes(folder / "upgraded.json")
        for current, copy in zip(live, upgraded, strict=True):
            np.testing.assert_allclose(current[-1], copy[-1], atol=1e-6)

        def load(scene, file):
            return json.loads((folder / scene / file).read_text())

        assert load("old", "editor.json") == load("upgraded", "editor.json")
        for name in ("old", "current", "upgraded"):
            scene = load(name, "scene.json")
            assert len(scene["shapes"]) == (28 if name == "old" else 44)
    print("Contact checks passed")


if __name__ == "__main__":
    {"plans": plans, "report": report, "audit": audit}[sys.argv[1]](Path(sys.argv[2]))
