import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from cubix.catalog import prepare
from cubix.placement import assess, layouts

SCENE = Path(__file__).parents[1] / "examples/tabletop/scene.xml"


def setup():
    def item(id, x, y, half, **kwargs):
        return dict(
            id=id,
            name="same",
            position=[x, y, 0.3],
            rotationDegrees=[0] * 3,
            support="table",
            halfFootprint=[half, half],
            **kwargs,
        )

    entities = [
        dict(
            id="table",
            kind="table",
            position=[0, 0, 0],
            rotationDegrees=[0] * 3,
            halfFootprint=[0.38, 0.26],
        ),
        item("a", 0, 0, 0, kind="robot", fixedBase=True),
        item(
            "c",
            0.215,
            -0.046,
            0.015,
            kind="object",
            fixedBase=False,
            boxSize=[0.03] * 3,
        ),
        item("b", 0.215, 0.075, 0.056, kind="object"),
        item("other", 0.075, 0.145, 0.056, kind="object"),
    ]
    goal = dict(
        arm="a",
        object="c",
        destination="b",
        cubeX=0,
        cubeY=7,
        goalX=8,
        goalY=0,
        seed=43,
    )
    return entities, goal


def test_seeded_resets_are_relative_and_color_independent():
    entities, goal = setup()
    points, shifts = layouts(entities, goal, 8, 1, True)
    assert np.all(shifts[:, [0, 3]] == 0)
    assert np.all(abs(shifts[:, 1]) <= 7) and np.all(abs(shifts[:, 2]) <= 8)
    assert np.all(np.ptp(shifts[:, [1, 2]], axis=0) > 0)
    assert not np.array_equal(points, layouts(entities, goal, 8, 2, True)[0])
    assert not np.array_equal(
        points, layouts(entities, dict(goal, seed=50), 8, 1, True)[0]
    )
    for item in entities:
        item["name"] = "renamed"
        item["color"] = [0, 1, 0]
        item["position"][0] += 0.5
    np.testing.assert_allclose(points, layouts(entities[::-1], goal, 8, 1, True)[0])
    np.testing.assert_allclose(
        layouts(entities, goal, 1, 0, False)[0], [[215, -46, 215, 75]]
    )
    np.testing.assert_allclose(
        layouts(entities, dict(goal, destination="other"), 1, 0, False)[0],
        [[215, -46, 75, 145]],
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(goalX=51),
        dict(destination="c"),
        dict(object="missing"),
        dict(cubeY=35, goalY=30),
    ],
)
def test_bad_resets(change):
    items, goal = setup()
    with pytest.raises(ValueError):
        layouts(items, dict(goal, **change), 4, 1, True)


def test_reject_table_edge_and_other_objects():
    items, goal = setup()
    items[3]["position"][0] = 0.32
    with pytest.raises(ValueError, match="table edge"):
        layouts(items, goal, 4, 1, True)
    items[3]["position"] = items[4]["position"]
    with pytest.raises(ValueError, match="other objects"):
        layouts(items, goal, 4, 1, True)


def test_placement_requires_real_grasp_release_and_settling():
    s = np.zeros((249, 8, 9))
    s[0, :, 2] = 0.015
    s[100, :, 2] = 0.06
    s[100, :, 6] = 1
    s[-15:, :, 2] = 0.02
    s[-15:, :, 7:] = 1
    s[100, 1, 6] = 0  # never held
    s[100, 2, 2] = 0.03  # insufficient lift
    s[-15, 3, 7] = 0  # still touches gripper
    s[-15:, 4, 0] = 0.013
    s[-15:, 5, 2] = 0.043  # on rim
    s[-1, 6, 3] = 0.004  # container still sliding
    s[-1, 7, 8] = 0  # container tipped
    ok, reward = assess(s, 15)
    assert ok.tolist() == [True] + [False] * 7
    assert reward[0] > max(reward[1:])


def test_catalog_is_independent_and_uses_the_same_gripper(tmp_path):
    prepare(SCENE, tmp_path)
    arm = ET.parse(tmp_path / "base.xml")
    bowl = ET.parse(tmp_path / "bowl.xml")
    assert [b.get("name") for b in arm.findall("worldbody/body")] == ["base"]
    assert arm.find("worldbody/body").get("pos") == "0 0 0"
    assert len(arm.findall("actuator/position")) == 6
    for pad in ("fixed_pad", "moving_pad"):
        path = f".//geom[@name='{pad}']"
        assert arm.find(path).attrib == ET.parse(SCENE).find(path).attrib
    assert bowl.find("actuator") is None
    assert len(bowl.findall("worldbody/body")) == 1
    assert bowl.find("worldbody/body/freejoint").get("name") == "bowl_free"
    assert (tmp_path / "assets/bowl.obj").exists()


def test_motion_matches_reference():
    pytest.importorskip("scipy")
    from cubix.kinematics import build

    demo = json.loads(SCENE.with_name("keyframes.json").read_text())
    frames = build(SCENE, [0.215, -0.044], [0.215, 0.075])["keyframes"]
    assert [f["time"] for f in frames] == demo["times"]
    np.testing.assert_allclose(
        [f["joints"] for f in frames], demo["plans"]["2"], atol=1e-6
    )


@pytest.fixture
def placement_project(tmp_path):
    from uuid import uuid4
    from cubix.placement import JOINTS
    from cubix.worlds import Experiment

    items, goal = setup()
    folder = tmp_path / str(uuid4()).upper()
    folder.mkdir()
    (folder / "scene.bin").write_bytes(b"")
    (folder / "editor.json").write_text(json.dumps({"entities": items}))
    for key, label in (("b", "bowl_free"), ("other", "tray_free")):
        (folder / f"{key}.json").write_text(json.dumps({"joints": {"label": [label]}}))
    experiment = Experiment(tmp_path, model=SCENE)

    def call(op, **args):
        return experiment.dispatch(dict(op=f"world.{op}", project=folder.name, **args))

    def configure(p):
        return call(
            "configure",
            task=dict(
                placement=p,
                instruction="place inside",
                target=[0] * 6,
                tolerance=0.05,
                horizon=248,
                hold=15,
            ),
        )

    config = dict(joints=JOINTS, bounds=[[-2, 2]] * 6)
    call("open", **config)
    return experiment, call, configure, goal, config


def test_live_rgb_scores_placement_without_script(placement_project, monkeypatch):
    experiment, call, configure, goal, _ = placement_project
    configure(goal)
    monkeypatch.setattr("cubix.rgb_policy.load", lambda *_: ("scene", None))
    assert call("rgbLoad")["camera"] == "scene"
    samples = np.zeros((249, 1, 9))
    samples[:, 0, [0, 1, 3, 4]] = [0.215, -0.046, 0.215, 0.075]
    result = call(
        "finish", q=np.zeros((249, 1, 6)), action=np.zeros((248, 1, 6)), samples=samples
    )
    assert result["success"] == 0
    with np.load(experiment.run / "RGB-evaluation.npz") as data:
        np.testing.assert_allclose(data["xy_mm"], [[215, -46, 215, 75]])


def test_goal_checkpoint_tracks_instance_and_ranges(placement_project):
    experiment, call, configure, goal, config = placement_project
    assert configure(goal)["policies"] == []
    assert experiment.placement.release_z == 0.066
    path = experiment.run
    (path / "Placement.safetensors").touch()
    assert call("open", **config)["policies"] == ["Placement"]
    assert configure(dict(goal, destination="other"))["policies"] == []
    assert experiment.placement.release_z == 0.042
    assert configure(dict(goal, cubeX=1))["policies"] == []
    assert configure(goal)["policies"] == ["Placement"]
    assert experiment.run == path


def test_scene_asset_names_do_not_identify_roles():
    items, goal = setup()
    items[3]["name"] = "Cube"
    items[2]["name"] = "Bowl"
    points, _ = layouts(items, goal, 1, 1, False)
    np.testing.assert_allclose(points, [[215, -46, 215, 75]])
    items[2]["rotationDegrees"] = [0, 0, 45]
    with pytest.raises(ValueError, match="unrotated"):
        layouts(items, goal, 1, 1, False)
