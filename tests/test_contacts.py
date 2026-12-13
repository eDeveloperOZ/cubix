"""Catalog contracts independent of Metal."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from cubix.catalog import prepare

SCENE = Path(__file__).parents[1] / "examples/tabletop/scene.xml"


def test_analytic_contacts_survive_catalog_split(tmp_path):
    prepare(SCENE, tmp_path)
    arm = ET.parse(tmp_path / "base.xml")
    expected = {
        "upper_arm": {"upper_arm_shell", "upper_arm_back", "elbow_motor"},
        "lower_arm": {"lower_arm_shell", "lower_arm_back", "forearm_motor"},
        "wrist": {"wrist_pitch_shell", "wrist_motor"},
        "gripper": {"palm", "fixed_root", "fixed_shank", "fixed_back", "fixed_pad"},
        "moving_jaw_so101_v1": {
            "jaw_pivot",
            "moving_shank",
            "moving_back",
            "moving_pad",
        },
        "wrist_camera": {
            "camera_electronics_shell",
            "camera_case_shell",
            "camera_bracket_shell",
        },
    }
    for body, names in expected.items():
        for name in names:
            geom = arm.find(f".//body[@name='{body}']/geom[@name='{name}']")
            assert geom.get("type") in ("capsule", "box")
            for mask in ("contype", "conaffinity"):
                assert geom.get(mask, "1") == "1"


def test_free_bowl_has_an_open_mouth_and_continuous_rim(tmp_path):
    prepare(SCENE, tmp_path)
    bowl = ET.parse(tmp_path / "bowl.xml").find("worldbody/body")
    assert bowl.find("freejoint") is not None
    bottom = bowl.find("geom[@name='bowl_bottom']")
    assert bottom.get("type") == "cylinder"
    assert np.fromstring(bottom.get("size"), sep=" ") == pytest.approx([0.034, 0.0025])
    walls = [geom for geom in bowl.findall("geom") if geom.get("type") == "box"]
    assert len(walls) == 16
    for i, geom in enumerate(walls):
        center = np.fromstring(geom.get("pos"), sep=" ")
        angle = i * np.pi / 8
        np.testing.assert_allclose(
            center[:2], 0.0435 * np.array([np.cos(angle), np.sin(angle)]), atol=1e-8
        )
        half_depth, half_width, half_length = np.fromstring(geom.get("size"), sep=" ")
        w, x, y, z = np.fromstring(geom.get("quat"), sep=" ")
        cosine = 1 - 2 * (x * x + y * y)
        sine = np.sqrt(1 - cosine**2)
        height = half_length * cosine + half_depth * sine
        assert center[2] + height >= 0.0415 and center[2] - height < 0.005
        assert half_width >= (0.0435 + half_length * sine) * np.tan(np.pi / 16)
        assert 0.0435 + half_length * sine - half_depth * cosine > 0.05


def test_visual_distance_distinguishes_inner_space_and_floor():
    pytest.importorskip("scipy")
    from contact_geometry import penetration, section

    profile = section(SCENE)
    assert penetration(np.array([[0, 0, 20], [54, 0, 45]]), profile) == 0
    assert penetration(np.array([[0, 0, 3]]), profile) == pytest.approx(2)
    assert penetration(np.array([[52, 0, 39]]), profile) > 1
