"""Reading older native overrides must leave project fingerprints unchanged."""

import json
from pathlib import Path

import pytest

from cubix.steel import _compatible_options, _load_scene


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"frictionModel": "newtonFixedNormal"}, "patch"),
        ({"frictionModel": "newtonFixedNormal", "contactCompliance": True}, "point"),
        (
            {"frictionModel": "newtonFixedNormal", "authoredFrictionAnchorBeta": 0},
            "point",
        ),
        ({"frictionModel": "newtonCoulombNewton"}, "coulombNewton"),
        ({"frictionModel": "point"}, "point"),
    ],
)
def test_load_native_options(tmp_path, settings, expected):
    doc = {"steel_metal_solver": settings, "fps": 60}
    before = json.dumps(doc)
    (tmp_path / "scene.json").write_text(before)
    (tmp_path / "scene.bin").write_bytes(b"geometry")

    def load(path):
        root = Path(path)
        assert (root / "scene.bin").read_bytes() == b"geometry"
        parsed = json.loads((root / "scene.json").read_text())
        assert parsed["fps"] == 60
        assert parsed["steel_metal_solver"]["frictionModel"] == expected
        assert "authoredFrictionAnchorBeta" not in parsed["steel_metal_solver"]
        return root

    folder = _load_scene(load, tmp_path, doc)
    if expected == settings["frictionModel"]:
        assert folder == tmp_path
    else:
        assert not folder.exists()
    assert json.dumps(doc) == before == (tmp_path / "scene.json").read_text()


def test_no_silent_custom_friction_fallback(tmp_path):
    opts = {"frictionModel": "newtonFixedNormal", "authoredFrictionAnchorBeta": 0.1}
    with pytest.raises(ValueError, match="friction anchor"):
        _load_scene(None, tmp_path, {"steel_metal_solver": opts})


@pytest.mark.parametrize(
    "case", json.loads(Path(__file__).with_name("steel_options.json").read_text())
)
def test_shared_steel_options(case):
    if "expected" in case:
        assert _compatible_options(case["options"]) == case["expected"]
    else:
        with pytest.raises(ValueError, match="Unsupported legacy"):
            _load_scene(None, None, {"steel_metal_solver": case["options"]})
