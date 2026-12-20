"""Tests for relative object poses, contact predicates, and multi-stage manipulation scoring."""

import json
import uuid

import numpy as np
import pytest

from cubix import objectives


def _entity_goal(entity_id, *, relative_to=None, require_contact=None):
    item = {
        "id": entity_id,
        "position": [0.2, 0.0, 0.35],
        "rotation": [180, 0, 0],
        "millimeters": 12,
        "degrees": 15,
        "matchRotation": True,
    }
    if relative_to is not None:
        item["relativeTo"] = relative_to
    if require_contact is not None:
        item["requireContact"] = require_contact
    return item


def test_validate_relative_and_contact_fields(tmp_path):
    project = tmp_path / str(uuid.uuid4()).upper()
    project.mkdir()
    (project / "editor.json").write_text(
        json.dumps(
            {
                "entities": [
                    {"id": "bowl", "kind": "object"},
                    {"id": "cube", "kind": "object"},
                    {"id": "table", "kind": "table", "fixedBase": True},
                ]
            }
        )
    )
    objectives.validate(
        project,
        [
            _entity_goal("bowl"),
            _entity_goal("cube", relative_to="bowl", require_contact=True),
        ],
    )
    with pytest.raises(ValueError, match="relative"):
        objectives.validate(project, [_entity_goal("cube", relative_to="cube")])
    with pytest.raises(ValueError, match="relative"):
        objectives.validate(project, [_entity_goal("cube", relative_to="missing")])
    with pytest.raises(ValueError, match="requireContact"):
        objectives.validate(project, [_entity_goal("cube", require_contact="yes")])


def test_relative_pose_scoring_rejects_near_misses():
    tolerances = [
        {"mm": 15.0, "degrees": 10.0, "require_contact": False},
        {"mm": 12.0, "degrees": None, "require_contact": True},
    ]
    ok_bowl = [0.0, 0.0, 0.3, 4.0, 2.0, 0.05, 1.0]
    bad_angle_bowl = [0.0, 0.0, 0.3, 4.0, 25.0, 0.05, 1.0]
    far_bowl = [0.0, 0.0, 0.3, 4.0, 175.0, 0.25, 0.0]
    ok_cube_contact = [0.0, 0.0, 0.04, 3.0, 0.0, 0.02, 1.0]
    ok_cube_floating = [0.0, 0.0, 0.04, 3.0, 0.0, 0.02, 0.0]
    far_cube = [0.0, 0.0, 0.12, 85.0, 0.0, 0.20, 0.0]

    # 5 worlds:
    # 0: valid flip then stack with contact
    # 1: right pose, missing contact (floating near miss)
    # 2: wrong bowl orientation near miss
    # 3: reversed order (cube arrives before bowl)
    # 4: lost hold on final frame
    frames = [
        [far_bowl + far_cube] * 5,
        [
            ok_bowl + far_cube,
            ok_bowl + far_cube,
            bad_angle_bowl + far_cube,
            far_bowl + ok_cube_contact,
            ok_bowl + far_cube,
        ],
        [
            ok_bowl + ok_cube_contact,
            ok_bowl + ok_cube_floating,
            bad_angle_bowl + ok_cube_contact,
            ok_bowl + ok_cube_contact,
            ok_bowl + ok_cube_contact,
        ],
        [
            ok_bowl + ok_cube_contact,
            ok_bowl + ok_cube_floating,
            bad_angle_bowl + ok_cube_contact,
            ok_bowl + ok_cube_contact,
            ok_bowl + far_cube,
        ],
    ]
    ok, reward, details = objectives.score_relative(frames, tolerances, hold=2)
    assert ok.tolist() == [True, False, False, False, False]
    assert int(np.argmax(reward)) == 0
    assert details[1]["contact_violations"] == 2
    assert details[3]["order_violations"] == 1


def test_multi_stage_flip_and_stack_scoring():
    stages = [
        {
            "name": "flip_bowl",
            "target_index": 0,
            "min_hold": 2,
            "hold_until_end": True,
            "mm": 15.0,
            "degrees": 10.0,
            "require_contact": False,
        },
        {
            "name": "stack_cube",
            "target_index": 1,
            "min_hold": 2,
            "hold_until_end": True,
            "mm": 12.0,
            "degrees": None,
            "require_contact": True,
        },
    ]
    ok_bowl = [0.0, 0.0, 0.3, 4.0, 2.0, 0.05, 1.0]
    far_bowl = [0.0, 0.0, 0.3, 4.0, 175.0, 0.25, 0.0]
    ok_cube = [0.0, 0.0, 0.04, 3.0, 0.0, 0.02, 1.0]
    no_contact_cube = [0.0, 0.0, 0.04, 3.0, 0.0, 0.02, 0.0]
    far_cube = [0.0, 0.0, 0.12, 85.0, 0.0, 0.20, 0.0]

    # World 0: bowl flips (f1-f2), cube stacks with contact (f3-f4) -> PASS
    # World 1: cube briefly completes (f0-f1) before bowl flips (f3-f4) -> ORDER VIOLATION
    # World 2: bowl flips, cube lacks contact -> CONTACT VIOLATION
    frames = [
        [far_bowl + far_cube, far_bowl + ok_cube, far_bowl + far_cube],
        [ok_bowl + far_cube, far_bowl + ok_cube, ok_bowl + far_cube],
        [ok_bowl + far_cube, far_bowl + far_cube, ok_bowl + far_cube],
        [ok_bowl + ok_cube, ok_bowl + far_cube, ok_bowl + no_contact_cube],
        [ok_bowl + ok_cube, ok_bowl + far_cube, ok_bowl + no_contact_cube],
    ]
    ok, reward, details = objectives.score_stages(frames, stages, hold=2)
    assert ok.tolist() == [True, False, False]
    assert details[0]["stages_completed"] == 2
    assert details[1]["order_violations"] == 1
    assert details[2]["contact_violations"] == 2
    assert reward[0] > reward[1]
    assert reward[0] > reward[2]
