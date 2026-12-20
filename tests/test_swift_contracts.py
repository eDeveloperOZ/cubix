"""Static contract checks across Swift runtime, C ABI, MLX policies, and Studio files."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cubix_runtime_stays_dependency_free():
    allowed = {"Foundation", "simd"}
    for path in sorted((ROOT / "Sources/CubixRuntime").glob("*.swift")):
        imports = set(re.findall(r"^import\s+([A-Za-z0-9_]+)", path.read_text(), re.MULTILINE))
        forbidden = imports - allowed
        assert not forbidden, f"{path.name} imported non-runtime modules: {forbidden}"


def test_c_abi_header_and_swift_exports_match():
    header = (ROOT / "Bindings/CubixSteel.h").read_text()
    swift = (ROOT / "Bindings/SteelAPI.swift").read_text()
    declared = set(re.findall(r"\b(cubix_[a-z0-9_]+)\s*\(", header))
    exported = set(re.findall(r'@_cdecl\("([^"]+)"\)', swift))
    assert declared == exported, f"C ABI mismatch: header={declared} swift={exported}"
    assert {"cubix_create", "cubix_step", "cubix_close", "cubix_abi_version", "cubix_body_poses"} <= declared


def test_policy_methods_registered_consistently():
    policies_src = (ROOT / "Sources/CubixLearning/Policies.swift").read_text()
    experiment_src = (ROOT / "Apps/CubixStudio/Experiment.swift").read_text()
    index_src = (ROOT / "Apps/CubixStudio/WorkspaceIndex.swift").read_text()
    for method in ("Imitation", "RL", "PPO", "RGB", "ACT", "Trajectory", "Placement"):
        assert f'"{method}"' in policies_src, f"Missing {method} in Policies.swift"
        assert f'"{method}"' in index_src, f"Missing {method} in WorkspaceIndex.swift"
    assert '"PPO"' in experiment_src and '"ACT"' in experiment_src


def test_v1_goal_hash_fields_stay_optional():
    goals_src = (ROOT / "viewer/ObjectGoals.swift").read_text()
    assert "var relativeTo: UUID? = nil" in goals_src
    assert "var requireContact: Bool? = nil" in goals_src


def test_viewer_native_conditionals_are_balanced():
    for path in sorted((ROOT / "viewer").glob("*.swift")):
        lines = path.read_text().splitlines()
        depth = 0
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#if "):
                depth += 1
            elif stripped.startswith("#endif"):
                depth -= 1
                assert depth >= 0, f"Unmatched #endif in {path.name}"
        assert depth == 0, f"Unclosed #if in {path.name}"
