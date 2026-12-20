"""Deterministic held-out placement split generator and independent multi-condition benchmark analyzer.

Matches `Sources/CubixRuntime/PlacementSplit.swift` bit-for-bit using NumPy's PCG64 stream
(`np.random.default_rng([seed, 0])`) and scores closed-loop rollouts independently of Swift/MLX.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .act import PortableACTPolicy, load_safetensors_portable, validate_act_checkpoint
from .placement import assess
from .visual_act import PortableVisualACTPolicy, validate_visual_act_checkpoint


def _round_half(value: float) -> float:
    """Round to nearest 0.5 mm with half-away-from-zero semantics matching Swift `.rounded()`."""
    scaled = value * 2.0
    rounded = math.copysign(math.floor(abs(scaled) + 0.5), scaled)
    return rounded / 2.0


@dataclass(frozen=True)
class PlacementLayout:
    id: str
    cubeXMM: float
    cubeYMM: float
    binXMM: float
    binYMM: float
    recovery: bool = False
    perturbStart: int = 0
    perturbDuration: int = 0
    perturbRad: tuple[float, ...] = ()

    def distance_mm(self, other: PlacementLayout) -> float:
        return math.sqrt(
            (self.cubeXMM - other.cubeXMM) ** 2
            + (self.cubeYMM - other.cubeYMM) ** 2
            + (self.binXMM - other.binXMM) ** 2
            + (self.binYMM - other.binYMM) ** 2
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "cubeXMM": self.cubeXMM,
            "cubeYMM": self.cubeYMM,
            "binXMM": self.binXMM,
            "binYMM": self.binYMM,
            "recovery": self.recovery,
            "perturbStart": self.perturbStart,
            "perturbDuration": self.perturbDuration,
            "perturbRad": list(self.perturbRad),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> PlacementLayout:
        return cls(
            id=str(raw["id"]),
            cubeXMM=float(raw["cubeXMM"]),
            cubeYMM=float(raw["cubeYMM"]),
            binXMM=float(raw["binXMM"]),
            binYMM=float(raw["binYMM"]),
            recovery=bool(raw.get("recovery", False)),
            perturbStart=int(raw.get("perturbStart", 0)),
            perturbDuration=int(raw.get("perturbDuration", 0)),
            perturbRad=tuple(float(x) for x in raw.get("perturbRad", [])),
        )


def validate_benchmark_plan(plan: dict[str, object]) -> None:
    """Verify strict disjointness and valid recovery schedules in a benchmark plan."""
    if int(plan.get("version", 0)) != 1:
        raise ValueError("Unsupported placement benchmark plan version")
    container = str(plan.get("container", ""))
    if container not in ("tray", "bowl"):
        raise ValueError(f"Unsupported container: {container!r}")
    min_sep = float(plan.get("minSeparationMM", 0.0))
    if not math.isfinite(min_sep) or min_sep <= 0:
        raise ValueError("minSeparationMM must be positive")
    train = [PlacementLayout.from_dict(x) for x in plan.get("train", [])]
    held_out = [PlacementLayout.from_dict(x) for x in plan.get("heldOut", [])]
    if not train or not held_out:
        raise ValueError("Benchmark plan must have non-empty train and heldOut splits")
    train_ids = {t.id for t in train}
    held_ids = {h.id for h in held_out}
    if len(train_ids) != len(train) or len(held_ids) != len(held_out) or not train_ids.isdisjoint(held_ids):
        raise ValueError("Duplicate or overlapping layout IDs")
    for t in train:
        if t.recovery:
            if t.perturbStart < 5 or t.perturbDuration < 4 or len(t.perturbRad) != 6:
                raise ValueError(f"Invalid recovery schedule on {t.id}")
            if not all(math.isfinite(x) for x in t.perturbRad):
                raise ValueError(f"Non-finite recovery perturbation on {t.id}")
        for h in held_out:
            if t.distance_mm(h) < min_sep - 1e-9:
                raise ValueError(f"Train layout {t.id} overlaps held-out {h.id} (dist={t.distance_mm(h):.3f} mm)")


def generate_benchmark_plan(
    *,
    train_count: int,
    recovery_count: int,
    held_out_count: int,
    seed: int = 42,
    container: str = "tray",
    center_cube_mm: tuple[float, float] = (215.0, -46.0),
    center_bin_mm: tuple[float, float] = (215.0, 75.0),
    cube_half_range_mm: tuple[float, float] = (10.0, 10.0),
    bin_half_range_mm: tuple[float, float] = (0.0, 0.0),
    min_separation_mm: float = 2.0,
) -> dict[str, object]:
    """Generate a strictly disjoint train/recovery/held-out plan matching `PlacementSplit.swift` bit-for-bit."""
    if (
        train_count < 1
        or recovery_count < 0
        or recovery_count > train_count
        or held_out_count < 1
        or cube_half_range_mm[0] < 0
        or cube_half_range_mm[1] < 0
        or bin_half_range_mm[0] < 0
        or bin_half_range_mm[1] < 0
        or min_separation_mm <= 0
    ):
        raise ValueError("Invalid benchmark plan arguments")

    rng = np.random.default_rng([int(seed), 0])

    def sample_coords() -> tuple[float, float, float, float]:
        cx = _round_half(center_cube_mm[0] + (float(rng.uniform()) * 2.0 - 1.0) * cube_half_range_mm[0])
        cy = _round_half(center_cube_mm[1] + (float(rng.uniform()) * 2.0 - 1.0) * cube_half_range_mm[1])
        bx = _round_half(center_bin_mm[0] + (float(rng.uniform()) * 2.0 - 1.0) * bin_half_range_mm[0])
        by = _round_half(center_bin_mm[1] + (float(rng.uniform()) * 2.0 - 1.0) * bin_half_range_mm[1])
        return cx, cy, bx, by

    held_out: list[PlacementLayout] = []
    attempts = 0
    while len(held_out) < held_out_count:
        attempts += 1
        if attempts >= held_out_count * 400 + 2000:
            raise ValueError("Unable to sample disjoint held-out layouts")
        cx, cy, bx, by = sample_coords()
        cand = PlacementLayout(
            id=f"heldout_{len(held_out):03d}",
            cubeXMM=cx,
            cubeYMM=cy,
            binXMM=bx,
            binYMM=by,
        )
        if all(existing.distance_mm(cand) >= min_separation_mm for existing in held_out):
            held_out.append(cand)

    nominal_count = train_count - recovery_count
    train: list[PlacementLayout] = []
    attempts = 0
    amps = (0.055, 0.045, 0.045, 0.045, 0.04, 0.0)
    while len(train) < train_count:
        attempts += 1
        if attempts >= train_count * 400 + 4000:
            raise ValueError("Unable to sample disjoint training layouts")
        cx, cy, bx, by = sample_coords()
        is_recovery = len(train) >= nominal_count
        start = 12 + int(float(rng.uniform()) * 34.0) if is_recovery else 0
        duration = 10 + int(float(rng.uniform()) * 10.0) if is_recovery else 0
        perturb: list[float] = []
        if is_recovery:
            for amp in amps:
                if amp == 0.0:
                    perturb.append(0.0)
                else:
                    perturb.append(float(np.float32((float(rng.uniform()) * 2.0 - 1.0) * amp)))
        prefix = "recovery" if is_recovery else "train"
        cand = PlacementLayout(
            id=f"{prefix}_{len(train):03d}",
            cubeXMM=cx,
            cubeYMM=cy,
            binXMM=bx,
            binYMM=by,
            recovery=is_recovery,
            perturbStart=start,
            perturbDuration=duration,
            perturbRad=tuple(perturb),
        )
        if all(h.distance_mm(cand) >= min_separation_mm for h in held_out):
            train.append(cand)

    plan: dict[str, object] = {
        "version": 1,
        "seed": int(seed),
        "container": container,
        "minSeparationMM": float(min_separation_mm),
        "train": [t.to_dict() for t in train],
        "heldOut": [h.to_dict() for h in held_out],
    }
    validate_benchmark_plan(plan)
    return plan


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _first_true(mask: np.ndarray) -> int | None:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else None


def _closure_frame(q: np.ndarray) -> int | None:
    jaw = q[:, 0, -1]
    peak = int(np.argmax(jaw[:45]))
    return _first_true((np.arange(len(jaw)) > peak) & (jaw < 0.4))


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return `(slope, r2)` of OLS regression `y ~ a + slope * x`, or `(0.0, 0.0)` when constant."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 2 or float(np.ptp(x_arr)) < 1e-9:
        return 0.0, 0.0
    dx = x_arr - x_arr.mean()
    dy = y_arr - y_arr.mean()
    denom = float(np.dot(dx, dx))
    if denom < 1e-12:
        return 0.0, 0.0
    slope = float(np.dot(dx, dy) / denom)
    ss_tot = float(np.dot(dy, dy))
    if ss_tot < 1e-12:
        return slope, 0.0
    resid = dy - slope * dx
    r2 = max(0.0, 1.0 - float(np.dot(resid, resid)) / ss_tot)
    return slope, r2


def validate_trace(data: dict[str, np.ndarray], *, hold: int = 15) -> bool:
    for key, shape in {
        "q": (249, 1, 6),
        "action": (248, 1, 6),
        "samples": (249, 1, 9),
        "success": (1,),
        "reward": (1,),
    }.items():
        if key not in data or data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid placement trace tensor: {key}")
    success, reward = assess(data["samples"], hold)
    np.testing.assert_array_equal(data["success"], success)
    np.testing.assert_allclose(data["reward"], reward, atol=1e-5, rtol=0)
    return bool(success[0])


def analyze_benchmark_run(
    run_dir: Path,
    *,
    scene_xml: Path | None = None,
    verify_kinematics: bool = True,
) -> dict[str, object]:
    """Independently validate checkpoints, traces, forward-pass parity, and spatial adaptation metrics."""
    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "benchmark_plan.json").read_text())
    plan = spec["plan"]
    validate_benchmark_plan(plan)
    held_out = [PlacementLayout.from_dict(x) for x in plan["heldOut"]]
    models_dir = run_dir / "models"
    eval_dir = run_dir / "eval"

    # Verify frozen checkpoints and build portable policies for forward-pass cross-check.
    portable_policies: dict[str, object] = {}
    verified_digests: dict[str, str] = {}
    for model_name in spec["models"]:
        model_path = models_dir / f"{model_name}.safetensors"
        digest_path = models_dir / f"{model_name}.sha256"
        expected_sha = digest_path.read_text().strip()
        actual_sha = sha256_file(model_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Frozen checkpoint SHA-256 mismatch for {model_name}")
        tensors, meta = load_safetensors_portable(model_path)
        if model_name == "baseline_act_v1":
            validate_act_checkpoint(tensors, meta, joints=6)
            portable_policies[model_name] = PortableACTPolicy(model_path, joints=6)
        else:
            validate_visual_act_checkpoint(tensors, meta, joints=6)
            portable_policies[model_name] = PortableVisualACTPolicy(model_path, joints=6)
        verified_digests[model_name] = actual_sha

    pose_fn = None
    mid_vec = None
    if verify_kinematics:
        xml_path = scene_xml or (Path(__file__).resolve().parents[1] / "examples/tabletop/scene.xml")
        if xml_path.is_file():
            try:
                from .kinematics import MID, pose

                pose_fn = lambda q_row: pose(xml_path, q_row)  # noqa: E731
                mid_vec = MID
            except ImportError:
                pose_fn = None

    collection_summary = {}
    coll_file = run_dir / "collection_summary.json"
    if coll_file.is_file():
        collection_summary = json.loads(coll_file.read_text())

    trial_rows: list[dict[str, object]] = []
    condition_summaries: list[dict[str, object]] = []

    for condition in spec["evalConditions"]:
        cond_dir = eval_dir / condition
        if not cond_dir.is_dir():
            raise ValueError(f"Missing evaluation folder for condition {condition}")
        model_name = condition.removesuffix("_shuffled")
        policy = portable_policies[model_name]
        expected_sha = verified_digests[model_name]

        cond_rows: list[dict[str, object]] = []
        cube_xy_list: list[tuple[float, float]] = []
        pinch50_list: list[tuple[float, float]] = []
        pinch75_list: list[tuple[float, float]] = []
        parity_checked = 0
        max_parity_err = 0.0

        for layout in held_out:
            trace_path = cond_dir / f"{layout.id}.safetensors"
            data, meta = load_safetensors_portable(trace_path)
            if meta.get("model_sha256") and meta["model_sha256"] != expected_sha:
                raise ValueError(f"Trace {trace_path.name} logged wrong model SHA-256")
            success = validate_trace(data, hold=15)
            s = data["samples"][:, 0]
            np.testing.assert_allclose(s[0, :2] * 1000.0, [layout.cubeXMM, layout.cubeYMM], atol=0.05, rtol=0)
            np.testing.assert_allclose(s[0, 3:5] * 1000.0, [layout.binXMM, layout.binYMM], atol=0.05, rtol=0)

            # Independent forward-pass parity check whenever raw inputs were captured.
            inputs_path = cond_dir / f"{layout.id}.inputs.safetensors"
            if inputs_path.is_file():
                inp, _ = load_safetensors_portable(inputs_path)
                policy.reset()
                q_seq = data["q"][:-1, 0]
                preds = []
                if isinstance(policy, PortableACTPolicy):
                    rgb = inp["rgb"]
                    for t_idx in range(248):
                        preds.append(policy(q_seq[t_idx], rgb[t_idx]))
                else:
                    for t_idx in range(248):
                        frame_dict = {cam: inp[cam][t_idx] for cam in policy.cameras}
                        preds.append(policy(q_seq[t_idx], frame_dict))
                ref = np.stack(preds, axis=0)
                err = float(np.max(np.abs(data["action"][:, 0] - ref)))
                max_parity_err = max(max_parity_err, err)
                if err > 2e-4:
                    raise ValueError(
                        f"Swift/Python forward parity mismatch on {condition}/{layout.id}: max_err={err:.6f}"
                    )
                parity_checked += 1

            contact = s[:, 6] == 1
            rise = s[:, 2] - s[0, 2]
            lifted = contact & (rise > 0.020)
            peak_mm = float(rise.max()) * 1000.0
            final_xy_mm = float(np.linalg.norm(s[-1, :2] - s[-1, 3:5])) * 1000.0
            close_f = _closure_frame(data["q"])

            pinch50_x = pinch50_y = pinch75_x = pinch75_y = None
            if pose_fn is not None and mid_vec is not None:
                p50, r50 = pose_fn(data["q"][50, 0])
                xy50 = (p50 + r50.apply(mid_vec))[:2] * 1000.0
                p75, r75 = pose_fn(data["q"][75, 0])
                xy75 = (p75 + r75.apply(mid_vec))[:2] * 1000.0
                pinch50_x, pinch50_y = float(xy50[0]), float(xy50[1])
                pinch75_x, pinch75_y = float(xy75[0]), float(xy75[1])
                cube_xy_list.append((layout.cubeXMM, layout.cubeYMM))
                pinch50_list.append((pinch50_x, pinch50_y))
                pinch75_list.append((pinch75_x, pinch75_y))

            row: dict[str, object] = {
                "condition": condition,
                "model": model_name,
                "layout_id": layout.id,
                "cube_x_mm": layout.cubeXMM,
                "cube_y_mm": layout.cubeYMM,
                "bin_x_mm": layout.binXMM,
                "bin_y_mm": layout.binYMM,
                "success": int(success),
                "reward": round(float(data["reward"][0]), 5),
                "bilateral_frames": int(contact.sum()),
                "lifted": int(lifted.any()),
                "closure_frame": close_f,
                "peak_mm": round(peak_mm, 3),
                "final_xy_mm": round(final_xy_mm, 3),
                "pinch50_x_mm": None if pinch50_x is None else round(pinch50_x, 3),
                "pinch50_y_mm": None if pinch50_y is None else round(pinch50_y, 3),
                "pinch75_x_mm": None if pinch75_x is None else round(pinch75_x, 3),
                "pinch75_y_mm": None if pinch75_y is None else round(pinch75_y, 3),
            }
            cond_rows.append(row)
            trial_rows.append(row)

        n = len(cond_rows)
        placed = sum(int(r["success"]) for r in cond_rows)
        lifted_n = sum(int(r["lifted"]) for r in cond_rows)
        bilateral_n = sum(1 for r in cond_rows if int(r["bilateral_frames"]) > 0)
        mean_reward = float(np.mean([float(r["reward"]) for r in cond_rows]))
        median_xy = float(np.median([float(r["final_xy_mm"]) for r in cond_rows]))
        closures = [int(r["closure_frame"]) for r in cond_rows if r["closure_frame"] is not None]
        mean_closure = float(np.mean(closures)) if closures else None

        slope_x50 = r2_x50 = slope_y50 = r2_y50 = 0.0
        slope_x75 = r2_x75 = slope_y75 = r2_y75 = 0.0
        pinch75_range = [0.0, 0.0]
        if len(cube_xy_list) >= 2:
            cxy = np.asarray(cube_xy_list)
            p50_arr = np.asarray(pinch50_list)
            p75_arr = np.asarray(pinch75_list)
            slope_x50, r2_x50 = _linear_fit(cxy[:, 0], p50_arr[:, 0])
            slope_y50, r2_y50 = _linear_fit(cxy[:, 1], p50_arr[:, 1])
            slope_x75, r2_x75 = _linear_fit(cxy[:, 0], p75_arr[:, 0])
            slope_y75, r2_y75 = _linear_fit(cxy[:, 1], p75_arr[:, 1])
            pinch75_range = [round(float(v), 2) for v in np.ptp(p75_arr, axis=0)]

        condition_summaries.append(
            {
                "condition": condition,
                "model": model_name,
                "sha256": expected_sha,
                "total": n,
                "bilateral": bilateral_n,
                "lifted": lifted_n,
                "placed": placed,
                "success_rate": round(placed / n, 4),
                "mean_reward": round(mean_reward, 4),
                "median_final_xy_mm": round(median_xy, 2),
                "mean_closure_frame": None if mean_closure is None else round(mean_closure, 1),
                "pinch50_slope_xy": [round(slope_x50, 3), round(slope_y50, 3)],
                "pinch50_r2_xy": [round(r2_x50, 3), round(r2_y50, 3)],
                "pinch75_slope_xy": [round(slope_x75, 3), round(slope_y75, 3)],
                "pinch75_r2_xy": [round(r2_x75, 3), round(r2_y75, 3)],
                "pinch75_range_mm": pinch75_range,
                "parity_checked_trials": parity_checked,
                "max_parity_error_rad": round(max_parity_err, 7),
            }
        )

    # Write CSV, JSON, and Markdown report.
    if trial_rows:
        with (run_dir / "benchmark_scores.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trial_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trial_rows)

    summary = {
        "container": plan["container"],
        "seed": plan["seed"],
        "min_separation_mm": plan["minSeparationMM"],
        "train_planned": len(plan["train"]),
        "held_out_count": len(held_out),
        "collection": collection_summary,
        "conditions": condition_summaries,
    }
    (run_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"# Controlled Visual Placement Benchmark (`{plan['container']}`)",
        "",
        f"- Train planned: `{len(plan['train'])}` | Collected verified: "
        f"`{collection_summary.get('collected', 'n/a')}` "
        f"(recovery `{collection_summary.get('recoveryCollected', 'n/a')}`)",
        f"- Strictly held-out test layouts: `{len(held_out)}` "
        f"(min separation `>= {plan['minSeparationMM']} mm`, verified disjoint)",
        "",
        "| Condition | Bilateral | Lifted | Placed | Rate | Mean Reward | Median Final XY (mm) | Pinch@75 Slope (X, Y) | Pinch@75 R² (X, Y) | Parity Max Err |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for c in condition_summaries:
        rate = f"{c['success_rate'] * 100:.1f}%"
        s75 = f"({c['pinch75_slope_xy'][0]:.2f}, {c['pinch75_slope_xy'][1]:.2f})"
        r75 = f"({c['pinch75_r2_xy'][0]:.2f}, {c['pinch75_r2_xy'][1]:.2f})"
        parity = f"{c['max_parity_error_rad']:.2e}" if c["parity_checked_trials"] > 0 else "n/a"
        lines.append(
            f"| `{c['condition']}` | {c['bilateral']}/{c['total']} | {c['lifted']}/{c['total']} "
            f"| {c['placed']}/{c['total']} | {rate} | {c['mean_reward']:.3f} "
            f"| {c['median_final_xy_mm']:.2f} | {s75} | {r75} | {parity} |"
        )
    (run_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n")
    return summary
