"""Prepare and independently score the controlled multi-camera Spatial Softmax ACT benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cubix.placement_benchmark import analyze_benchmark_run, generate_benchmark_plan

PRESETS = {
    "quick": {
        "train": 24,
        "recovery": 6,
        "held_out": 10,
        "cube_range": 8.0,
        "bin_range": 0.0,
        "min_sep": 2.0,
        "baseline_steps": 300,
        "visual_steps": 600,
        "batch_size": 64,
        "chunk_size": 12,
        "baseline_chunk_size": 8,
        "ensemble_decay": 0.05,
        "save_inputs": 2,
    },
    "full": {
        "train": 100,
        "recovery": 25,
        "held_out": 25,
        "cube_range": 10.0,
        "bin_range": 6.0,
        "min_sep": 2.0,
        "baseline_steps": 600,
        "visual_steps": 1500,
        "batch_size": 64,
        "chunk_size": 12,
        "baseline_chunk_size": 8,
        "ensemble_decay": 0.05,
        "save_inputs": 2,
    },
}

DEFAULT_MODELS = ["baseline_act_v1", "joints_only", "wrist_cnn", "multicam_cnn"]
DEFAULT_EVAL_CONDITIONS = [
    "baseline_act_v1",
    "joints_only",
    "wrist_cnn",
    "multicam_cnn",
    "wrist_cnn_shuffled",
    "multicam_cnn_shuffled",
]


def prepare(args: argparse.Namespace) -> None:
    run_dir: Path = args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {run_dir}")

    cfg = dict(PRESETS[args.preset])
    train_count = args.train if args.train is not None else cfg["train"]
    recovery_count = args.recovery if args.recovery is not None else cfg["recovery"]
    held_out_count = args.held_out if args.held_out is not None else cfg["held_out"]
    cube_range = args.cube_range if args.cube_range is not None else cfg["cube_range"]
    bin_range = args.bin_range if args.bin_range is not None else cfg["bin_range"]
    visual_steps = args.steps if args.steps is not None else cfg["visual_steps"]
    baseline_steps = args.baseline_steps if args.baseline_steps is not None else cfg["baseline_steps"]

    plan = generate_benchmark_plan(
        train_count=train_count,
        recovery_count=recovery_count,
        held_out_count=held_out_count,
        seed=args.seed,
        container=args.container,
        cube_half_range_mm=(cube_range, cube_range),
        bin_half_range_mm=(bin_range, bin_range),
        min_separation_mm=cfg["min_sep"],
    )

    spec = {
        "plan": plan,
        "chunkSize": cfg["chunk_size"],
        "baselineChunkSize": cfg["baseline_chunk_size"],
        "ensembleDecay": cfg["ensemble_decay"],
        "baselineSteps": baseline_steps,
        "visualSteps": visual_steps,
        "batchSize": cfg["batch_size"],
        "seed": args.seed,
        "models": DEFAULT_MODELS,
        "evalConditions": DEFAULT_EVAL_CONDITIONS,
        "saveInputsCount": cfg["save_inputs"],
    }
    (run_dir / "benchmark_plan.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(
        f"Prepared {args.preset} visual benchmark ({args.container}): "
        f"train={train_count} (recovery={recovery_count}), held_out={held_out_count}, "
        f"cube=±{cube_range}mm, bin=±{bin_range}mm, visual_steps={visual_steps}"
    )


def report(args: argparse.Namespace) -> None:
    summary = analyze_benchmark_run(args.run)
    report_md = (args.run / "benchmark_report.md").read_text()
    print(report_md)
    print(f"Verified {len(summary['conditions'])} conditions across {summary['held_out_count']} held-out layouts.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Create a frozen disjoint benchmark plan")
    prep.add_argument("run", type=Path)
    prep.add_argument("--preset", choices=("quick", "full"), default="quick")
    prep.add_argument("--container", choices=("tray", "bowl"), default="tray")
    prep.add_argument("--train", type=int, default=None)
    prep.add_argument("--recovery", type=int, default=None)
    prep.add_argument("--held-out", type=int, default=None)
    prep.add_argument("--cube-range", type=float, default=None)
    prep.add_argument("--bin-range", type=float, default=None)
    prep.add_argument("--steps", type=int, default=None)
    prep.add_argument("--baseline-steps", type=int, default=None)
    prep.add_argument("--seed", type=int, default=42)

    rep = sub.add_parser("report", help="Independently validate and summarize a completed run")
    rep.add_argument("run", type=Path)

    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
