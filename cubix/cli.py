"""A reproducible experiment. All inputs and outputs are local files."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .task import Reach, rollout
from .steel import Steel, fingerprint


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def summary(data):
    errors = np.abs(data["q"][-1] - data["goal"])
    return {
        "successes": int(data["success"].sum()),
        "episodes": len(errors),
        "mean_final_error_rad": float(errors.mean()),
        "worst_final_error_rad": float(errors.max()),
    }


def experiment(args):
    task = Reach.load(args.task)
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(args.scene, args.task)
    demo, weights = run / "expert.npz", run / "policy.safetensors"
    if args.command in ("demo", "all"):
        with Steel(args.scene, task, args.worlds) as env:
            examples = rollout(
                env, task, task.expert, task.goals(args.worlds, args.seed)
            )
            np.savez_compressed(demo, **examples, fingerprint=identity, seed=args.seed)
            print("Expert", summary(examples), flush=True)
    if args.command in ("train", "all"):
        from .learn import train

        with np.load(demo, allow_pickle=False) as examples:
            if examples["fingerprint"].item() != identity:
                raise ValueError("Demonstration belongs to a different task or scene")
            metrics = train(dict(examples), task.max_delta_rad, weights, args.seed)
            metrics.update(
                fingerprint=identity,
                checkpoint=hashlib.sha256(weights.read_bytes()).hexdigest(),
                training_seed=args.seed,
                seed=examples["seed"].item(),
                worlds=len(examples["goal"]),
                joints=task.joints,
            )
            write(run / "training.json", metrics)
            print("MLX", metrics, flush=True)
    if args.command in ("evaluate", "all"):
        from .learn import load

        metadata = json.loads((run / "training.json").read_text())
        if metadata["fingerprint"] != identity:
            raise ValueError("Policy belongs to a different task or scene")
        checkpoint = hashlib.sha256(weights.read_bytes()).hexdigest()
        if checkpoint != metadata["checkpoint"]:
            raise ValueError("Checkpoint differs from its training record")
        policy = load(weights, task.max_delta_rad)
        seed = (
            metadata["seed"] + 1
            if args.command == "all" or args.seed is None
            else args.seed
        )
        if seed == metadata["seed"]:
            raise ValueError("Use a different seed for evaluation")
        goals = task.goals(args.worlds, seed)
        report = {"seed": seed, "fingerprint": identity}
        with Steel(args.scene, task, args.worlds) as env:
            for name, controller in [
                ("hold", lambda q, g: q),
                ("expert", task.expert),
                ("mlx", policy),
            ]:
                data = (
                    env.rollout_mlx(task, controller, goals)
                    if name == "mlx"
                    else rollout(env, task, controller, goals)
                )
                report[name] = summary(data)
                print(name, report[name], flush=True)
        np.savez_compressed(run / "evaluation.npz", **data)
        # Re-run the first held-out goal as a single world for the Swift comparison.
        with Steel(args.scene, task, 1) as env:
            trace = env.rollout_mlx(task, policy, goals[:1])
            write(
                run / "replay.json",
                dict(
                    checkpoint=checkpoint,
                    joints=task.joints,
                    fps=env.fps,
                    substeps=env.substeps,
                    action=trace["action"][:, 0].tolist(),
                    q=trace["q"][:, 0].tolist(),
                    goal=goals[0].tolist(),
                    fingerprint=identity,
                ),
            )
        write(run / "evaluation.json", report)


def main():
    parser = argparse.ArgumentParser(prog="cubix")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["studio", "train-xy", "evaluate-xy", "export-lerobot"]:
        command = sub.add_parser(name)
        command.add_argument("--example", type=Path, default=Path("examples/tabletop"))
        command.add_argument(
            "--run",
            type=Path,
            default=Path(
                "runs/studio" if name != "export-lerobot" else "runs/tabletop"
            ),
        )
        if name == "studio":
            command.add_argument(
                "--movie-frames",
                type=Path,
                help="Render the guided studio demonstration",
            )
        if name == "evaluate-xy":
            command.add_argument(
                "--random-seed",
                type=int,
                help="Test 32 randomly sampled layouts instead of the fixed set",
            )
        if name == "export-lerobot":
            command.add_argument("--output", type=Path, required=True)
    table = sub.add_parser("tabletop", help="Fit, evaluate and replay a cube transfer")
    table.add_argument("operation", choices=("run", "view", "check"))
    table.add_argument("--example", type=Path, default=Path("examples/tabletop"))
    table.add_argument("--run", type=Path, default=Path("runs/tabletop"))
    table.add_argument("--seconds", type=float, default=0)
    table.add_argument(
        "--wrist", action="store_true", help="Use the wrist lens in the live viewer"
    )
    table.add_argument(
        "--capture", type=Path, help="Write wrist PNGs every four frames during check"
    )
    reader = sub.add_parser(
        "import-lerobot", help="Extract one local v3 numeric episode"
    )
    reader.add_argument("dataset", type=Path)
    reader.add_argument("--episode", type=int, required=True)
    reader.add_argument("--output", type=Path, required=True)
    sub.add_parser("conformance", help="Run GPU-free developer conformance checks")
    dinfo = sub.add_parser("dataset-info", help="Inspect a local LeRobotDataset v3.0 folder")
    dinfo.add_argument("dataset", type=Path)
    trim = sub.add_parser("trim-episode", help="Trim one local v3 numeric episode into a new NPZ")
    trim.add_argument("dataset", type=Path)
    trim.add_argument("--episode", type=int, required=True)
    trim.add_argument("--start", type=int, required=True)
    trim.add_argument("--end", type=int, default=None)
    trim.add_argument("--output", type=Path, required=True)
    for verb in ("all", "demo", "train", "evaluate", "view"):
        cmd = sub.add_parser(verb)
        cmd.add_argument("scene", type=Path)
        cmd.add_argument("--task", required=True, type=Path)
        cmd.add_argument("--run", type=Path, default=Path("runs/so101"))
        if verb == "view":
            cmd.add_argument(
                "--check", action="store_true", help="Check two passes without a window"
            )
            cmd.add_argument(
                "--replay",
                action="store_true",
                help="Use recorded commands instead of MLX",
            )
            cmd.add_argument(
                "--seconds", type=float, default=0, help="Close window automatically"
            )
            continue
        if verb != "train":
            cmd.add_argument("--worlds", default=32, type=int)
        cmd.add_argument("--seed", default=None if verb == "evaluate" else 42, type=int)
    args = parser.parse_args()
    if args.command == "conformance":
        from .conformance import run_all_conformance

        print(json.dumps(run_all_conformance(), indent=2, sort_keys=True))
        return
    if args.command == "dataset-info":
        from .lerobot import list_episodes

        info = json.loads((args.dataset / "meta/info.json").read_text())
        episodes = list_episodes(args.dataset)
        print(
            json.dumps(
                {
                    "codebase_version": info.get("codebase_version"),
                    "fps": info.get("fps"),
                    "robot_type": info.get("robot_type"),
                    "episodes": episodes,
                    "total_frames": info.get("total_frames"),
                    "splits": info.get("splits"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.command == "trim-episode":
        from .lerobot import read_episode, trim_episode

        ep = trim_episode(read_episode(args.dataset, args.episode), args.start, args.end)
        with args.output.open("xb") as f:
            np.savez_compressed(f, **ep)
        print("Trimmed to", len(ep["state"]), "frames at", ep["fps"], "Hz")
        return
    if args.command == "studio":
        from .studio import open_studio

        return open_studio(args.example, args.run, args.movie_frames)
    if args.command in ("train-xy", "evaluate-xy"):
        from .workspace import train, evaluate, LOW, HIGH

        if args.command == "train-xy":
            train(args.example, args.run / "xy.safetensors")
            print("Saved", args.run / "xy.safetensors")
        else:
            if args.random_seed is None:
                points = json.loads((args.example / "validation.json").read_text())
            else:
                rng = np.random.default_rng(args.random_seed)
                points = rng.integers(LOW, HIGH + 1, size=(32, 4)).tolist()
            results = evaluate(args.example, args.run, points)
            print(
                "Successful transfers",
                sum(r["success"] for r in results),
                "/",
                len(results),
            )
            if not all(r["success"] for r in results):
                raise SystemExit(1)
        return
    if args.command == "export-lerobot":
        from .recording import export_run

        return export_run(args.example, args.run, args.output)
    if args.command == "tabletop":
        import os
        from .tabletop import capture_index, experiment as tabletop_experiment, source_id
        from .viewer import launch

        if (
            args.wrist
            and args.operation != "view"
            or args.capture
            and args.operation != "check"
        ):
            parser.error("Use --wrist with view or --capture with check")
        if args.operation == "run":
            report = tabletop_experiment(args.example, args.run)
            if not all(row["success"] for split in report.values() for row in split):
                raise SystemExit("Some transfers failed. See results.json")
            return
        trace = args.run / "replay.json"
        if not trace.exists() or json.loads(trace.read_text()).get(
            "source_id"
        ) != source_id(args.example):
            parser.error("Run cubix tabletop run for this scene before viewing it")
        if args.wrist:
            os.environ["CUBIX_WRIST"] = "1"
        if args.capture:
            args.capture.mkdir(parents=True, exist_ok=False)
            os.environ["CUBIX_CAPTURE"] = str(args.capture.resolve())
        launch(
            args.example / "scene.xml",
            args.run / "replay.json",
            args.operation == "check",
            args.seconds,
        )
        if args.capture:
            capture_index(args.example, args.run, args.capture)
        return
    if args.command == "import-lerobot":
        from .lerobot import read_episode

        data = read_episode(args.dataset, args.episode)
        with args.output.open("xb") as f:
            np.savez_compressed(f, **data)
        print("Imported", len(data["state"]), "frames at", data["fps"], "Hz")
        return
    if args.command == "view":
        from .viewer import view

        return view(args)
    if getattr(args, "worlds", 1) < 1 or (args.seed is not None and args.seed < 0):
        parser.error("Expected positive world count and nonnegative seed")
    experiment(args)


if __name__ == "__main__":
    main()
