# Cubix Studio v0.2.0-preview.1 (build 3)

Build a scene, record robot demonstrations, train with MLX and evaluate
controllers locally in Swift on Apple silicon.

## Quick start

**Source build** requires an Apple silicon Mac, native arm64 Terminal,
macOS 14 or newer with an SDK and Command Line Tools providing Swift 6.4
or newer, Git and [uv](https://docs.astral.sh/uv/). Use a macOS version
supported by your toolchain. Tests used Swift 6.4.2. Setup uses Python
3.12 through uv. The launcher also uses the developer tools’ Python 3 (3.9+). The first build needs internet for the pinned Steel
checkout, Swift packages, Python packages, MLX kernels and verified robot
meshes. Allow several minutes and several GB of free space. Run
`xcode-select --install` for missing tools and `brew install uv` if you
use Homebrew. Check `swift --version` before starting.

The following commands target the planned preview tag. Until that tag
is available, use the last command from the root of the candidate checkout.

```bash
git clone --branch v0.2.0-preview.1 --single-branch https://github.com/eDeveloperOZ/cubix.git
cd cubix
"./Cubix Studio.command"
```

The launcher builds the native app on first use. Quit Studio before another
GPU session. Later launches reuse the bundle. Source changes trigger a
rebuild. Force one with `CUBIX_REBUILD=1 "./Cubix Studio.command"`.
Use an absolute `CUBIX_CACHE` path to relocate the default
`${XDG_CACHE_HOME:-$HOME/.cache}/cubix` cache. Keep the same cache
between launches. The local build, environment and projects live in
`.build`, `.venv` and `runs/studio` respectively. No external Steel
checkout or pre-trained weights are required.

## Demo

To see a short transfer from the gripper camera, close Studio and run

```bash
"./Cubix Pick and Place.command" --wrist
```

Omit `--wrist` for an external view. This fits a demonstration-based
controller from bundled keyframes on first use. To try your own experiment
in Studio, follow these steps.

1. **Build** — choose **SO-101 template** and select the cube.
2. **Task** — choose **Joint reach** and select the wrist camera as the RGB observation.
3. **Demonstrate** — record with **Script**, then use **Watch recording**.
4. **Train** — choose **Train RGB policy** after a successful recording.
5. **Evaluate** — choose **RGB** and play. Move the cube in Build and compare
   **Replay original** and **Test current layout** in Evaluate.

The task measures joint reach. Recording video and solving an object
manipulation task are separate checks. See the [Studio guide](docs/STUDIO.md)
and [release notes](docs/RELEASE.md) for limits and compatibility.

## Original workflow

```bash
CUBIX_LEGACY=1 "./Cubix Studio.command"
CUBIX_LEGACY=1 "./Cubix Pick and Place.command" --wrist
```

These keep the Python reference workflow accessible. The native app runs
independently after installation. The optional local Python adapter reads
older NPZ episodes and exports LeRobot datasets.

## What works today

| Step | What you can do |
| --- | --- |
| Demonstrate | Record joint commands, object poses and contacts in parallel worlds |
| Train | Search trajectories or learn from joint data and a selected RGB camera in MLX |
| Evaluate | Test new goals against scripted and hold baselines |
| Inspect | Run the policy in the viewer, replay commands and check reset consistency |
| Exchange | Read numeric LeRobotDataset v3 episodes and write episodes with optional RGB video |

In the separate [joint reach task](docs/DEVELOPMENT.md), the learned controller reached all 32 held-out goals. So did the
scripted expert. The hold baseline reached none. [Experiment details](docs/STATUS.md)

## Where we're going

Next we want to test visual policies on unseen layouts, add relative object goals
and support more sensors and MLX policies. [Read the decisions and roadmap](docs/DIRECTION.md).

## Bring your own idea

Start with a controller, a task or a dataset reader. The [contributor guide](CONTRIBUTING.md)
includes a minimal example you can test without a GPU. [Open an issue](https://github.com/eDeveloperOZ/cubix/issues)
to share an experiment or propose a new integration.

Built with thanks to the Steel, MLX, LeRobot and TheRobotStudio communities.
Cubix is an independent project. [Apache 2.0](LICENSE) · [Attribution](NOTICE)
