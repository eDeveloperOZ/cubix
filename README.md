<p align="center">
  <img src="Apps/CubixStudio/Brand/cubix.svg" width="108" alt="Cubix C formed by five cubes">
</p>

<h1 align="center">Cubix Studio v0.2.0-preview.1 (build 5)</h1>

<p align="center">
  <strong>Build. Demonstrate. Train. Evaluate.<br>All local. All on Apple silicon.</strong>
</p>

<p align="center">
  Created by <a href="https://github.com/eDeveloperOZ">Ofir Ozeri</a><br>
  <a href="#quick-start">Quick start</a> · <a href="#demo">Demo</a> · <a href="docs/DIRECTION.md">Roadmap</a> · <a href="CONTRIBUTING.md">Contribute</a> · <a href="LICENSE">Apache 2.0</a>
</p>

## Quick start

On an Apple silicon Mac, use a native arm64 Terminal, macOS 14 or newer,
an SDK and Command Line Tools with Swift 6.4+ and Python 3.9+, Git and
[uv](https://docs.astral.sh/uv/). Check `swift --version` and use a macOS
version supported by your toolchain.

```bash
git clone --branch v0.2.0-preview.1 --single-branch https://github.com/eDeveloperOZ/cubix.git
cd cubix
"./Cubix Studio.command"
```

The first source build needs several GB of free space and internet for
Steel Metal, Swift packages, Python 3.12 via uv, MLX kernels and verified
robot meshes. Allow several minutes. For missing tools use
`xcode-select --install` and, with Homebrew, `brew install uv`.

![Cubix Studio with the SO-101 in Build](docs/media/studio.png)

The launcher builds the native app on first use. Quit Studio before another
GPU session. Later launches reuse the bundle. Source changes trigger a
rebuild. Force one with `CUBIX_REBUILD=1 "./Cubix Studio.command"`.
Use an absolute `CUBIX_CACHE` path to relocate the default
`${XDG_CACHE_HOME:-$HOME/.cache}/cubix` cache. Keep the same cache
between launches. The local build, environment and projects live in
`.build`, `.venv` and `runs/studio` respectively. No external Steel
checkout or pre-trained weights are required.

Check **Build 5** in the footer. The template starts with no selection.
Select the robot and click the tabletop to place it. Clicking the red
cube selects it. Click the flat center of the bowl to place the cube
inside. If the cube would overlap the wall, Studio names both objects
and keeps the previous pose.

If a saved project shows **Start blocked**, move the
named objects apart in Build. To preserve an old experiment, choose
**Open saved experiment → Repair a copy**. The base and shoulder have
visual overlap checks but lack dynamic collision shapes in this preview.

## Demo

To see a short transfer from the gripper camera, close Studio and run

```bash
"./Cubix Pick and Place.command" --wrist
```

Omit `--wrist` for an external view. This fits a demonstration-based
controller from bundled keyframes on first use. To try your own experiment
in Studio, follow these steps.

1. **Build** — choose **Use SO-101 template** and select the cube.
2. **Task** — choose **Joint reach** and select the wrist camera as the RGB observation.
3. **Demonstrate** — choose **Script** and record, then use **Watch recording**.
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
independently after the build. The optional local Python adapter reads
older NPZ episodes and exports LeRobot datasets.

## What works today

| Step | What you can do |
| --- | --- |
| Demonstrate | Record joint commands, object poses and contacts in parallel worlds |
| Train | Search trajectories or learn from joint data and a selected RGB camera in MLX |
| Evaluate | Test new goals against scripted and hold baselines |
| Inspect | Run the policy in the viewer, replay commands and check reset consistency |
| Exchange | Read numeric LeRobotDataset v3 episodes and write episodes with optional RGB video |

[See the test conditions and results](docs/STATUS.md#studio-developer-preview)
for the wrist camera and placement experiments.

## Where we're going

Next we want to test visual policies on unseen layouts, add relative object goals
and support more sensors and MLX policies. [Read the decisions and roadmap](docs/DIRECTION.md).

## Bring your own idea

Start with a controller, a task or a dataset reader. The [contributor guide](CONTRIBUTING.md)
includes a minimal example you can test without a GPU. [Open an issue](https://github.com/eDeveloperOZ/cubix/issues)
to share an experiment or propose a new integration.

Built with thanks to the Steel, MLX, LeRobot and TheRobotStudio communities.
Cubix is an independent project. [Apache 2.0](LICENSE) · [Attribution](NOTICE)
