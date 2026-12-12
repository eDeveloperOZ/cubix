<p align="center">
  <img src="docs/media/cubix.svg" width="100%" alt="Cubix • Robot learning on Apple silicon">
</p>

<p align="center">
  <a href="https://github.com/eDeveloperOZ/cubix/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/eDeveloperOZ/cubix?style=social"></a>
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-00786f"></a>
  <a href="https://github.com/ml-explore/mlx"><img alt="MLX" src="https://img.shields.io/badge/MLX-Apple%20silicon-111827"></a>
  <a href="https://github.com/skild-ai/steel-metal"><img alt="Steel Metal" src="https://img.shields.io/badge/physics-Steel%20Metal-146e9e"></a>
</p>

<h2 align="center">Build. Demonstrate. Train. Evaluate.<br>All local. All on Apple silicon.</h2>

<p align="center">
  Created by <a href="https://github.com/eDeveloperOZ">Ofir Ozeri</a><br>
  <a href="#quick-start">Quick start</a> · <a href="#demo">Demo</a> · <a href="docs/DIRECTION.md">Roadmap</a> · <a href="CONTRIBUTING.md">Contribute</a>
</p>

Teach a simulated SO-101 to move a cube into a bowl on your Mac. Record demonstrations in
[Steel Metal](https://github.com/skild-ai/steel-metal), train a small policy on the GPU
with [MLX](https://github.com/ml-explore/mlx), then watch it drive the same scene in Swift.
Once installed, the loop runs offline. No cloud account or PyTorch required.

## Demo

![Cubix Studio evaluating a simulated SO-101 transfer on an Apple silicon Mac](docs/media/studio.png)

Move the cube and bowl, switch from a fixed script to a trained controller and press
**Play**. Switch to **Wrist** to see what the gripper sees. The solver decides whether
the grasp holds. You can inspect and save failures too.

## Quick start

Use an Apple silicon Mac with macOS 14+, recent Xcode Command Line Tools and
[uv](https://docs.astral.sh/uv/). If needed, first run `xcode-select --install` and
install uv with `brew install uv`. Open Terminal in a native arm64 session.

```bash
git clone https://github.com/eDeveloperOZ/cubix.git
cd cubix
"./Cubix Pick and Place.command" --wrist
```

**Keep the quotes around the filename.** This opens the live wrist view of a small
trained transfer. Omit `--wrist` for the external view. The first launch downloads
Steel Metal and the robot meshes, prepares Python 3.12 and compiles Swift. Allow
several minutes. Subsequent launches reuse the build. No separate Steel checkout needed.

### Train and test your own layout

Close the viewer and run this from the same folder. You can also start here directly
after cloning.

```bash
"./Cubix Studio.command"
```

1. In **Train**, click **Train XY model** to fit the 25 supplied example layouts on the GPU.
2. In **Build**, move the cube and bowl. Try cube **201, −74** and bowl **229, 94** in millimetres.
3. Select **MLX · XY** and click **Play**. Switch between **Scene** and **Wrist** during playback.
4. **Evaluate** reports lift, grip, release and settling. Click **Save LeRobot v3 episode** to
   keep the numeric recording. Use **Demonstrate** to load a fixed script and **Task** to inspect the rules.

[Studio guide, cache and dataset format](docs/STUDIO.md) · [Reproduce the smaller wrist demo](docs/TABLETOP.md)

### What did it learn?

The Studio model predicts joint targets from the starting XY positions of both objects.
On an M1 it passed all 16 predefined test layouts, including four combinations at the edges
of the two work areas. It uses the known positions once at reset. The camera is an observer,
and the controller cannot yet correct a disturbance during the transfer.

## What works today

| Step | What you can do |
| --- | --- |
| Demonstrate | Record joint commands, object poses and contacts in parallel worlds |
| Train | Fit a transfer trajectory or learn a joint feedback controller in MLX |
| Evaluate | Test new goals against scripted and hold baselines |
| Inspect | Run the policy in the viewer, replay commands and check reset consistency |
| Exchange | Read and write local numeric LeRobotDataset v3 episodes |

In the separate [joint reach task](docs/DEVELOPMENT.md), the learned controller reached all 32 held-out goals. So did the
scripted expert. The hold baseline reached none. [Experiment details](docs/STATUS.md)

## Where we're going

The first five-mode workspace focuses on the SO-101 tabletop.
Next steps include closed-loop manipulation, more sensors, reinforcement learning,
visual policies and model conversion. [Read the decisions and roadmap](docs/DIRECTION.md).

## Bring your own idea

Start with a controller, a task or a dataset reader. The [contributor guide](CONTRIBUTING.md)
includes a minimal example you can test without a GPU. [Open an issue](https://github.com/eDeveloperOZ/cubix/issues)
to share an experiment or propose a new integration.

Built with thanks to the Steel, MLX, LeRobot and TheRobotStudio communities.
Cubix is an independent project. [Apache 2.0](LICENSE) · [Attribution](NOTICE)
