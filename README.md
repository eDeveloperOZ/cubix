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

Build a scene on your Mac or teach a simulated SO-101 to move a cube into a bowl. Record demonstrations in
[Steel Metal](https://github.com/skild-ai/steel-metal), train a small policy on the GPU
with [MLX](https://github.com/ml-explore/mlx), then watch it drive the same scene in Swift.
After setup and the first download of each robot, the loop runs offline. No cloud account or PyTorch required.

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

![Four copies of the same saved scene in Steel Metal](docs/media/worlds.png)

1. **Build** starts on an empty floor. Add **Table**, **SO-101**, **Cube** and **Bowl**.
   Keep the default positions for a first run. Try **Play** and drag the cube by a face,
   then **Return to Edit**.
2. **Task → Place inside** picks the cube and container by ID. Switch **Start / Goal**
   to inspect the desired result. Adjust how much each object moves between trials.
3. **Train** runs copies of your scene on Metal. MLX learns a two-axis release correction
   from grasp and placement outcomes. The approach and grasp use inverse kinematics.
   No demonstrations are required.
4. **Evaluate → Placement → Play policy** runs the saved controller. Try a held-out layout
   to change both positions. Use **Open → Training projects** to resume later.

For a joint-target experiment, select **Joint reach** instead. **Demonstrate** records
scripted or manual episodes with optional RGB. Joint reach supports behavior cloning
and a small reinforcement learning experiment. [Scene and task guide](docs/STUDIO.md)

### Try the wrist-camera demo

Open **Tabletop demo** in the top bar. Train the XY model or choose **Train wrist vision**.
In **Build**, try cube **201, −74** and bowl **229, 94** in millimetres. Select a controller
and press **Play**. **Vision** estimates cube XY from the first wrist image with a known
bowl position. **Track XY** updates the trajectory from simulator positions if you pull
the cube early in the approach. Turn on **Record RGB** before Play, then save the LeRobot
episode from **Evaluate**.

[Studio guide](docs/STUDIO.md) · [Wrist example](docs/TABLETOP.md) · [Measured results](docs/STATUS.md)

## What works today

| Step | What you can do |
| --- | --- |
| Demonstrate | Record joint commands, object poses and contacts in parallel worlds |
| Train | Learn a release correction, a transfer trajectory or joint feedback in MLX |
| Evaluate | Test new goals against scripted and hold baselines |
| Inspect | Run the policy in the viewer, replay commands and check reset consistency |
| Exchange | Read numeric LeRobotDataset v3 episodes and write episodes with optional RGB video |

In the separate [joint reach task](docs/DEVELOPMENT.md), the learned controller reached all 32 held-out goals. So did the
scripted expert. The hold baseline reached none. [Experiment details](docs/STATUS.md)

## Where we're going

The editor supports joint reaching and a first SO-101 placement task. Next we want
to compare controllers across more layouts, add continuous visual feedback and
support more sensors and MLX policies. [Read the decisions and roadmap](docs/DIRECTION.md).

## Bring your own idea

Start with a controller, a task or a dataset reader. The [contributor guide](CONTRIBUTING.md)
includes a minimal example you can test without a GPU. [Open an issue](https://github.com/eDeveloperOZ/cubix/issues)
to share an experiment or propose a new integration.

Built with thanks to the Steel, MLX, LeRobot and TheRobotStudio communities.
Cubix is an independent project. [Apache 2.0](LICENSE) · [Attribution](NOTICE)
