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

| The tabletop | Through the wrist camera |
| :---: | :---: |
| ![Simulated SO-101 with a cube and bowl](docs/media/tabletop.png) | ![The gripper lifting the red cube](docs/media/wrist.png) |

The wrist image is frame 132 of the learned trajectory. The policy uses the initial
cube offset. Images are recorded for inspection and future visual learning.

## Quick start

You need an Apple silicon Mac, macOS 14+, Swift command line tools, Python 3.12 and
[uv](https://docs.astral.sh/uv/). The example includes a tabletop scene and downloads the
SO-101 meshes once. [Build notes and requirements](docs/DEVELOPMENT.md)

```bash
git clone https://github.com/eDeveloperOZ/cubix.git
git clone https://github.com/skild-ai/steel-metal.git
git -C steel-metal checkout b667f07bb923ca10a9e7b0a02f83a76faac549e9
cd cubix
export STEEL_METAL_PATH="$PWD/../steel-metal"
swift build -c release --package-path "$STEEL_METAL_PATH" --product SteelC
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e "$STEEL_METAL_PATH/python" -e '.[learn]'
python examples/tabletop/fetch.py
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix tabletop run
```

The run saves demonstrations, model weights, results and a trajectory in `runs/tabletop/`.
To watch the simulated transfer, build the optional viewer once. Press Reset to repeat.

```bash
swift build -c release --package-path "$STEEL_METAL_PATH/Viewer" --product steel-viewer
./viewer/build.sh
cubix tabletop view
# Or move the viewpoint onto the gripper
cubix tabletop view --wrist
```

### What did it learn?

Four scripted demonstrations teach a quadratic model in MLX to predict the six joint
targets at each tick from the initial lateral offset. In our M1 experiment, the cube
landed in the bowl at all three held-out offsets (0 and ±4 mm). This is a small
interpolation test. The arm cannot yet correct for a cube moved mid-trajectory.
[Reproduce the experiment](docs/TABLETOP.md)

## What works today

| Step | What you can do |
| --- | --- |
| Demonstrate | Record joint commands, object poses and contacts in parallel worlds |
| Train | Fit a transfer trajectory or learn a joint feedback controller in MLX |
| Evaluate | Test new goals against scripted and hold baselines |
| Inspect | Run the policy in the viewer, replay commands and check reset consistency |
| Import | Read numeric episodes from a local LeRobotDataset v3 folder |

In the separate [joint reach task](docs/DEVELOPMENT.md), the learned controller reached all 32 held-out goals. So did the
scripted expert. The hold baseline reached none. [Experiment details](docs/STATUS.md)

## Where we're going

Five modes in one native workspace — **Build · Task · Demonstrate · Train · Evaluate**.
Next steps include closed-loop manipulation, more sensors, reinforcement learning,
visual policies and model conversion. [Read the decisions and roadmap](docs/DIRECTION.md).

## Bring your own idea

Start with a controller, a task or a dataset reader. The [contributor guide](CONTRIBUTING.md)
includes a minimal example you can test without a GPU. [Open an issue](https://github.com/eDeveloperOZ/cubix/issues)
to share an experiment or propose a new integration.

Built with thanks to the Steel, MLX, LeRobot and TheRobotStudio communities.
Cubix is an independent project. [Apache 2.0](LICENSE) · [Attribution](NOTICE)
