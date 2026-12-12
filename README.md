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

Cubix teaches a simulated robot arm to reach a goal on your Mac. Record demonstrations in
[Steel Metal](https://github.com/skild-ai/steel-metal), train a small policy on the GPU
with [MLX](https://github.com/ml-explore/mlx), then watch it drive the same scene in Swift.
Once installed, the loop runs offline. No cloud account or PyTorch required.

## Demo

<p align="center"><img src="docs/media/tabletop.png" width="740" alt="Simulated yellow SO-101 with a red cube and teal bowl on a worktable"></p>

*Our tabletop reference scene. The joint reach example below controls six joints.
The cube and bowl belong to the separate manipulation experiment.*

## Quick start

You need an Apple silicon Mac, macOS 14+, Swift command line tools, Python 3.12 and
[uv](https://docs.astral.sh/uv/). Start with a saved Newton folder containing a fixed
SO-101. See [scene requirements and build notes](docs/DEVELOPMENT.md).

```bash
git clone https://github.com/eDeveloperOZ/cubix.git
git clone https://github.com/skild-ai/steel-metal.git
cd cubix
export STEEL_METAL_PATH="$PWD/../steel-metal"
swift build -c release --package-path "$STEEL_METAL_PATH" --product SteelC
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e "$STEEL_METAL_PATH/python" -e '.[learn]'
export SCENE="/path/to/your/SO-101 scene"
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix all "$SCENE" --task examples/so101.json
```

The run writes demonstrations, weights, held-out results and a replay to `runs/so101/`.
To see the trained policy live, build the optional viewer once.

```bash
swift build -c release --package-path "$STEEL_METAL_PATH/Viewer" --product steel-viewer
./viewer/build.sh
cubix view "$SCENE" --task examples/so101.json
```

## What works today

| Step | What you can do |
| --- | --- |
| Demonstrate | Collect 32 parallel scripted joint trajectories |
| Train | Learn a feedback controller and save its weights as Safetensors |
| Evaluate | Test new goals against scripted and hold baselines |
| Inspect | Run the policy in the viewer, replay commands and check reset consistency |
| Import | Read numeric episodes from a local LeRobotDataset v3 folder |

On an M1, the learned joint controller reached all 32 held-out goals. So did the
scripted expert. The hold baseline reached none. [Experiment details](docs/STATUS.md)

## Where we're going

Five modes in one native workspace — **Build · Task · Demonstrate · Train · Evaluate**.
Next steps include manipulation, synchronized wrist cameras, other sensors, reinforcement
learning, visual policies and model conversion. [Read the decisions and roadmap](docs/DIRECTION.md).

## Bring your own idea

Start with a controller, a task or a dataset reader. The [contributor guide](CONTRIBUTING.md)
includes a minimal example you can test without a GPU. [Open an issue](https://github.com/eDeveloperOZ/cubix/issues)
to share an experiment or propose a new integration.

Built with thanks to the Steel, MLX, LeRobot and TheRobotStudio communities.
Cubix is an independent project. [Apache 2.0](LICENSE) · [Attribution](NOTICE)
