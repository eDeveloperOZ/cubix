# Development and joint reach

For the self-contained manipulation example, start with the [quick start](../README.md#quick-start)
and [tabletop guide](TABLETOP.md). The instructions here cover the separate reach task.

Local robot learning on Apple silicon. Cubix runs a small goal-conditioned joint controller
on a saved Steel scene. It collects scripted demonstrations, trains a shared per-joint
MLX network, saves weights, compares controllers on fresh goals and drives the Swift viewer.

The first example moves a simulated SO-101 to six commanded joint angles. It does not
observe the cube, infer an end-effector pose, grasp objects or control physical hardware.

## Development and joint reach

For the self-contained manipulation example, start with the [quick start](../README.md#quick-start)
and [tabletop guide](TABLETOP.md). The instructions here cover the separate reach task. setup

Use an Apple silicon Mac with Swift, the macOS SDK, Python 3.12 and uv. Build a
[steel-metal](https://github.com/skild-ai/steel-metal) checkout with the Python bindings
and Viewer. Keep its checkout outside this package. Set both paths to absolute paths.

```bash
export STEEL_METAL_PATH="/path/to/steel-metal"
export SCENE="/path/to/saved SO-101 scene"
swift build -c release --package-path "$STEEL_METAL_PATH" --product SteelC
swift build -c release --package-path "$STEEL_METAL_PATH/Viewer" --product steel-viewer
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e "$STEEL_METAL_PATH/python" -e '.[learn,lerobot,test]'
./viewer/build.sh
python -m pytest -q
```

The example expects a Newton scene folder with scene.json and scene.bin. One way to make
it is to add a fixed SO-101 above a table in the Steel editor and use Save As. Match the
six joint names in [the task](../examples/so101.json). Use a stable initial pose clear of
other objects. The original test included a cube on the table. The scene, robot assets,
Steel binaries and trained weights stay external to this repository.

The optional Swift bridge currently uses the release object files and modules produced
by Swift's macOS build system. Rebuild it whenever Steel changes. A different product
layout or Swift toolchain may require adapting viewer/build.sh.

## Train and run

```bash
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix all "$SCENE" --task examples/so101.json
cubix view "$SCENE" --task examples/so101.json
```

The window runs the MLX policy for one 60-frame episode and holds the final commands.
Reset starts another episode with the same goal. Add `--replay` to drive the simulation
from the recorded commands instead. Add `--check` to either mode to compare every joint
with the Python trace before and after reset, without opening a window.
Run `./tests/smoke.sh "$SCENE"` for the whole sequence in a separate run directory.

| Command | Main output under runs/so101 |
| --- | --- |
| demo | expert.npz with states, goals, targets, rewards and success flags |
| train | policy.safetensors and training.json |
| evaluate | evaluation.json, evaluation.npz and a single-world replay.json |
| all | demo, train and evaluate in sequence |

Each command takes the scene folder, `--task` and an optional `--run` directory.
Choose a fresh directory to keep previous outputs. The defaults use 32 parallel worlds,
seed 42 for demonstrations and seed 43 for evaluation. For a new evaluation, use
`cubix evaluate "$SCENE" --task examples/so101.json --seed 44`.
The two scene files and task file are fingerprinted. Editing any of them requires a fresh
run. The viewer checks the evaluated model's digest before running it live.

## Extending Cubix

- [Task and rollout](../cubix/task.py) define the Environment and Policy protocols. A policy
  receives two float32 matrices of shape (worlds, joints), measured and desired positions
  in radians. It returns absolute drive targets in the same order. A new controller can
  be a single Python callable. See tests/test_task.py for a simulator-free example.
- [Steel adapter](../cubix/steel.py) resolves named joints and uses scene timing. Each control
  interval spans one frame. The MLX path gathers observations from Metal buffers and
  passes MLX target arrays into Steel. NumPy remains useful for scripted baselines,
  file I/O and metrics. The Swift window uses a synchronous host callback.
- [MLX trainer](../cubix/learn.py) learns bounded target increments from position error.
  It requires Metal and has no Torch dependency. Its shared scalar network ignores
  cross-joint interactions. Success means all six errors stay within 0.04 radians
  for the final six frames. Compare against both the scripted expert and a hold controller.
- [Viewer bridge](../viewer/Bridge.swift) uses Steel's Controller and SimulationSession.
  The viewer checks joint positions only. Object contacts and poses need separate tests.
- [LeRobot adapter](../cubix/lerobot.py) reads local v3.0 numeric Parquet episodes via PyArrow.
  No video decoding, model conversion or automatic mapping to a robot is performed.
  Map the feature names, units, sampling rate and action semantics before using external
  demonstrations for a particular task.

```bash
cubix import-lerobot /path/to/local/dataset --episode 0 --output episode-0.npz
```

The dataset root must contain meta/info.json and data/. The adapter preserves source
metadata, frame indices, timestamps, state and action vectors. It refuses to overwrite
an existing output. See [LeRobotDataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).
