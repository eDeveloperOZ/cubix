# Development and joint reach

For the self-contained manipulation example, start with the [quick start](../README.md#quick-start)
and [tabletop guide](TABLETOP.md). The instructions here cover the separate reach task.

Local robot learning on Apple silicon. Cubix runs a small goal-conditioned joint controller
on a saved Steel scene. It collects scripted demonstrations, trains a shared per-joint
MLX network, saves weights, compares controllers on fresh goals and drives the Swift viewer.

The first example moves a simulated SO-101 to six commanded joint angles. It does not
observe the cube, infer an end-effector pose, grasp objects or control physical hardware.

## Manual setup for an external Steel checkout

Use an Apple silicon Mac with Swift, the macOS SDK, Python 3.12 and uv. Build a
[compatible Steel checkout](https://github.com/eDeveloperOZ/steel-metal/tree/0b8ca0ed1701fe8fa2762837487976920c57d829)
with Python bindings, Viewer and SteelViewerEditor. Keep its checkout outside this package. Set both paths to absolute paths.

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

## Native development

Run from the checkout in Bash. The tested build uses arm64 macOS 27.2.1,
Swift 6.4.2 Command Line Tools, uv, Python 3.12 during assembly, and Git.
The app and its two bundled dylibs target arm64 macOS 14.0. There is no
maximum OS version check. Deployment target and build-host requirements
are separate. Older system releases still need hardware verification.

```bash
./scripts/build-app.sh
./scripts/build-runtime.sh
./scripts/check-swift.sh
.build/release/RuntimeChecks ".build/Cubix Studio.app/Contents/Resources/tabletop" | .venv/bin/python tests/check_ik.py
source scripts/setup.sh
uv pip install --python .venv/bin/python pytest ruff
python -m pytest -q
ruff check cubix tests scripts Benchmarks
export SCENE="/path/to/saved SO-101 scene"
export LOCK="$STEEL_METAL_PATH/Tools/gpu_lock.sh"
mkdir -p runs
trial=$(mktemp -d "$PWD/runs/native.XXXXXX")
"$LOCK" .build/cubix-native train "$SCENE" "$trial/Imitation.safetensors" 4
"$LOCK" .build/cubix-native evaluate "$SCENE" "$trial/Imitation.safetensors" 4
"$LOCK" python tests/check_native.py "$SCENE"
Benchmarks/run.sh native
```

If using the SDK only, set STEEL_METAL_PATH and STEEL_METAL_RESOURCES
to the pinned checkout and its Viewer/.build/release folder. Set
CUBIX_RUNTIME_LIB to override the checkout-relative dylib. The CLI uses
a deterministic diagonal grid in examples/so101.json's limits. Training
and evaluation on this grid test reload, not generalization.

```python
import os
import cubix

with cubix.make("JointReach", scene=os.environ["SCENE"], num_envs=4,
                device="metal", seed=42) as env:
    q = env.reset()
    for _ in range(env.task.horizon):
        actions = env.task.expert(q, env.goals)  # replace with your policy
        q, reward, terminated, truncated, info = env.step(actions)
    print(info["success"])
```

q, goals and absolute commands are C-order Float32 [worlds,joints] in
radians, in task file order. The wrapper packs noncontiguous input, borrows
it synchronously, then returns independent NumPy arrays. Do not mutate
inputs during a call. The C ABI receives aligned Float32 pointers plus
element count. Status 1 means size mismatch, 2 means step/reset failure.
Use one owner per handle and close once. Python close is idempotent.
Reward is negative mean absolute joint error per world. Boolean terminated
is true on the last frame, truncated stays false. Success requires the
final hold. Reset all worlds together before another step. This interface
supports JointReach only. World counts other than 1 and 4 need their own
hardware checks.

### Build details

[MLX Swift](https://github.com/ml-explore/mlx-swift/tree/0.32.3) documents
the standalone shader build restriction. scripts/mlx.sh checks out the pinned
Swift API and mlx-c, uses the SwiftPM manifest in scripts/Bindings.swift,
and links Apple's existing 0.32.5 C++ runtime and metallib. Two build-local
C++ calls supply new optional global-scale and attention-window defaults.
The default SwiftPM engine builds the bindings. The scripts expect Swift
6.4's release objects and generated module map. Recheck the C signatures
and policy vectors when changing MLX versions.

The build host originally chose a macOS 27-only wheel. [metal.sh](../scripts/metal.sh)
selects the [macOS 14 arm64 artifact](https://pypi.org/project/mlx-metal/0.32.5/#files)
and verifies its SHA-256 before extraction. Keep the matching libmlx,
libjaccl and mlx.metallib together in Frameworks. They have no interpreter
dependency. The two Steel shader bundles supply .metal source for runtime
compilation. The renderer revision comes from the pinned Steel Viewer's
Package.resolved. The compiler's standalone `metal` executable is unnecessary.
An empty cache needs network. A built application runs offline.

### Isolated build and hardware acceptance

To exercise the last local commit independently, start at the repository
root. This creates a separate directory without copying ignored files.

```bash
set -euo pipefail
fresh=$(mktemp -d "/private/tmp/Cubix build.XXXXXX")
git archive HEAD | tar -xf - -C "$fresh"
(
    cd "$fresh"
    unset STEEL_METAL_PATH METAL_SIM_RENDERER_PATH
    export CUBIX_CACHE="$PWD/cache" UV_CACHE_DIR="$PWD/uv-cache"
    ./scripts/build-app.sh
    ./scripts/build-runtime.sh
    ./scripts/check-swift.sh
)
```

Python package versions for the CPython 3.12 build are in
[build-constraints.txt](../scripts/build-constraints.txt). The default
SwiftPM cache is shared across builds. To verify a fresh dependency fetch,
run these additional commands in the isolated copy.

```bash
export CUBIX_CACHE="$PWD/cache"
source scripts/metal.sh
swift package --package-path "$CUBIX_CACHE"/steel-metal/*/Viewer --scratch-path "$PWD/resolve-viewer" --disable-dependency-cache --force-resolved-versions resolve
swift package --package-path .build/SwiftMLX --scratch-path "$PWD/resolve-mlx" --disable-dependency-cache --force-resolved-versions resolve
```

For the acceptance run use the original repository after both builds.
Supply absolute paths. Use a v1 project with the same scene, default joint
task and four-world training data for the independent training comparison.
Each script uses Steel's lock. Leave the product checkout and its lock alone.

```bash
set -euo pipefail
export SCENE="/path/to/saved SO-101 scene"
export CUBIX_REFERENCE_PROJECT="/path/to/reference/projects/UUID"
image=$(./scripts/build-dmg.sh | tail -1)
CUBIX_INSTALLED_APP=$(./tests/install.sh "$image")
export CUBIX_INSTALLED_APP
CUBIX_BENCH=1 ./tests/native.sh
./tests/headless.sh
./Benchmarks/idle.sh
```

`tests/install.sh` mounts the image read-only, copies Studio to a temporary
Applications directory, checks the binaries and shader resources and
detaches the image. The suite runs the installed copy with an empty search
path and no interpreter override, then runs explicit conversion checks
with the checkout build. The Python test harness reads results separately.
For legacy model fixtures use the additional check below. It makes private
copies before evaluation. Supply any number of legacy UUID directories.

```bash
export CUBIX_WRIST_RUN="/path/to/original/wrist"
export CUBIX_TUTORIAL_RUN="/path/to/original/tabletop"
./tests/compat.sh /path/to/projects/UUID /path/to/projects/ANOTHER-UUID
```

The wrist run must contain xy.safetensors, vision.safetensors and the
reference vision-results.json. The tutorial run supplies transfer.safetensors.
See [runtime interfaces](RUNTIME.md) for buffer ownership and UI integration.

### Local packaging

`./scripts/build-dmg.sh` packages the current build and an Applications
link into an ignored, timestamped image and verifies it with hdiutil.
Build the latest app first. This is a local engineering build. Before
a public release audit redistribution of every renderer dependency, mesh,
shader and library. With explicit release authorization, use a Developer
ID to sign nested libraries then the bundle with the hardened runtime,
verify the signature and Gatekeeper assessment, sign the DMG, submit
with notarytool, staple the ticket and test on a clean machine.
