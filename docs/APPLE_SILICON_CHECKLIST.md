# Apple Silicon verification playbook (`feat/full-stack-maturity`)

This checklist verifies the Apple silicon, Metal, Steel, MLX Swift, and AppKit/SwiftUI layers
added on branch `feat/full-stack-maturity`. Every portable Python module and the public
`CubixRuntime` SwiftPM library (including cross-language `--golden` parity) are already
verified in GitHub Actions (`ubuntu-24.04` and `macos-15`). Use this guide on an Apple
silicon Mac (or hand it directly to Codex on your Mac) to complete native compilation and
hardware validation.

> Keep all Metal runs serialized with Steel's GPU lock (`$STEEL_METAL_PATH/Tools/gpu_lock.sh`).
> Use disposable folders under `runs/` for every check. Do not claim hardware validation until
> the commands below pass locally.

## 1. Pull branch and verify portable baseline

```bash
git fetch origin
git checkout feat/full-stack-maturity
git status --short --branch
python3 tests/public_tree.py
swift run -c release RuntimeChecks
swift run -c release RuntimeChecks --golden tests/golden/runtime_vectors.json
```

**Expected:** all three commands exit `0` with `Golden parity verified...` printed.

## 2. Type-check all Swift modules together (`check-swift.sh`)

Run this first to catch any Swift 5/6 or MLX Swift / SteelViewer API mismatch before full
linking:

```bash
./scripts/check-swift.sh
```

**What to watch / patch if needed:**
- `Sources/CubixLearning/ACT.swift` and `PPO.swift` use `MLX` 0.32.3 primitives (`MLX.tanh`,
  `MLX.exp`, `MLX.maximum`, `MLX.clip`, `MLX.mean`, `MLX.square`, `MLX.std`, `valueAndGrad`).
- `viewer/ObjectGoals.swift` uses `Collision` (`RigidContactBinding`, `RigidContactCPUProducer`)
  matching `viewer/Placement.swift`.
- `Sources/CubixSteel/Environment.swift` and `Bindings/SteelAPI.swift` add `bodyPoses(named:)`
  and ABI v2 exports (`cubix_abi_version`, `cubix_info`, `cubix_joint_limits`, `cubix_body_poses`).

If `swiftc -typecheck` flags any signature mismatch against your locally cached Steel or MLX
revision, fix it directly on this branch and re-run `./scripts/check-swift.sh` until clean.

## 3. Build native runtime, CLI, and Studio app

```bash
./scripts/build-runtime.sh
./scripts/build-app.sh
```

Verify exported C ABI v2 symbols in `.build/libCubixSteel.dylib`:

```bash
nm -gU .build/libCubixSteel.dylib | grep cubix_
```

**Expected symbols:** `cubix_create`, `cubix_step`, `cubix_close`, `cubix_abi_version`,
`cubix_info`, `cubix_joint_limits`, `cubix_body_poses`.

## 4. Verify zero v1 regression on existing hardware suites

Close any open Cubix Studio window first, then run from the repository root:

```bash
source scripts/setup.sh
python -m pytest -q
export CUBIX_APP_DIR="$PWD/.build/Cubix Studio.app"
./tests/workspace.sh
./tests/authoring.sh starts templateClick emptyClick geometry cameras training rgbPair
CUBIX_TUTORIAL_CHECK=1 "./Cubix Pick and Place.command" --wrist
```

If you also keep a saved SO-101 scene (`export SCENE="/path/to/saved-so101"`):

```bash
./tests/native.sh
./tests/contacts.sh --compare
```

**Acceptance criteria:** every existing v1 workflow, hash check, placement check, RGB pair
comparison, and reopen check continues to pass unchanged.

## 5. Verify new maturity features on Metal

### 5a. Headless PPO and ACT via `cubix-native`

```bash
source scripts/setup.sh
export LOCK="$STEEL_METAL_PATH/Tools/gpu_lock.sh"
trial=$(mktemp -d "$PWD/runs/maturity.XXXXXX")

# 1. Train & evaluate PPO (multi-joint Actor-Critic)
"$LOCK" .build/cubix-native train-ppo "$SCENE" "$trial/PPO.safetensors" 4 8
"$LOCK" .build/cubix-native evaluate-policy "$SCENE" "$trial/PPO.safetensors" PPO 4
```

### 5b. C ABI v2 from Python (`cubix.make` + `joint_limits` + `body_poses`)

```bash
"$LOCK" python - "$SCENE" <<'PY'
import sys, cubix
with cubix.make("JointReach", scene=sys.argv[1], num_envs=2, device="metal", seed=42) as env:
    assert env.abi_version == 2, f"Expected ABI v2, got {env.abi_version}"
    low, high = env.joint_limits()
    assert len(low) == 6 and (low < high).all()
    env.reset()
    poses = env.body_poses(["gripper"])
    assert poses.shape == (2, 1, 7)
    print("ABI v2 verified:", poses.shape, "limits:", low.round(3), high.round(3))
PY
```

### 5c. Interactive Studio walkthrough for new capabilities

Launch `"./Cubix Studio.command"` and verify:

1. **Relative goal + contact requirement (Task → Scene goal):**
   - Load the SO-101 template, open **Task → Scene goal**, select **Cube**, move it onto the
     bowl, set **Reference → Bowl**, toggle **Require contact**, and click **Save task**.
   - Verify the target list shows `rel Bowl · contact` and **Train → Train on Metal** completes
     without shape errors (`samples` stored with 7 channels, `TrainingFeedback` updates cleanly).
2. **Episode curation (Demonstrate):**
   - Record two successful episodes under **Joint reach** with the wrist RGB sensor selected.
   - In **Project recordings**, mark one episode **Held-out** and verify `curation.json` is
     created in the experiment directory while the source `.safetensors` / `.mp4` stay untouched.
3. **ACT & PPO training (Train):**
   - Click **Train ACT policy** (verifies training uses only non-held-out episodes, writes
     `ACT.safetensors` with `architecture: ACT-v1`, and runs temporally ensembled rollouts in
     **Evaluate**).
   - Select **Method → RL · PPO**, run **Train on Metal**, and verify `PPO.safetensors` appears
     in **Evaluate** and replays cleanly.
4. **Shuffled-RGB negative control (Evaluate):**
   - Select `RGB` or `ACT`, run once normally, then toggle **Shuffled-RGB control** on and run
     again. Verify the status bar reports `Shuffled-RGB control` and the review inspector compares
     `Original` against `Shuffled RGB`.

### 5d. Scripted visual controls and frozen ACT transfer

Quit Studio and run from the checkout after building the app. The authoring check
prints a fresh directory under `runs/`. Set `authoring` to that exact directory.

```bash
export CUBIX_APP_DIR="$PWD/.build/Cubix Studio.app"
./tests/authoring.sh actPair visualPlacement
authoring=runs/authoring.XXXXXX
./tests/act-grid.sh "$authoring/visualPlacement/Transfer"
```

`actPair` tests ACT joint reach with a held-out recording and shuffled images.
`visualPlacement` trains RGB and ACT on one successful wrist demonstration and
scores both at two starts with live and shuffled images. These checks require
valid trials and finite scores. Task misses are reported as measurements.

The grid launcher uses Steel's GPU lock, copies the Transfer project to a fresh
directory and verifies the ACT checkpoint by SHA-256. To repeat a **frozen** test,
reuse the same Transfer directory. Rerunning authoring trains new weights.

- The tray stays fixed. Test 43 distinct new cube starts once each, with three
  live runs each at the demo (215, −46) and prior offset (209, −46) in mm.
- At both anchors, replay the demo actions (`expert`), each anchor's first live
  action sequence (`open215`, `open209`), demo images with live joints (`demoRGB`),
  and predictions from demo images and demo joints (`teacher`).
- The report requires all 59 traces, checks the resets and independently scores
  the 15-frame placement criterion. It compares anchor actions and controls
  against NumPy inference or the corresponding action tape. Only the 43 new
  starts count toward transfer. This local grid is a diagnostic once examined.

The launcher prints the grid directory containing `plan.json`, `weights.sha256`
and `scores.csv`. To rescore it without Metal, use the same checkout and Python
environment with SciPy and the tabletop scene available.

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python tests/act_grid.py report runs/act-grid.XXXXXX
```

### 5e. Controlled multi-camera Spatial Softmax ACT benchmark (`ACT-v2`)

Keep the existing `ACT-v1` baseline (`tests/act-grid.sh`) untouched. The controlled benchmark
collects verified diverse and recovery demonstrations across varied cube and container
positions, freezes all trained models with SHA-256 digests, and evaluates six conditions
(`baseline_act_v1`, `joints_only`, `wrist_cnn`, `multicam_cnn`, `wrist_cnn_shuffled`,
`multicam_cnn_shuffled`) on identical strictly held-out test layouts (`>= 2.0 mm` disjoint
from every training position).

Run a fast end-to-end smoke pass first (~24 demos, 10 held-out layouts):

```bash
export CUBIX_APP_DIR="$PWD/.build/Cubix Studio.app"
./tests/visual-benchmark.sh --preset quick --container tray
```

Then run the full controlled benchmark (100 diverse + 25 recovery demos, 25 strictly held-out
layouts, varied cube ±10 mm and container ±6 mm) on both `tray` and `bowl`:

```bash
./tests/visual-benchmark.sh --preset full --container tray
./tests/visual-benchmark.sh --preset full --container bowl
```

Each run writes `benchmark_plan.json`, `collection_summary.json`, `models/*.sha256`,
`benchmark_scores.csv`, `benchmark_summary.json` and `benchmark_report.md` inside a disposable
`runs/visual-benchmark.XXXXXX` folder. To re-verify SHA-256 digests, 15-frame placement
scores, NumPy/Swift forward-pass parity, and pinch-XY spatial tracking slopes offline without
Metal:

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python tests/visual_benchmark.py report runs/visual-benchmark.XXXXXX
```

## 6. Recording hardware results

Once steps 1–5 pass on Apple silicon, record the hardware model, macOS/Swift version, exact
commands, observed metrics, and any remaining boundaries in [STATUS.md](STATUS.md) before
opening or merging a PR to `main`.
