# Engineering handoff

Keep this file short. Replace the current result and next experiment when they change.
Git records the history. Include the date, hardware, command, acceptance criteria,
observed results and any unverified boundary.

## 2026-12-20 · Spatial Softmax multi-camera ACT-v2 & controlled benchmark (`feat/full-stack-maturity`)

Builds on the preserved `ACT-v1` baseline and frozen transfer grid (`tests/act-grid.sh`) to address
single-demo covariate shift and limited spatial sensitivity:

- **High-resolution sensor & disjoint splits (`CubixRuntime` + Python):** Added `RGBFrame` /
  `RGBFrameSensor` (exact 8 × 8 integer box average `45 × 80 × 3` `UInt8`) and
  `PlacementBenchmarkPlan` / `generate_benchmark_plan` enforcing strict coordinate separation
  (`>= 2.0 mm`) between training (nominal + recovery) and held-out layouts via `ResetStream`.
- **Spatial Softmax 2D CNN multi-camera `ACT-v2` (`Sources/CubixLearning/VisualACT.swift` +
  `cubix/visual_act.py`):** Per-camera 3-layer NHWC Conv2D + Spatial Softmax (64 expected `(x, y)`
  keypoints per camera) fused with `[q, q_vel]` and a 3-layer residual action-chunk decoder
  (`chunkSize = 12`, `ensembleDecay = 0.05`, cosine LR decay, mild proprioception/color jitter).
  `LearnedPolicy` supports `ACT-v2` alongside untouched `ACT-v1`.
- **Automated diverse + recovery collection & 6-condition benchmark (`Apps/CubixStudio/VisualBenchmarkChecks.swift`,
  `tests/visual_benchmark.py`, `tests/visual-benchmark.sh`):** Collects physically verified
  Pick & Place demonstrations across varied cube and receptacle poses including approach-phase
  perturbation-recovery trajectories (filtered by 15-frame `Objective.placement`), freezes
  `baseline_act_v1`, `joints_only`, `wrist_cnn` and `multicam_cnn` checkpoints with SHA-256
  digests, and evaluates all six conditions (including `wrist_cnn_shuffled` and
  `multicam_cnn_shuffled`) on identical strictly held-out layouts with independent NumPy
  forward-pass parity and pinch-XY spatial tracking regression.
- **Verified on Linux (`ubuntu-24.04` + Python 3.12):** `python -m pytest -q` (134 passed,
  including golden parity, Spatial Softmax, `ACT-v2`, disjoint split and synthetic end-to-end
  benchmark report), `python3 -c "import cubix"`, `bash -n tests/visual-benchmark.sh`, and
  `python3 tests/public_tree.py`.

### 2026-12-21 · Apple M1 visual placement results

**The two-camera model placed 5/25 on the tray and 0/25 in the bowl. ACT-v1 placed 3/25 and 7/25.**
One training seed (42) per run. The controls and held-out evaluations used frozen weights.
The runs used a 16 GB M1, macOS 27.3, Swift 6.4.4, MLX Swift 0.32.3, MLX 0.32.5,
Steel `7b26b77` and Python 3.12.13. On top of `2579bf7`, `ea2ad8a` marks the local
`collectAttempt` function `@MainActor` so it can call the isolated simulator synchronously.
The model code, splits, thresholds, ACT-v1 and its grid are unchanged.

- `python3 tests/public_tree.py` checked 232 paths and `.venv/bin/python -m pytest -q` passed 134 tests.
  `swift run -c release RuntimeChecks` passed both normally and with
  `--golden tests/golden/runtime_vectors.json`. The local SwiftPM wrapper used
  `--disable-sandbox -debug-info-format none` and a writable module cache.
- `./scripts/check-swift.sh`, `./scripts/build-runtime.sh`, `./scripts/build-app.sh` and
  `bash tests/check_metal.sh "$CUBIX_APP_DIR"` passed. All seven ABI exports were present.
  Studio reused a cached ICNS after a byte comparison of the entire iconset.
  A locked Metal probe verified a 256-byte GPU write on Apple M1.
- [Section 5e](APPLE_SILICON_CHECKLIST.md#5e-controlled-multi-camera-spatial-softmax-act-benchmark-act-v2)
  ran in three fresh `runs/` directories under the shared Steel GPU lock. Wall times in order
  were 1,031.53 s, 3,138.39 s and 6,094.71 s. No OOM or reduced presets.

```bash
export CUBIX_APP_DIR="$PWD/.build/Cubix Studio.app"
./tests/visual-benchmark.sh --preset quick --container tray
./tests/visual-benchmark.sh --preset full --container tray
./tests/visual-benchmark.sh --preset full --container bowl
```

Quick used 300 baseline steps and 600 steps per ACT-v2 model. Full used 600 and 1,500
with cube ±10 mm and receptacle ±6 mm. Both full plans had identical coordinates.
Each run trained all four models on the same accepted episodes. All 48 accepted recovery
episodes used the full perturbation. Nine accepted bowl demos used a release bias retry.

Each training cell gives elapsed seconds / peak Studio physical footprint in MiB
sampled at about 10 Hz. Memory includes the process and its caches. Counts refer to
layouts, with recovery included in accepted demonstrations.

| Run | Accepted | Recovery | ACT-v1 | Joints | Wrist | Both | Eval peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quick tray | 21/24 | 5/6 | 0.87 / 443 | 0.70 / 549 | 6.16 / 774 | 11.08 / 1076 | 1175 |
| Full tray | 87/100 | 21/25 | 2.34 / 1353 | 1.56 / 1073 | 17.51 / 1695 | 33.56 / 2323 | 2510 |
| Full bowl | 93/100 | 22/25 | 2.27 / 1434 | 1.70 / 1161 | 16.66 / 1808 | 30.59 / 2461 | 2639 |

Scores use the same 15-frame placement test. Closure is the first jaw reading below
0.4 rad after the maximum in the first 45 frames, averaged over trials with a crossing.

| Run | Condition | Bilateral | Lifted | Placed | Rate | Mean reward | Median final XY (mm) | Pinch@75 slope (X, Y) | Pinch@75 R² (X, Y) | Mean closure frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Quick tray | `baseline_act_v1` | 0/10 | 0/10 | 0/10 | 0.0% | -1.000 | 120.11 | (0.02, -0.04) | (0.01, 0.03) | 45.0 |
| Quick tray | `joints_only` | 10/10 | 10/10 | 0/10 | 0.0% | 0.628 | 10.79 | (0.42, -0.01) | (0.96, 0.01) | 67.0 |
| Quick tray | `wrist_cnn` | 0/10 | 0/10 | 0/10 | 0.0% | -1.000 | 144.06 | (0.35, 0.04) | (0.36, 0.01) | 53.9 |
| Quick tray | `multicam_cnn` | 3/10 | 2/10 | 0/10 | 0.0% | -0.779 | 120.42 | (-0.34, 3.39) | (0.16, 0.39) | 54.3 |
| Quick tray | `wrist_cnn_shuffled` | 0/10 | 0/10 | 0/10 | 0.0% | -1.000 | 140.76 | (0.00, 0.00) | (0.00, 0.00) | 50.0 |
| Quick tray | `multicam_cnn_shuffled` | 0/10 | 0/10 | 0/10 | 0.0% | -1.000 | 156.20 | (1.94, 1.65) | (0.13, 0.82) | 32.0 |
| Full tray | `baseline_act_v1` | 5/25 | 5/25 | 3/25 | 12.0% | -0.446 | 121.75 | (0.52, -0.07) | (0.47, 0.05) | 67.5 |
| Full tray | `joints_only` | 21/25 | 20/25 | 0/25 | 0.0% | -0.023 | 34.88 | (0.30, -0.05) | (0.93, 0.11) | 63.0 |
| Full tray | `wrist_cnn` | 0/25 | 0/25 | 0/25 | 0.0% | -1.000 | 122.28 | (0.02, 0.62) | (0.01, 0.21) | 50.9 |
| Full tray | `multicam_cnn` | 16/25 | 16/25 | 5/25 | 20.0% | 0.499 | 17.32 | (0.47, 1.21) | (0.29, 0.45) | 78.8 |
| Full tray | `wrist_cnn_shuffled` | 0/25 | 0/25 | 0/25 | 0.0% | -1.000 | 123.41 | (0.00, 0.00) | (0.00, 0.00) | 39.0 |
| Full tray | `multicam_cnn_shuffled` | 0/25 | 0/25 | 0/25 | 0.0% | -1.000 | 186.19 | (0.00, 0.00) | (0.00, 0.00) | 13.0 |
| Full bowl | `baseline_act_v1` | 18/25 | 18/25 | 7/25 | 28.0% | 0.768 | 11.89 | (0.16, -0.07) | (0.20, 0.52) | 80.4 |
| Full bowl | `joints_only` | 21/25 | 21/25 | 0/25 | 0.0% | 0.230 | 21.50 | (0.14, -0.05) | (0.26, 0.13) | 65.0 |
| Full bowl | `wrist_cnn` | 0/25 | 0/25 | 0/25 | 0.0% | -1.000 | 122.20 | (0.03, -0.21) | (0.01, 0.03) | 48.7 |
| Full bowl | `multicam_cnn` | 0/25 | 0/25 | 0/25 | 0.0% | -1.000 | 125.01 | (0.99, 3.15) | (0.76, 0.16) | 44.2 |
| Full bowl | `wrist_cnn_shuffled` | 0/25 | 0/25 | 0/25 | 0.0% | -1.000 | 126.72 | (0.00, 0.00) | (0.00, 0.00) | 22.0 |
| Full bowl | `multicam_cnn_shuffled` | 0/25 | 0/25 | 0/25 | 0.0% | -1.000 | 142.37 | (0.00, 0.00) | (0.02, 0.04) | 22.0 |

The bowl baseline crossed the threshold in 22/25 trials. All other rows had a crossing
in every trial. All 201 accepted demos crossed at frame 93, with median pinch height
16.5 mm above the table. The wrist CNN closed at median heights 51.4 mm (full tray)
and 55.3 mm (bowl). With both cameras the corresponding heights were 22.2 and 64.4 mm.
Ten of the eleven unsuccessful two-camera tray lifts failed to maintain exclusive tray
contact for the last 15 frames. Joints-only still held the cube at the end of 19/25 bowl trials.

**Independent checks.** All 12 model SHA-256 digests and 360 evaluation scores passed
`VECLIB_MAXIMUM_THREADS=1 .venv/bin/python tests/visual_benchmark.py report "$run"`.
A local NumPy recheck also verified every saved demonstration, actual recovery commands
and the saved shuffled inputs. Replaying two saved trials per image condition and every
joints-only trace (using `q` directly because there is no image file) covered 22,320 commands.
Maximum errors before report rounding were approximately 1.1921e-7, 1.2666e-7 and
1.1921e-7 rad in run order, below 2e-4 rad.

**Split scope.** The 2 mm rule uses joint Euclidean distance in cube XY and receptacle XY.
Minimum distances to accepted training layouts were 2.00, 2.06 and 2.06 mm. In the full
runs, 25/25 tray and 24/25 bowl test cube positions were within 2 mm of an accepted
training cube position. Bowl `heldout_011` shared cube XY with `train_033` at a different
target. No condition placed there, leaving the baseline at 7/24 when excluded.
The tray collector rejected `train_033`.

## 2026-12-20 · Full-stack maturity (`feat/full-stack-maturity`)

Branch `feat/full-stack-maturity` adds relative/contact/multi-stage manipulation
scoring, `ActionChunkBuffer` temporal ensembling, `WorldLifecycle`, multi-sensor
contracts, frozen `SplitManifest`/`EvaluationReport`, `EmbodimentContract` and
multi-episode LeRobot v3 tools, the non-SO-101 `Planar2DOF` conformance fixture,
C ABI v2 extensions, MLX Swift `ACT`/`PPO`/`ShuffledFrameControl`, and Studio/CLI
integration.

- Verified on Linux (`ubuntu-24.04` + local Python 3.12): `python3 tests/public_tree.py`,
  `python -m pytest -q` (120 tests including cross-language golden parity and static Swift
  contract checks), `cubix conformance`, and stdlib-only `import cubix`.
- Verified on GitHub Actions `macos-15`: `swift run -c release RuntimeChecks` and
  `swift run -c release RuntimeChecks --golden tests/golden/runtime_vectors.json`.

### 2026-12-21 · Apple M1, macOS 27.3, Swift 6.4.4, Python 3.12.13

Local checks from `a1f9af6` with working-tree changes. Rebuilt pinned Steel, SteelViewer
and MLX Swift for SDK 27.3 after SDK 27.2 module errors. SwiftPM required
`--disable-sandbox -debug-info-format none` and a writable module cache in this session.

- `python3 tests/public_tree.py` checked 220 paths. `python -m pytest -q` passed 120 tests
  after limiting discovery to `tests/` to exclude cached dependency suites under `runs/`.
- `swift run -c release RuntimeChecks`, `swift run -c release RuntimeChecks --golden tests/golden/runtime_vectors.json`,
  `./scripts/check-swift.sh`, `./scripts/build-runtime.sh` and `source scripts/setup.sh` passed.
  `nm -gU .build/libCubixSteel.dylib | grep cubix_` showed all 7 exports. Python read ABI 2.
- `./scripts/build-app.sh` failed at `iconutil`, then built with a cached ICNS after
  `diff -qr` verified identical iconsets. `bash tests/check_metal.sh "$CUBIX_APP_DIR"` passed.
  `./tests/steel-input.sh` passed 29 cases. `.build/release/RuntimeChecks ".build/Cubix Studio.app/Contents/Resources/tabletop" | python tests/check_ik.py`
  matched 40 planner comparisons with maximum error 0.0 rad.
- Local Swift probe `bash "$trial/reopen/test.sh"` reopened a disposable v1 scene and
  reproduced both task hashes. Tagging a demo held-out preserved its bytes and task hash.

Metal runs used Steel's shared GPU lock and disposable directories under `runs/`.
`swift "$here/MetalCheck.swift"` saw no device inside the sandbox. In Terminal it
verified 256 bytes on Apple M1. Python independently checked saved traces.

- `./tests/workspace.sh` passed, including legacy import, reopen and fork.
  `CUBIX_TUTORIAL_CHECK=1 "./Cubix Pick and Place.command" --wrist` completed 248 frames.
  `./tests/contacts.sh --compare` passed. The scripted grasp reached 65.78 mm
  with 67 bilateral frames and settled in the bowl.
- `./tests/authoring.sh starts templateClick emptyClick geometry cameras training rgbPair`
  failed the independent wrist grid comparison once. On rerun all 7 modes passed
  with the same 0.0001 tolerance, including 4/4 RGB joint-reach evaluations at
  X = 215 and 180 mm before and after reopen. The first mismatch is unexplained.
- **`./tests/native.sh` failed.** It first stopped at a tray copy intersecting
  SO-101. After the duplicate placement fix, the RGB action check matched 60
  frames (max error 0.0 rad) and both tray layouts passed. The original bowl
  evaluation then missed after 14/16 successful training trials.
  `.venv/bin/python "$t/check-bowl.py" "$native/1"` reproduced the
  failure and matched all IK commands (max error 0 rad). The cube remained in
  contact with the bowl for the final 15 frames at 12.776–12.777 mm XY error
  versus the unchanged 12 mm limit. The varied bowl evaluation did not run.
- Ran the remaining native checks separately via `./runs/Cubix-Native-Tail.command`.
  `python tests/check_native.py "$SCENE"` passed with 1 and 4 worlds, including reset.
  `CUBIX_VISION_CHECK=1` averaged 0.129 mm wrist localization error.
  `CUBIX_TRACK_CHECK=1` completed the pull with 6 corrections.
  `python tests/check_vision.py "$trial/vision"` aligned 248 images and passed 16/16
  layouts with wrist localization and known bowl positions. `python tests/check_standalone.py "$trial"`
  verified 21 episode scores and 248 timestamps, including the recorded bowl miss.
- `.build/cubix-native train-ppo "$SCENE" "$out/PPO.safetensors" 4 8` and
  `.build/cubix-native evaluate-policy "$SCENE" "$out/PPO.safetensors" PPO 4`
  completed twice. Both reported **0/4** held. `python "$here/abi.py" "$SCENE"` verified
  ABI 2, 6 ordered joint limits and finite gripper poses of shape (2, 1, 7).
  `"$here/v1-metal" "$SCENE"` passed create, step, count rejection, reset and
  close for 2 worlds with a C client compiled against the v1 header.
- `.build/cubix-native train-act "$here/demos" "$out/ACT.safetensors" 8` trained
  on one 60-frame wrist recording (MSE 1.3252373e-05).
  `./tests/authoring.sh actPair` trained on one of two recordings (MSE 2.028337e-05).
  Joint reach scored 1/1 with live RGB (0.99426216) and 0/1 shuffled (−0.03055424).
  `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python "$s/assess.py" "$o"` found identical
  RGB, joints and actions across training and held-out recordings. This checks
  camera dependence on one trajectory and cannot measure generalization.

**Visual placement.** `./tests/authoring.sh visualPlacement` trained RGB and ACT
on the same successful 248-frame wrist demonstration with a tray. The test checks
that the trials ran and were scored. Each cell below is one trial.

| Cube start X | RGB | ACT | RGB shuffled | ACT shuffled |
| --- | --- | --- | --- | --- |
| 215 mm (demo) | 0/1 | 0/1 | 0/1 | 0/1 |
| 209 mm | 0/1 | 1/1 | 0/1 | 0/1 |

`VECLIB_MAXIMUM_THREADS=1 .venv/bin/python "$t/measure.py" "$p"` reproduced all
8 scores with Python. At 209 mm ACT lifted 45.99 mm with 75 bilateral contact
frames, final XY error 8.15 mm and reward 2.796302. At 215 mm ACT had no bilateral
contact. `.venv/bin/python "$p/trajectory.py"` verified identical initial joints
and a 6 mm change in cube X alone. One success at one offset cannot establish
reliable transfer.

**Frozen ACT follow-up (same M1).** Local `"$d/Run-ACT-Grid.command"`
used checkpoint SHA-256 prefix `fdd349c39afd`, 248 steps at 30 Hz and unchanged scoring.
Cube X ranged from 207 to 223 mm in 2 mm steps, Y from −54 to −38 mm in 4 mm steps.
At Y = −46 mm, training X = 215 mm scored 0/3 and X = 209 mm scored 3/3.
On the other 43 starts, 10 had bilateral contact, 8 lifted over 20 mm and
4 placed successfully (9.3%). One trial per new position, one scene and checkpoint.
`.venv/bin/python "$d/approach.py" "$b"` measured a 0.78 × 0.34 mm range of
estimated pinch XY at frame 50 across the 16 × 16 mm grid. On the training start
the closing jaw crossed 0.4 rad at frame 58 versus 93 in the demo. By frame 60
the cube had moved 13.5 mm in X versus 0 in the demo.
`VECLIB_MAXIMUM_THREADS=1 .venv/bin/python "$d/analyze.py" "$b"` verified 59/59
scores. `.venv/bin/python "$d/diagnose.py" "$b"` measured the closing times.
Exact demo replay passed at X = 215. Replacing live wrist frames with demo
frames while keeping live joints restored closure at frame 92 and a 67.55 mm
lift, but final XY error was 15.43 mm (12 mm limit). The frozen weights matched
before and after. The 43 single trials measure local transfer only.

**Grid integration check.** Re-ran `./scripts/check-swift.sh`, `./scripts/build-app.sh`
(with the same cached icon), `bash tests/check_metal.sh "$CUBIX_APP_DIR"` and
`swift run -c release RuntimeChecks --golden tests/golden/runtime_vectors.json`.
All passed. `python3 tests/public_tree.py` checked 224 paths.
`.venv/bin/python -m pytest -q` passed 124 tests.
`.venv/bin/python tests/act_grid.py prepare "$run" "$src"` generated the same
59 trial conditions in the same order. After copying the original Metal traces
and sensor inputs, `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python tests/act_grid.py report "$run" "$src"`
reproduced 10 contacts, 8 lifts and 4 placements on the 43 new starts.
The live offset closed at frame 59. Teacher forcing at the demo start closed
at frame 93 but missed at 12.431 mm XY. The original Metal run used a local
instrumented build. The [integrated launcher](APPLE_SILICON_CHECKLIST.md#5d-scripted-visual-controls-and-frozen-act-transfer)
still needs a fresh end-to-end Metal run.

## Studio Developer Preview

### Build 5 · Template placement

On Apple M1, Build 4 blocked a base at the red cube (215, −46, 300) mm,
including rotated placement and a table click at X 155. It reproduced a
misleading load error on the bowl wall. The original click sequence is
unknown. In both builds a direct click on the cube with SO-101 selected selects
Cube without moving either body. The bowl center accepts the cube at
Z 305.2 mm. Both numeric and click wall edits retain the old pose.

After building the app, run the [preview checks](DEVELOPMENT.md#preview-verification)
and the additional placement checks from the repository root.

```bash
CUBIX_APP_DIR="$PWD/.build/Cubix Studio.app" ./tests/authoring.sh templatePlacements rimFeedback cavity starts geometry
```

A 10 mm grid at four rotations gave 624 blocked and 468 clear positions.
The count describes the sweep. Assertions also cover the base core,
partial proxies, duplicated facets, both containment directions, contact,
a gap and 0.1 mm penetration. Four independent reset pose checks took a
median 3.7 ms versus 1.2 ms before wider coverage on the development
build (25 batches, CPU geometry only). Identical poses within one reset
reuse the previous check after mapping each world into description frames.
No result persists between resets.

Visual checks compare meshes with primitives and skip mounting surfaces.
Containment assumes closed meshes. Physics, including limitations on fast
contacts, is unchanged by these checks. Verify unfamiliar assets in Build.

### Build 4 · Start geometry

Build 3 opened the clean template at (0, 0, 300) mm with the arm selected.
One table click at (160.239, 42.986, 300) moved the base into the bowl.
The object checker excluded robots. The base and shoulder have no Steel
colliders. Train opened at four worlds × 60 frames with that invalid start.
The original mouse sequence is unknown.

On Apple M1, run the [preview checks](DEVELOPMENT.md#preview-verification).
Both template buttons delivered zero canvas clicks in isolated windows.
The 13 neutral-pose cases passed, including the bowl at X 130 mm (blocked)
and X 145 mm (clear), the cube at X 100 mm (blocked) and X 105 mm (clear)
and the bowl at Y −120 mm (clear). Invalid clicks and numeric edits left the
prior pose intact. An invalid fourth reset alone stopped the batch before
sampling. Repaired Joint reach ran 4 × 60, producing 240 imitation samples.
A disposable archive with an intersecting start opened with a warning.
Original and current replay were blocked. A repaired copy reopened in Task
with both scene versions and the old experiment, leaving source files intact.

Checks cover inter-entity boxes, cylinders, spheres and capsules with a
0.01 mm contact tolerance. Cylinders use a 64-sided approximation. Links
without collision shapes use triangle clipping against individual box and
cylinder props. Mounting surfaces are excluded from this visual fallback.
Unsupported collision geometry blocks execution. No new robot self-contact
or dynamic collision response is provided. Build playback samples the
visual warning separately. Fast events can be missed.

### Earlier baseline

See [release notes](RELEASE.md), [the five-mode tutorial](../README.md#demo)
and [local verification](DEVELOPMENT.md#preview-verification).
On Apple M1 with Swift 6.4.2 and the developer tools’ Python 3.9.6,
a clean local source checkout in a path containing spaces opened twice
with `"./Cubix Studio.command"`. The next launch reused the bundle.
`CUBIX_TUTORIAL_CHECK=1 "./Cubix Pick and Place.command" --wrist`
completed a 248-frame transfer using newly fitted weights. The wrist
window opened separately. The portable Python suite passed 65 tests.
This used locally mirrored dependencies. A full network install and
hosted CI run are still unverified.

The first preview uses the integrated editor, wrist sensing, recording
playback and contact baseline from fb535ff. The previous hardware
checks below apply to that baseline.

| Controller | Original | Edited | Repeat after reopening |
| --- | --- | --- | --- |
| Wrist RGB, joint target, no bowl | X 215 mm, pass 0.995680 | X 180 mm, pass 0.995229 | Same in reverse order |
| Placement, two training rounds of two worlds | X 215 mm, miss 0.622984 | X 209 mm, pass 2.709317 | Same in reverse order |

Cube Y was −46 mm and body center Z 315 mm. The checks verify actual
starts, staged weight bytes and training files including modification
times. Wrist grids matched 1,728 reference samples before and after View
changes. One scripted recording supplied 60 frames. The placement planner
recomputed paths using a learned release adjustment. Its final training
round passed 2/2 and the original fixed start still missed. These are
regression checks. Neither test establishes generalization.

- `scripts/build-app.sh`, `scripts/build-runtime.sh`, `scripts/check-swift.sh`
  and 65 Python tests passed on that baseline.
- `CUBIX_CONTACT_CATALOG="$CUBIX_APP_DIR/Contents/Resources/tabletop" ./tests/contacts.sh --compare`
  passed including the reference grasp (62.35 mm peak lift). Set
  `CUBIX_LEGACY_FIXTURE` to the resulting disposable `old` directory.
  `./tests/authoring.sh geometry legacyGeometry cameras` verified a 305.2 mm
  interior, inverted support at 341.843 mm versus 340.511 mm, blocked side
  penetration, unchanged legacy files and rejection of a changed wall
  with the same shape count. Wrist translation (−100, 40, 0) mm and 25°
  rotation passed. Static stack placement does not predict dynamic stability.
- `./tests/authoring.sh noVideo rgbPair placementPair` (run in subsets)
  covered both controllers, a blank archive and a manual joint-only episode.
  `./tests/workspace.sh --headless` passed. `./tests/review.sh <rgbPair-run-root>`
  pressed the native buttons in two isolated 1152 × 720 content windows.
  Video reached 1 s with simulation step 0. The second run populated the
  comparison.
- The separate high-speed contact investigation and macOS 14 verification
  remain open. Placement was tested before the final video UI change.
  The delivered binary repeated the RGB and window checks. Legacy NPZ
  metadata was tested in Python. No external distribution or OS claim.

## 2026-12-13 · Fixed-start comparison

Adapted Evaluate from `9e7dc35` and `215663e` only. Added checkpoint-content
checks for comparison, final layout validation and full source-file snapshots
in tests. M1, macOS 27.2.1. With a separate `CUBIX_APP_DIR` and the shared
lock, `./tests/authoring.sh training` passed. Identical trajectory commands
passed at the original goal (reward 3.920) and missed after shifting the
cube 35 mm (−0.095). `./tests/workspace.sh --headless` passed both imitation
starts (0.996 each), blank draft, incompatible layout, mismatched task,
fork and reopen checks. Source scene bytes and modification times stayed
unchanged. Swift checks and 61 Python tests passed. Still open for this
comparison path: RGB and placement runs, interactive review and macOS 14.

## 2026-12-13 · Train feedback

M1, macOS 27.2.1. Separate app, shared GPU lock. `./tests/authoring.sh training`
passed with two worlds and two rounds. Unreachable target 0/2, at-start
control 2/2. Both saved commands and measured 0 mm peak displacement.
Reopen with four worlds selected still reported two. No learned manipulation
demonstrated. Swift checks passed and `python -m pytest -q` passed 61 tests.

## 2026-12-13 · Build and Task authoring

M1, macOS 27.2.1, pinned Steel 0b8ca0e. Separate Authoring Studio
bundle and disposable runs. See [acceptance commands](DEVELOPMENT.md#authoring-acceptance)
and [editing semantics](STUDIO.md#build-and-task-authoring).

- `./tests/authoring.sh geometry cameras typing cameraUI` passed. The
  SO-101 lens moved (−100, 40, 0) mm and turned 25°. Fixed lens error
  was below 0.0001 mm. Wrist RGB stayed selected through an observer
  change, training mode and reopening.
- A native field edit and Return put the goal cube at (180, −46, 300)
  mm with center Z 315 mm. Escape cleared selection. Start stayed at X
  215 mm. Build and Goal rejected tabletop and bowl wall intersections.
  The upright bowl accepted the cube at Z 305.2 mm and the inverted
  bowl supported the authored target at 340.511 mm in the geometry check.
- Swift checks and 61 pytest tests passed. The workspace regression and
  standalone authoring check passed, with four reference scores verified.
  The short trajectory search scored 0/1 on flip and stack. The RGB joint
  check scored 1/1. The static editor checks do not test gripping or
  dynamic stability. Review Build and Task alongside the separate
  evaluation work before integrating.

## 2026-12-13 · Unified native workspace

Product branch based on 56210c4, native app 51a08c4. Apple M1, macOS
27.2.1, Swift 6.4.2 CLT, Steel 0b8ca0e. See the [Studio guide](STUDIO.md),
[storage contract](RUNTIME.md#studio-project-storage) and
[workspace check](DEVELOPMENT.md#native-workspace-acceptance).

- Built with `./scripts/build-runtime.sh` and `./scripts/build-app.sh`.
  `python -m pytest -q` passed 61 tests. `./tests/native.sh` passed on
  the initial integrated development build, including camera, placement,
  cancellation and standalone checks. `./scripts/check-swift.sh` and
  `./tests/workspace.sh --screens` passed on the final product build.
- In two separate processes with the adapter disabled, a fresh SO-101
  template recorded one joint reach episode and fit behavior cloning on
  300 samples. Reopened playback and read-only playback after rewording
  each scored 1/1 with reward 0.99552304. A checkpoint from another task
  was rejected. Save As, a scene revision, an independent working copy
  and legacy-folder import preserved the source files under test.
- Checked the 1152 × 720 content layout, five mode shortcuts, New, Save,
  both launch panels, reduced-motion decision and automated-run bypass.
  No system accessibility settings were changed. The score is a workflow
  regression check for joint reach. General manipulation remains open.
- Next action is a product review. The second machine macOS 14 check is
  pending. The new workspace has not been packaged or published.

## 2026-12-13 · SO-101 contact fidelity

M1, macOS 27.2.1, pinned Steel 0b8ca0e. Run `./tests/contacts.sh --compare`
for [the diagnostic and opt-in upgrade](CONTACTS.md). The free bowl moved
42.55 mm under a side push, under 0.001 mm at rest and during entry.
Bottom, palm and wrist tests passed. The regular grasp metric passed with
67 bilateral frames. Existing projects retain embedded collision shapes.
A 16-world stress replay with a moved bowl still had one transient overlap
above 0.5 mm. Next, isolate the fast squeeze and inspect substep response.
No changes to Studio controls or the solver.

## 2026-12-13 · Headless sensors

M1, macOS 27.2.1, Steel 0b8ca0e. Run
`./tests/headless-sensors.sh runs/sensor-input/plan.json --audit` with
the local [two-layout plan](HEADLESS_SENSORS.md). Six short Metal runs
passed twice. All 366 images per run set matched the recorded grids.
Reset restored poses, joints and clock. The red centroid moved 26.42 px
between layouts. The external Swift scorer accepted both motion episodes
and rejected four controls. No training, grasp or calibration claim.
Studio and CLI builds, Swift checks, 61 Python tests and Ruff passed.
Review the [sensor contract and limits](HEADLESS_SENSORS.md) before UI integration.

## 2026-12-13 · Native integration

M1, macOS 27.2.1, Swift 6.4.2 CLT, Steel 0b8ca0e. Use
[the acceptance commands](DEVELOPMENT.md#isolated-build-and-hardware-acceptance)
and [public interfaces](RUNTIME.md). App build 9751874 targets arm64
macOS 14.0. Local only. The [migration audit](MIGRATION.md) separates
supported paths, optional conversion and remaining platform checks.

- `./tests/clean-build.sh` built Studio, CLI, SDK and DMG from the Git
  tree of 8dabf74 with a new build home, managed CPython 3.12.13 and fresh
  dependency and compiler caches. Renderer a80d38a and Swift Numerics
  1.1.1 matched their locks. Both builds had identical Resources and
  Frameworks. Executables differed and included build-specific paths.
  CLT reported missing search directories. No deployed binary linked
  there. Studio, CLI, SDK and both MLX libraries reported minos 14.0.
- The DMG copy matched its input bundle. The additional installation
  checks verified 47 shader sources, both MLX dylibs and mlx.metallib.
  Removing a shader or damaging the metallib in a disposable copy failed
  validation. With the temporary source, cache and build home moved aside,
  RGB training and evaluation passed and four episodes matched the CPU
  reference. The first installation also opened twice via LaunchServices.
- `tests/native.sh` passed again with the isolated DMG installation and
  the same build paths unavailable. The installed app received an empty
  search path and no adapter. Conversion ran separately in the checkout.
  Python confirmed 23 episode scores in six native groups and another
  four from the converter failure test in `tests/compat.sh`. A manual
  recording, cancellation at update 80, restart and evaluation passed.
  Stop to idle took 12.04 ms in the repeat and the UI heartbeat p95 was
  13.79 ms. See [timings](PERFORMANCE.md#final-m1-validation).
- The first Swift planner missed both evaluation goals despite small
  command errors. Matching bounded solver convergence restored the
  rounded values in 40 IK checks. Exploratory placement passed 7/8
  tray and 9/16 bowl attempts. Both original and varied layouts passed
  after reload for each. Training and varied replay q and actions were
  identical to the reference. The flip-and-stack example failed as expected.
- Four-world imitation and RL weights, rollouts and evaluation traces
  matched the reference exactly after correcting time-major sampling.
  The Python SDK passed 1 and 4 worlds with reset. An isolated CLI
  trained and reloaded 4/4. `tests/compat.sh` restored both RGB fixtures,
  trajectory, both placements and three tabletop policies. A failed
  converter preserved the demonstration. An older RGB NPZ imported
  with identical state, action, image and success arrays.
- Wrist localization averaged 0.129 mm. The installed tabletop trial
  and six-correction pull passed. The separate Python evaluation passed
  16/16. H.264 and LeRobot timestamps matched at 60 and 248 frames.
  Swift RuntimeChecks, 61 Python tests and Ruff passed.
- The legacy smoke suite exposed a local tabletop import shadowing the
  CLI joint experiment. After separating dispatch, `tests/smoke.sh`
  verified both live and recorded playback across two passes each.

## 2026-12-13 · Authored poses and live RGB

Apple M1, pinned Steel 0b8ca0e. Run the three [authoring checks](STUDIO.md#integration-checks)
in fresh folders. The window check completed six goal changes including placement to
Joint reach. The second check authored an inverted bowl and cube on its base, checked
Start, restored both targets and a fixed camera, and correctly rejected an unsolved
trajectory (2 worlds × 2 rounds × 30 frames, 0/1 on replay).

A separate Joint reach experiment used 60 aligned SO-101 wrist frames from one successful
episode. Live RGB plus joints passed 1/1 on the same layout with a viewport switch in each
of two runs. Replacing the first image with the last at fixed joint inputs produced
maximum command changes of 0.05079 and 0.05204 rad over recorded states. This checks
image sensitivity. Generalization remains unverified. The existing editor check also
passed imitation and RL evaluation (1/1 each). 56 Python tests and Ruff passed.
The placement preset's RGB scoring reset has a synthetic regression test. The live
wrist success above is for Joint reach only.

## 2026-12-13 · SO-101 joint reach

Apple M1, Python 3.12, MLX 0.32.5, Steel Metal based on upstream b667f07 with the local
editor changes. Follow [Development](DEVELOPMENT.md), then run
`./tests/smoke.sh "$SCENE"`. The original scene was a fixed SO-101 on a table with a cube.
A different scene may give different results.

32 demonstrations, seed 42. Evaluation on 32 new goals, seed 43, all six joints within
0.04 rad for the last six frames. The first goal matched all 60 frames
in Swift before and after reset. This measures joint reach only.
LeRobot v3 numeric import read all 206 PushT episodes (25,650 frames). No video or model import.

## 2026-12-13 · Cube transfer

On the same M1, run [the tabletop check](TABLETOP.md#reproduce). Four expert placements
and three held-out MLX predictions passed on two runs. The three test lifts measured
66.53, 62.32 and 66.61 mm at offsets 0, −4 and +4 mm. Bilateral holds lasted 67, 66 and
67 consecutive frames. Nominal Swift replay matched the six joint positions, cube and
bowl centres and bilateral contact flags for 248 steps and again after reset.
Check body names directly. The MJCF contains a joint and a body both named gripper.
A joint-first lookup can silently count the same moving jaw twice.

## 2026-12-13 · Studio and XY transfer

Apple M1 with standalone Command Line Tools and pinned Steel b667f07. Both
[launchers](../README.md#quick-start) opened from a clean checkout with a space in
its path. Follow [Studio](STUDIO.md#reproduce). The 25 scripts passed in simulation.
The historical MLX checks used fixed and seeded placements (42). The four initial
coordinates are provided, with no vision input or feedback after prediction.

The guided walkthrough at (201, −74) and (229, 94) mm lifted the cube 67.72 mm
for 67 qualifying frames, released over the bowl and settled. Across 248 samples
the saved Swift episode matched batch joint states and commands exactly. Maximum
XYZ difference was under 0.000001 m. Keep the same MLX reduction shape for single
and batch inference, and subtract positions in millimetres before converting to
metres. Tiny differences near finger contact can change release timing.

The four expert episodes round-tripped through numeric v3 export and import with
992 matching state/action pairs. Hugging Face Datasets also loaded both local
exports (992 expert rows and 248 Studio rows). The wrist view and walkthrough
are separate from the dataset. No upstream LeRobot training run or Hub upload has been tested.

## 2026-12-13 · Editor projects, visual sensing and feedback

M1, pinned Steel editor 0b8ca0e, macOS Command Line Tools. See the
[hardware checks](STUDIO.md#integration-checks). The editor started on a floor.
A top-face spring pull displaced a free cube by 47.8 mm. A saved SO-101 world
replicated four times. Scripted recording, imitation and four rounds of REINFORCE
ran on the same project. Both policies reached and held the target on one fresh
simulation each. The RL experiment learns one feedback gain. Reopening recovered
the task, both checkpoints and the recorded episode. Other world counts are unverified.

Across 16 test layouts the vision calibration gave 0.13 mm mean and 0.26 mm maximum
cube XY error. Predicted cube coordinates plus known bowl coordinates passed 16/16
physical transfers. Color and camera pose were fixed. All 248 decoded wrist timestamps
matched the action rows. A separate Track XY test used Steel state, dragging a cube from
(215, −55) to approximately (217, −48) mm during approach. After six updates the cube
lifted 54.3 mm, stayed gripped for 64 qualifying frames and settled in the bowl.

## 2026-12-13 · Editor placement

Apple M1, Python 3.12, pinned Steel 0b8ca0e. Follow the [Studio checks](STUDIO.md#integration-checks).
The bowl run trained without demonstrations, using four rounds of four simultaneous
worlds, seed 42 and ±8 mm per axis on both objects. The exploratory trials passed
2, 2, 2 and 3 of 4. The saved two-axis release correction was roughly (−5.6, +1.5) mm.
After project reopening the original layout and one separate reset both passed.
That reset placed the cube at (219.4, −47.0) and the bowl at (220.7, 78.2) mm.
The same two evaluation layouts passed with a tray after two rounds (7/8 exploratory
successes). The tray uses a 42 mm release height, the bowl 66 mm. The tray recording
contained 248 state/action pairs with object and destination XYZ at 30 Hz. The
separate reset was used during development to diagnose landing bias. These checks
verify a small end-to-end example and do not estimate generalization.

At 800 × 600, Build and Task had zero pixels with a channel difference above 10/255.
After a disk round trip 20 pixels crossed that threshold. The goal preview changed
231 pixels. These are regression checks for this scene and renderer. The separate
joint-reach check passed the face pull, episode, four-world imitation and RL,
single-world evaluation and reopen steps. The default Studio window launched and
closed automatically. 51 Python tests and Ruff passed.

## Next experiment

Use the integration branch with [RUNTIME.md](RUNTIME.md). Keep project
fixtures disposable. Before making a compatibility or distribution claim,
repeat the isolated build on another Mac and run the installed suite on
macOS 14. The M1 source rebuild did not test another OS installation.

For visual placement, test explicit close and release supervision against the same
baseline. Collect corrections during descent and release, measure pinch height and XY
at closure, and compare multiple training seeds on a fresh split with a separate cube-XY
exclusion radius. Retain shuffled controls and the unchanged 15-frame success rule.
