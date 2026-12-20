# Runtime integration contract

Target the native migration branch as one unit. The shared code lives under
`Sources/`. Keep changes to product screens separate from the actor, file
and simulation contracts below. The [architecture](ARCHITECTURE.md) maps
the implementation and [development](DEVELOPMENT.md) covers assembly.

## Public Swift package

Add the local package and import `CubixRuntime`. Its public types have no
MLX, Steel or UI dependency. `Batch` is `[[Float]]` in world-major order.
Each row uses the project joint order. Inputs are absolute positions in
radians. A caller must supply finite values inside the actuator bounds.

```swift
import CubixRuntime

struct Hold: JointController {
    func commands(_ positions: Batch, goals: Batch) -> Batch { positions }
}

let controller = Feedback(gain: 0.35, limit: 0.05)
let actions = try controller.commands([[0], [0.1]], goals: [[0.2], [0.2]])
let scores = try Objective.joints(goals: [[0.2], [0.2]], tolerance: 0.05)
    .score([[[0], [0.1]], [[0.18], [0.19]]], hold: 1)
```

- Implement `JointController.commands` for another state controller.
  Return one absolute command per world and joint. The caller advances
  physics. Keep the sensor and policy on the same pre-action frame.
- `Objective.score(_:hold:)` takes reset plus T post-action batches,
  returning a `Score` per world. Joint reward uses the episode mean
  error and a final success bonus. For `.poses`, pass six channels per
  target in authored order. Use XYZ metres, distance to target in mm,
  angular error in degrees and gripper distance in metres. Use `PoseTolerance` in mm
  and optional degrees. For `.placement`, supply cube XYZ, container XYZ,
  bilateral grip, exclusive container contact and up-vector Z. All
  worlds share the horizon. See [checks](../RuntimeChecks/main.swift).
- `ImageSensor.observe(bgra:stride:)` consumes a value snapshot.
  `RGBGrid` accepts 640 × 360 BGRA8, first row at the top, with byte
  stride including padding. Output is 18 × 32 × 3 Float32 in HWC order.
  Holding past results keeps those arrays alive. Release the previous
  live sample before requesting the next one.
- `ResetStream(seed:round:)` reproduces the placement stream. Use round
  zero for evaluation and positive rounds for training.
  `mergeRollouts(_:horizon:)` interleaves streams by time before training.
- `ManipulationObjective` (`Sources/CubixRuntime/Manipulation.swift`) adds
  `RelativePoseTolerance`, `StageGoal`, `Objective.relativePoses` and
  `Objective.stages` on 7-channel targets (`[relX, relY, relZ, posErrMM,
  angErrDeg, approachM, contactFlag]`), matching Python `cubix.objectives`.
- `ActionChunkBuffer` (`Sources/CubixRuntime/Chunking.swift`) provides
  deterministic exponential temporal ensembling (`w(age) = exp(-decay * age)`)
  for action-chunked policies (`ACT`), matching `cubix.act.ActionChunkBuffer`.
- `WorldLifecycle` (`Sources/CubixRuntime/Lifecycle.swift`) tracks per-world
  termination, truncation and `resetMask` across vectorized batches, matching
  `cubix.env.WorldLifecycle`.
- `ObservationSchema`, `SensorChannel`, `DepthGrid`, `RGBFrame` and
  `MultiCameraObservation` (`Sources/CubixRuntime/Sensor.swift`) define
  versioned multi-sensor contracts matching `cubix.sensors`. `RGBFrame`
  produces 45 × 80 × 3 `UInt8` HWC frames via exact 8 × 8 integer box averaging
  (`sum >> 6`) for bit-for-bit Swift/Python parity and compact unified-memory
  storage.
- `SplitManifest`, `ConditionMetrics`, `EvaluationReport`
  (`Sources/CubixRuntime/Evaluation.swift`), `PlacementLayout` and
  `PlacementBenchmarkPlan` (`Sources/CubixRuntime/PlacementSplit.swift`) freeze
  strictly disjoint train, recovery and held-out splits via `ResetStream` and
  publish explicit denominators, matching `cubix.evaluate` and
  `cubix.placement_benchmark`. Cross-language parity is checked via
  `swift run -c release RuntimeChecks --golden tests/golden/runtime_vectors.json`.

## Headless integration

Use the [C header](../Bindings/CubixSteel.h) with `.build/libCubixSteel.dylib`
or [Python example](DEVELOPMENT.md#native-development) with `cubix.make`.
Set `STEEL_METAL_RESOURCES` to a directory containing the Collision and Solver
bundles before creating a session. Use the [CLI check](../tests/headless.sh)
for a relocatable directory layout. A CLI checkpoint needs the same joint
order and task configuration. It does not contain a Studio experiment.

1. Call `cubix_create` with an exported Newton scene folder, ordered
   LF-separated UTF-8 joint names and number of worlds. Check for NULL.
2. Call `cubix_step(handle, NULL, out, count)` to reset and observe.
   Use a non-NULL action buffer for each subsequent step. Both buffers
   are contiguous, naturally aligned Float32 [worlds, joints], count in
   elements. The client owns storage through return. The call is synchronous.
3. Check status before reading output. Code 1 signals a count mismatch.
   Code 2 signals invalid actions or a simulation failure. Reset or
   recreate after a failed step. Serialize calls including teardown.
4. Use `cubix_close` exactly once. Python's context manager handles this.
   The Python JointReach wrapper adds seeded goals, per-step reward, hold
   and termination. The C API returns state only.
5. **Additive C ABI v2:** `cubix_abi_version()` returns `2`. Call
   `cubix_info(handle, &worlds, &joints)` and
   `cubix_joint_limits(handle, low, high, joints)` to introspect handles, and
   `cubix_body_poses(handle, names_lf, out, worlds * bodies * 7)` to read
   description-frame `(x, y, z, qw, qx, qy, qz)` body poses across all worlds.
   `cubix/native.py` detects ABI v2 automatically and falls back cleanly to v1.
6. **Extensible Python tasks:** `cubix.make("Planar2DOF", device="cpu")`
   instantiates the built-in non-SO-101 2-DOF fixture; `cubix.register_task`
   registers external task factories discoverable via `cubix.list_tasks()`.

## Studio project storage

The native workspace owns the document and routes commands from SwiftUI.
`WorkspaceIndex` stores the versioned manifest, active scene UUID, ordered
scene UUIDs, view, selection and any unfinished empty object goal. This
manifest lives above `Scenes/<UUID>`. Each scene folder remains a v1 project.
The existing `Project` digest and `NativeExperiment.load` validation stay in
force. Task text changes select another experiment directory. The navigator
indexes models and recording counts across those directories and their
checkpoint histories. Counts describe the recordings in that task folder.
Optional `curation.json` files inside an experiment directory assign episodes
to `train`, `held_out` or `excluded` without mutating recordings or v1 hashes.

Review copies the authored scene and selected experiment into the current
process's scratch directory before configuring the task and loading weights.
Playback can write evaluation logs only there. A working copy wraps that
scene in a new project. Save As copies the entire workspace. Copy operations
are synchronous and need local storage for the files. Keep projects
self-contained without symbolic links and use one writer at a time.

Empty object drafts can open Evaluate without configuring a run. Cross-revision
review validates the staged checkpoint against its training scene and task
before applying free-object poses in memory. A placement plan uses the new
start. Save As and export are disabled for this temporary arrangement.
Fixed-start scores are scoped to the selected record and SHA-256 of its
staged weights, alongside optional `Shuffled-RGB` negative-control runs.
See [the walkthrough](STUDIO.md#test-a-saved-controller-after-moving-a-prop).

## Inside Studio

The editor is compiled into Studio because the pinned Steel editor uses
package-scoped types. These are **internal integration points**, with no
binary stability guarantee. Keep SwiftUI changes at the `World` boundary.

- On the main actor use `World.change`, `choose`, `saveTask`, `run`,
  `fitCamera`, `fitACT`, `selectCamera` and `stop`. Observe `running`, `busy`,
  `status`, `issue`, `policies` and `successes`. Use timed runs for UI.
  Stop requests cooperative cancellation. Wait for idle before starting
  another job or replacing its project. Keep one owner of each experiment.
- The viewer owns preview and stepping. `JointDriver` and `SteelEnvironment`
  share the action convention. `LearnedPolicy` supports `Imitation`, `RL`,
  `PPO` (`PPO-v1`), `RGB`, `ACT` (`ACT-v1` and multi-camera Spatial Softmax CNN
  `ACT-v2`), `Trajectory` and `Placement`.
  For additional models extend `LearnedPolicy`, add a distinct method name,
  validate shapes and version metadata, and add recorded predictions and a
  closed-loop test. Keep checkpoint I/O at job boundaries. Use
  [task identity and shapes](MIGRATION.md#checkpoint-contract).
- Open a complete project folder by UUID. A different scene or goal must
  select its own experiment. Never discover weights by the newest filename.
  Keep camera IDs separate from the observer. The optional dataset adapter
  can fail independently after the native recording is complete.
- See [the Apple silicon verification playbook](APPLE_SILICON_CHECKLIST.md) for
  building and validating the full native stack on Apple silicon hardware.
