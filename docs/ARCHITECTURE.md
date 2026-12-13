# Cubix architecture

Swift owns Studio so the editor, physics, capture and tensor code can
share typed observations and the app can open with no interpreter.
Python remains useful for custom research policies, the original CLI,
portable numeric archives and the PyArrow/LeRobot ecosystem.

```mermaid
flowchart TD
    Studio[AppKit and SwiftUI] --> Experiment
    CLI[cubix-native] --> Steel
    SDK[Python make] --> ABI[Swift C ABI]
    ABI --> Steel[JointDriver and SteelEnvironment]
    Experiment --> Steel
    Experiment --> Core[CubixRuntime]
    Experiment --> Learning[CubixLearning]
    CLI --> Core
    CLI --> Learning
    Steel --> Session[Steel Metal SimulationSession]
    Session --> Sensor[HeadlessCapture and RGBGrid]
    Sensor --> Learning
    Learning --> MLX[MLX Swift]
    Experiment -. episode boundary .-> Adapter[Optional Python conversion]
```

See the [runtime contract](RUNTIME.md) for the supported Swift package,
C header, Python API and the in-process Studio integration points.

## Boundaries

- [CubixRuntime](../Sources/CubixRuntime) is a SwiftPM library with no UI,
  Steel or Python imports. It implements scoring, sensors, reset streams,
  feedback and the calibrated inverse kinematics example.
- [CubixSteel](../Sources/CubixSteel) resolves scalar joints and steps a
  Steel session. SteelViewer itself links SteelViewerRender transitively.
  The solver needs no window. UI runs still use ViewerStage's player
  to keep dragging and renderer state consistent with Steel.
- [CubixLearning](../Sources/CubixLearning) contains MLX Swift networks,
  search and transfer functions. The CLI shares the feedback model,
  training, task score and joint driver. Editor project orchestration,
  attachments to Steel editor types and the AVFoundation writer live
  in [CubixStudio](../Apps/CubixStudio).
- The pinned editor has package-internal interfaces. Executables compile
  these source groups together against one set of release objects.
  Only CubixRuntime is a standalone public package product. The app,
  C library and CLI are built with scripts. Do not load both the Python
  SteelC extension and the Studio viewer into the same process.
- [Bindings](../Bindings/SteelAPI.swift) owns the opaque Swift session until
  close. Python owns action and result storage. The SDK uses the CLI
  fixed-horizon reward and termination convention in its Python wrapper.
  Studio's training reward additionally includes a final success bonus.

## Episode ordering and ownership

Each world uses the same frame clock. Read q and poses, render the assigned
sensor at t, compute a bounded absolute target, advance all substeps, then
observe and score t+1. The final observation has no action. An observer
switch changes the viewport independently of the locked camera ID. Reuse
the orbit, fixed and wrist camera transforms in viewer/Cameras.swift.
Object probes resolve instance IDs. Ordered arrival means the step after
the last miss. All goals must hold together over the tail.

Steel allocates shared pose MTLBuffers internally. The public reference
capture returns synchronous, top-first BGRA8 host bytes. The release
renderer and public interface do not hand out an owned texture with a
completion fence. Studio consumes one frame at a time. RGBGrid reuses
1728 Float32 entries and computes 20×20 RGB means in HWC order,
dividing by 400 then 255. MLX arrays copy these features and joint
positions. Read the evaluated Float32 actions back before the step.
No MTLTexture, IOSurface, MPS or DLPack shortcut is assumed. The existing
Python Steel adapter separately exposes joint buffer views to Python MLX.
The native writer bounds its backlog at eight snapshots, copies rows into
a CoreVideo pool, accounts for destination padding and fails on overflow.
VideoToolbox-backed AVFoundation H.264 uses simulation PTS. The exporter
checks every decoded timestamp. Native video statistics use decoded pixels.
Training uses pre-encode RGB features.

## Extension points

- Add a task by implementing an episode scorer on time-major batches as
  in `Objective.score`. Bind the editor's goal to it in `NativeExperiment.finish`.
  Include a near miss and a post-reset check. Use a separate reset stream
  for evaluation. An episode has one shared horizon.
- Implement `JointController.commands` for a state controller. The
  [Hold example](../RuntimeChecks/main.swift) needs no changes to the core.
  For learned weights validate shape, dtype, finite values and metadata
  before doing tensor math. Add Python reference vectors and a closed-loop
  evaluation. Keep method names distinct to avoid reusing unrelated files.
- Implement `ImageSensor.observe` for another BGRA transform. Bind its
  own view in World.startSensors and version the preprocessing contract.
  For non-image sensors use a typed sample from the same pre-step state.
  Never let a sensor advance the session.

See [migration](MIGRATION.md) for real coverage and [development](DEVELOPMENT.md)
for the build commands and the SDK.
