# Headless tabletop sensors

Run the [probe](../tests/headless-sensors.sh) from the Cubix root with
a local plan. The Mac needs the [native build prerequisites](DEVELOPMENT.md#native-development).
Keep inputs and measurements under the ignored `runs/` directory.

```bash
./tests/headless-sensors.sh runs/sensor-input/plan.json --audit
```

The plan is a private input supplied by the experiment owner. The script
prints a fresh output directory. Each of the two layouts gets a hold, a
small pan pulse and replay of the supplied absolute commands. Each episode
gets a separate Steel GPU lock, with a pause for interactive users between
episodes. Exit 3 means the lock was unavailable. Build setup uses the
existing Python environment. The Swift executable runs with a cleared
environment, empty executable search path and no window. The optional
`--audit` runs a CPU-only Python reader after all six processes exit.
The probe never trains or updates an existing experiment.

## Input and timing

Provide a JSON array of two distinct objects with the following fields.
The order of the rows determines the numeric directory suffix. No project,
checkpoint, dataset or research package is bundled with this check.

| Key | Type and meaning |
|---|---|
| `id` | Nonempty experiment identifier, used only for reporting |
| `xyMM` | Two numbers, free cube centre in millimetres along robot base X and Y. The authored height and orientation are preserved. |
| `reset` | Six expected measured joint positions at frame zero, in radians |
| `commands` | 60 rows of six absolute joint position targets in radians, in the same order as reset |

Joint order is shoulder pan, shoulder lift, elbow flex, wrist flex,
wrist roll and gripper. Use the exact identifiers in
[SO101.joints](../Sources/CubixSteel/SO101.swift). The driver checks
shape, finiteness and joint limits. A mismatched reset invalidates the
plan. Select the layout before creating the session. Subsequent resets
restore that same initial state without accumulating offsets.

The adapter imports the existing tabletop MJCF into memory, removing the
bowl for this task. It uses Studio's tabletop schedule on one Metal world,
30 Hz, 16 physics substeps per command and 48 solver iterations. It checks
the Steel frame counter and accumulated simulation time. Frame 0 precedes
any action. Command k follows observation k and advances to frame k+1.
Frame 60 is the terminal observation. No command is sent for it.

## Product integration

`CameraObservation` in [CubixRuntime](../Sources/CubixRuntime/Sensor.swift)
is the policy input. It carries measured joints, 640 × 360 packed RGB8
pixels, top row first, and the matching 18 × 32 × 3 Float32 RGBGrid in HWC
order. The other types below are internal Swift integration points like
[SteelEnvironment](RUNTIME.md#inside-studio). Keep them in the existing
native target. There is no new public C ABI or project format.

```swift
// Inside a native target on the main actor, with a serial session owner.
let rig = try SO101(scene: tabletopXML, cubeXYMM: selectedPosition)
let result = try rig.rollout(cameraID: "fixed_table") { observation in
    try controller(observation)
}
// Pass result.frames to diagnostics after the rollout.
```

For a recorded trajectory, supply a fresh iterator over the commands.
For feedback, pass only the observation value. Keep the scene, body
handles, reset arguments, identifiers, expected commands and diagnostics
out of the controller. This is an API boundary within a trusted process.
The capture owns a dedicated offscreen stage attached to the same session.
It resolves a stable camera ID independently of the spectator, and rejects
unknown or ambiguous IDs. The preset registers one camera. To integrate
other fixed views, supply the camera registry to `HeadlessSensor` and
persist the selected ID separately from the viewer. This synchronous
diagnostic retains about 40 MiB of RGB per rollout. For interactive use
schedule individual captures on the main actor and consume each frame
before advancing. Avoid running the whole probe on a UI event handler.

## Outputs and interpretation

Each directory contains `000.png` through `060.png` and two JSON files.

- `observations.json` has only frame, simulation time in seconds, image
  filename, measured `q_rad` and flattened grid. Only rows 0–59 pair with
  actions. Keep filenames and timing metadata out of policy features.
- `episode.json` is for scoring and diagnostics only. It includes the
  command array, joint order, camera, source scene SHA-256 before bowl
  removal, Steel revision, schedule and 61 frames. The Swift scorer can
  decode its `Episode` fields directly. Each frame supplies `tcp_mm`,
  `cube_mm`, `gripper_rad`, `q_rad` and `robot_cube_contact`, plus body
  poses, contact flags, frame time and independently reconstructed TCP.

Positions are in world millimetres with +Z up. Quaternions are wxyz.
The camera eye and target use Steel world metres, vertical FOV in degrees.
The preset base is aligned with world axes. Subtract `base_mm` to compare
heights in the robot frame. The `gripper` body follows wrist roll. The
`gripper` joint drives the moving jaw. Convert the solver principal frame
to the authored body frame before applying the provisional TCP offset
(7, −0.22, −91) mm. Compare with forward kinematics through the five arm
hinges at the measured angles. Agreement checks frames and units. Both
paths use the same proposed offset, so physical calibration remains pending.

SteelCollision checks the actual poses at 30 Hz using the compiled
colliders and contact margins. Missing bindings, missing body poses or
overflow fail the check. The table flag covers static tabletop and leg
geometry in this preset. A producer record can occur across a small
positive separation. These signals cannot establish contact impulses,
servo effort, saturation or absence of brief contacts between samples.
The solver's applied torque input does not measure motor output.

The [offline audit](../tests/check_sensors.py) recomputes every grid
from the decoded PNG, checks action order and timing, and compares reset
poses and the red region across runs. Its colour mask is specific to this
scene. Rendering can vary at a few edge pixels. The acceptance check uses
a centroid tolerance, and does not require identical PNG bytes.

## Review checkpoint on M1

Two training layouts only. Repeated runs produced identical episode JSON
for all six cases. The pan pulse changed the first measured pan angle on
frame 11 after command 10 and reversed on frame 31 after command 30.
The largest measured TCP versus forward-kinematics discrepancy was below
0.00023 mm. The cube started at 15.2 mm above the base and settled at
15.0 mm. The provisional target remained 84.2 mm, 0.2 mm above the
existing tabletop preset. No success threshold changed.

A separate unmodified Swift scorer accepted both supplied reach sequences
and rejected both holds and both pulses. No robot–cube or robot–table
contact records appeared at the sampled poses. These checks cover reaching
above a cube. Grasping, generalization and training are outside this run.
