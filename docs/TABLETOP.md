# SO-101 tabletop

Follow the [quick start](../README.md#quick-start) from the repository root. After fetching
the stock meshes, no network access is needed. The MJCF uses simplified fingertip contact
pads and a segmented bowl. This simulation is for learning experiments only.

## Reproduce

This is the small lateral-offset demo. For the separate XY controller, see
[Studio](STUDIO.md). Use a Bash shell in the repository root for the CLI.

```bash
source scripts/setup.sh
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix tabletop run
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix tabletop check --capture runs/tabletop/rgb
cubix tabletop view --wrist
```

Choose a new capture directory for each run. Omit `--capture` for comparison only.
The default input is [examples/tabletop](../examples/tabletop). Use `--example` and
`--run` to keep separate inputs and outputs.

## What is measured

The initial cube centre is (215, −46, 255.2) mm. The arm uses six absolute joint targets
in radians. Add the offsets below along world Y. Each frame spans 16 substeps at 30 Hz,
with 48 solver iterations. The task uses the last substep's contact pairs for scoring.

1. Generate smooth commands from the provided inverse-kinematics keyframes. Run four
   demonstrations at −6, −2, +2 and +6 mm. Stop before fitting if the expert fails.
2. Fit six position targets per tick with a quadratic least-squares model on the GPU.
   The symmetric training grid gives orthogonal constant, linear and centred quadratic
   features. Reload the Safetensors weights and predict trajectories at 0, −4 and +4 mm.
3. Require a continuous second of contact with both fingers at least 20 mm above the
   starting height. At the onset of opening, the cube must still be held over the bowl.
   During the final second, the cube must rest on the bowl within 23 mm of its axis,
   with no jaw or table contact and the bowl supported.
4. Replay the nominal test trajectory in the Swift viewer twice, resetting in between.
   Compare joints, cube and bowl positions with Python. Check contacts independently
   from the final pose. This probe can differ by a frame from pre-integration contacts.

## Inspect a run

| File under `runs/tabletop` | Contents |
| --- | --- |
| expert.npz, mlx.npz | States, recorded commands, offsets, cube and bowl positions and rotations, contacts |
| transfer.safetensors | Learned coefficients, feature scale and centring |
| results.json | Lift height, consecutive bilateral frames, release and settlement per placement |
| replay.json | Nominal predicted commands and reference state trace |
| rgb/index.json | Image names, calibration, timestamps, joint angles and object positions |

The viewer plays predicted actions through the solver. It never sets cube poses during
playback. Capture records the initial frame and every fourth frame through frame 248.
Each image uses the simulated camera attached to the moving wrist. The camera is an
observer. A future policy could replace the known offset with a visual estimate.

## Change the example

Edit the [task](../examples/tabletop/task.json). If changing demonstration positions,
keep a symmetric training grid and disjoint test positions inside its range. Use zero
as the first test offset for replay. To regenerate the small fixture, install SciPy
1.14+ in a separate environment and run `python examples/tabletop/plan.py`.
The task is calibrated to the included scene and six named joints. Revalidate contact
geometry and timing before reusing its thresholds on another robot.
