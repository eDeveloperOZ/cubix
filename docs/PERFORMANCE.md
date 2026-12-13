# Studio measurements

Apple M1 arm64, macOS 27.2.1, Swift 6.4.2 (CLT), Steel 0b8ca0e, Python
3.12, MLX 0.32.5. Run `Benchmarks/run.sh` on the reference or add
`native` to measure the built executable. Each trial starts a new process
with warm caches and a fresh run folder. Startup proxy includes window
creation, one second scheduled open and teardown. No disk cache eviction.
Time and max RSS from /usr/bin/time -l. Use the Steel GPU lock for each run.

The authoring check runs two 30-frame, two-world object search rounds,
replays a failed goal, records 60 successful Joint reach frames, trains
on them and runs 60 live steps on that same layout. One observer switch.
For each round exclude five warm-up steps. Report the median across three
runs of within-run nearest-rank p50 and p95 (ms). Tick starts before
the 640 × 360 pre-action render and ends after synchronized physics,
observation and probes. Excludes setup, timers and end-of-episode work.
Render includes camera updates. Policy ends at materialized host commands.
In the reference it includes Python reading the image but the preceding
Swift BGRA write is counted only in tick.

| Reference | p50 | p95 |
|---|---:|---:|
| Wrist render | 4.49 | 5.55 |
| Policy | 4.78 | 6.16 |
| Physics and observe | 7.87 | 9.28 |
| Live RGB tick | 17.91 | 20.17 |

Reference startup proxy 3.00, 2.69, 2.51 s. Whole authoring check
13.26, 13.51, 13.01 s. Median peak RSS 470 MB decimal.
No isolated cold-start, idle memory or GPU kernel timings.

## Original path

Studio.command sources setup (uv, editable packages, mesh integrity,
SteelC and Viewer builds, editor preparation and Swift dylib).
Python ctypes owns the process. Swift creates the window, editor,
SimulationSession and capture. Steel's synchronous headless render
returns top-first CPU BGRA bytes. Live RGB writes 921600 bytes and a
JSON request. Python reads both, averages RGB blocks with NumPy, calls
MLX and materializes the action on host, writes JSON and Swift reads it.
Six file reads/writes per decision, excluding metadata. Joint control
skips the image pair. Preplanned trajectories already step locally.
Video staging, explicit export and project persistence are separate.

## First native measurements

Same machine and Steel checkout, native Swift executable, MLX Swift 0.32.3
and prebuilt MLX Metal 0.32.5. The native recording check exported the
demonstration through the optional converter. Its child process RSS is
excluded. Native diagnostic NPZ conversion was disabled. Both checks
train their own weights. The scene, timing and camera protocol match.
These are local measurements, with three new process launches per path.

| Metric | Python host | Swift host |
|---|---:|---:|
| Startup proxy median, s | 2.69 | 2.50 |
| Authoring workflow median, s | 13.26 | 12.34 |
| Window process peak RSS, MB | 208.7 | 178.9 |
| Authoring process peak RSS, MB | 470.0 | 353.6 |
| Live RGB tick p50 / p95, ms | 17.91 / 20.17 | 11.18 / 12.21 |
| Render p50 / p95, ms | 4.49 / 5.55 | 3.83 / 4.65 |
| Block means p50 / p95, ms | included in policy | 0.32 / 0.33 |
| Policy p50 / p95, ms | 4.78 / 6.16 | 0.43 / 0.61 |
| Physics and probes p50 / p95, ms | 7.87 / 9.28 | 6.23 / 7.02 |
| One-world pose replay, world frames/s | 20.65 | 21.90 |
| Two-world pose search, world frames/s | 41.54 | 41.97 |
| Live RGB transport file reads/writes per tick | 6 | 0 |

Throughput is worlds × 1000 divided by median trimmed mean tick ms.
Pose replay and search use 16 substeps and 48 iterations. Pool two rounds
per run for the two-world statistic. The decision column measures different
boundaries. Compare the complete live tick for end-to-end latency.
Do not infer solver acceleration or scaling from two world counts.
Native startup trials 2.50, 2.52, 2.48 s. Authoring 12.34, 12.05, 12.52 s.
This first series did not sample idle memory or isolate training. One separate
four-world CLI run measured 238 Adam updates/s for 300 updates including
setup and checkpoint save. The batch has 1024 scalar examples/update.

The same three reference checkpoints on 60×6 recorded inputs each gave
maximum absolute differences of 0 rad for Imitation, RL and RGB. The
1e-5 rad threshold in tests/check_policies.py allows small Float32
reduction changes while staying much smaller than joint tolerances.
Contact-sensitive trajectories require independent simulation checks.

For an isolated image comparison, run
`python Benchmarks/pixels.py "$trial/author/projects/wrist.png"` after
the Swift checks and a reference authoring run. With one recorded original
wrist PNG decoded to BGRA before timing, all 1728 Float32 features matched
bit for bit. With five warm-ups and 100 calls, p50/p95 was 2.532/2.639 ms
for NumPy and 0.449/0.652 ms for Swift. These numbers exclude disk, decoding,
rendering and inference. They are independent of the live measurements.

For independently trained weights run
`python tests/compare_training.py NATIVE_RUN REFERENCE_RUN` on fresh
matching run pairs (one method of each kind per folder). XY surfaces,
wrist calibration tensors, the trajectory, tray release correction using
the SciPy planner and RL gain matched exactly in the inspected runs.
The RL evaluation also matched q, action and reward exactly.

In the first four-world imitation comparison, rollout data matched but
training flattened live examples before recorded ones. The reference
interleaves worlds at each step. Independently trained controllers both
succeeded. The maximum command difference was 0.00043431 rad and observed
joint difference was 0.00050203 rad. The native batching order was then
corrected and unit tested. With the correction, the four-world run and
single-world replay matched the Python reference exactly for both
Imitation and RL. Maximum differences were zero in weights, q, actions and
rewards. These are independent fits on identical data, separate from the
same-checkpoint tests above.

## Final M1 validation

The macOS 14-targeted build ran on the same macOS 27.2.1 M1. I repeated
both benchmark series after the hardware checks. Use these figures for
the current integration build. Same three-run method as above. Native
ran first. Warm-up, local scheduling and thermal state may affect both.

| Metric | Reference | Final Swift build |
|---|---:|---:|
| Window startup proxy, s | 2.57 | 2.46 |
| Authoring workflow, s | 13.18 | 12.44 |
| Window peak RSS, MB | 212.5 | 179.3 |
| Authoring peak RSS, MB | 471.5 | 353.9 |
| Live RGB tick p50 / p95, ms | 16.71 / 19.15 | 14.37 / 17.11 |
| Render p50 / p95, ms | 4.01 / 4.72 | 5.35 / 6.07 |
| Policy p50 / p95, ms | 4.73 / 5.26 | 0.80 / 1.07 |
| Physics and probes p50 / p95, ms | 7.12 / 8.98 | 7.25 / 9.22 |
| Live transport file reads/writes per tick | 6 | 0 |

The final live tick median was 14% shorter and the authoring process
used 25% less peak RSS than the repeated reference. Rendering took
longer in this series, and physics times were close. The current Swift
median is higher than the first native result of 11.18 ms. An individual
installed run reached 11.30 ms. These measurements do not isolate a
causal effect from the deployment target or a particular kernel.

### Device comparison

Run
`CUBIX_BENCH=1 "$LOCK" python tests/check_policies.py <checkpoint> ...`
on the original Imitation, RL and RGB experiment files. Each experiment
must have a matching NPZ demo. The CLI feeds the same 60 pre-action
six-joint observations to each device, excluding the first five calls
from timing. Each call starts with host arrays and ends with a materialized
Float32 action, including the synchronization. The table shows one run
in milliseconds, with host fixture decoding outside the timed section.

| Policy | MLX GPU p50 / p95 | MLX CPU p50 / p95 | CPU max error vs Python, rad |
|---|---:|---:|---:|
| Imitation | 0.242 / 0.375 | 0.036 / 0.162 | 2.33e-10 |
| RL | 0.156 / 0.214 | 0.032 / 0.071 | 0 |
| RGB | 0.287 / 0.301 | 0.080 / 0.089 | 7.45e-9 |

MLX GPU matched all recorded commands exactly. For these single-example
inputs the CPU completed sooner. Keep the GPU default pending closed-loop
device comparisons. Training, larger batches and simulation have different
workloads. Contact sensitivity matters even below the prediction threshold.

### Copy and scheduling audit

- A 640 × 360 capture delivers 921,600 host BGRA bytes. The synchronous
  Steel render includes readback. The API exposes no owned texture or
  fence for overlapping capture with MLX. The camera step remains a
  synchronization point even on unified memory.
- RGBGrid reduces the frame to 6,912 bytes. Previously the last result
  stayed referenced across the next mutation. Clearing the live reference
  allows Swift to reuse the array. In the installed app the address stayed
  the same in 59/59 adjacent live steps, versus 0/59 for the deliberately
  retained training frames. `viewer/Timing.swift` records pointer equality,
  which establishes reuse at this boundary only.
- Per six-joint RGB decision, MLX constructs inputs from 6,912 feature
  bytes and 24 joint bytes. The host consumes 24 action bytes. Joint-only
  prediction constructs 24 bytes each of state and goal. These are logical
  payload sizes from the typed buffers. MLX intermediates, driver traffic
  and allocator overhead are excluded. Recording copies 921,600 bytes
  into a pooled CoreVideo buffer, with row padding handled separately.
- Capturing the full host frame into an MLX tensor for preprocessing
  would increase the input payload. Evaluate a GPU reduction when the
  renderer can lend the original image safely. There is no claim of a
  measured MPS speedup or zero-copy capture.
- `Benchmarks/idle.sh` sampled the installed window at seconds 4–7.
  Resident memory was 175152, 176080, 176080 and 176080 KiB. Cumulative
  CPU time rose from 1.55 to 1.57 s. This is one idle window.
- The installed UI test used a 10 ms main-run-loop timer while fitting.
  It observed 17 in-fit intervals across cancellation and restart, with
  p50 10.14 ms and p95/max 12.31 ms. Stop at update 80/300 reached idle
  in 13.39 ms including timer polling. It left no partial checkpoint.
  This does not measure all UI stalls. Scene setup, synchronous stepping
  and small tabletop fits still run on the UI thread. The CLT host has
  no xctrace. GPU idle time and individual kernel timings are unmeasured.

### Contact regression

The first native IK solver produced at most 1.19e-7 rad command error
on the training traces. Contact and release bias changed enough to fail
both original layouts. Matching the bounded reference's finite-difference
step, joint-distance scaling and stopping tolerance restored all 40 rounded
keyframe sets. The M1 replay then reproduced q and actions exactly across
six rounds and both varied evaluations. The largest absolute reward
difference was 1.20e-7. Use `tests/check_replay.py` with corresponding
experiment directories or a native safetensors file and its original NPZ.
Two historical live RGB evaluations also matched exactly. The deliberately
failed pose trajectory gave identical commands and q, with reward error
below 3e-9. These results do not establish generalization.
