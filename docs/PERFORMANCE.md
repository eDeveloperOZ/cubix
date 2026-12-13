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

## Native measurements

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
No instrumented idle samples or isolated training comparison. One separate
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
corrected and unit tested. Repeat the hardware experiment to quantify
any remaining optimizer differences. These results are distinct from
the same-checkpoint prediction checks above.
