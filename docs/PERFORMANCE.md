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
