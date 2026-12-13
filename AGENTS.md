# Working on Cubix

1. Read [Direction](docs/DIRECTION.md) and the latest [Handoff](docs/STATUS.md). Run
   `git status --short --branch` and inspect the relevant adapter before editing.
2. Keep task definitions, policies, simulation, data readers and the viewer replaceable.
   Keep the Python core importable without Steel, MLX, Swift or video packages.
   Do not introduce Torch, an NPU requirement, a hosted service or a hard-coded checkout path.
3. Work from the smallest reproducible case. Run `python -m pytest -q` and the relevant
   integration check in [Development](docs/DEVELOPMENT.md). Serialize Metal runs with
   Steel's GPU lock. Never claim a hardware check from a mock or a skipped test.
4. Update the command and result in STATUS when the verified baseline or next action changes.
   Update DIRECTION only for decisions that change the design or scope. Document public
   interface changes alongside the code. Leave files alone on read-only investigations.
5. Keep personal conversations, machine paths, datasets, generated checkpoints, raw logs and
   credentials out of Git. Check staged paths, attribution and licenses before publishing.

6. For native work read [Architecture](docs/ARCHITECTURE.md) and
   [Migration](docs/MIGRATION.md). Use [Runtime](docs/RUNTIME.md) for product integration.
   Keep the Python reference usable.
   Build with scripts/build-app.sh and scripts/build-runtime.sh. Run
   scripts/check-swift.sh and the applicable tests/native.sh checks.
   Use a disposable copy for reopen tests. Put all generated files in
   .build or runs. Never change another checkout or interrupt its GPU lock.
