# Contributing to Cubix

Start with [the direction](docs/DIRECTION.md) and [local setup](docs/DEVELOPMENT.md).
Small contributions are welcome. Choose a single interface and include a runnable example.

| Extension | Starting point | Test to include |
| --- | --- | --- |
| Task | `cubix/task.py`, `cubix/objectives.py` and `examples/planar2dof/task.json` | Reset, units, shapes, relative/contact near misses |
| Controller | A callable taking positions and goals in task order | `cubix.conformance.check_controller` |
| Model | `cubix/learn.py`, `cubix/act.py` and `Sources/CubixLearning/` | Checkpoint save/load, held-out split and shuffled control |
| Simulator | `cubix/env.py` (`VectorEnv`), `cubix/sim_planar.py` and `cubix/steel.py` | `cubix.conformance.check_environment` |
| Dataset or sensor | `cubix/lerobot.py`, `cubix/embodiment.py` and `cubix/sensors.py` | `EmbodimentContract`, timestamps, ordering and `check_sensor` |

For example, pass this controller to `rollout(env, task, controller, goals)`.
It moves each joint one tenth of the way to its goal per control tick.

```python
def controller(positions, goals):
    return positions + 0.1 * (goals - positions)
```

Run the GPU-free conformance suite against the built-in non-SO-101 2-DOF fixture
with `cubix conformance` (or `python -m pytest -q`). Register custom tasks via
`cubix.register_task` and inspect frozen evaluation comparisons with `cubix.evaluate`.
See [test_task.py](tests/test_task.py) and [conformance.py](cubix/conformance.py)
for simulator-free examples. For new observation or action types, document the
interface and add an adapter. Keep optional imports local. Avoid changing the
solver for a learning experiment.

Run `python3 tests/public_tree.py` and `python -m pytest -q`. In a pull request
describe what changed, the verification command and any hardware or data needed
to reproduce it. Identify external source revisions, licenses and modifications.
Contributions are accepted under Apache-2.0.
