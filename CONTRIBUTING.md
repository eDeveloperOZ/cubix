# Contributing to Cubix

Start with [the direction](docs/DIRECTION.md) and [local setup](docs/DEVELOPMENT.md).
Small contributions are welcome. Choose a single interface and include a runnable example.

| Extension | Starting point | Test to include |
| --- | --- | --- |
| Task | `cubix/task.py` and `examples/so101.json` | Reset, units, shapes and a near miss |
| Controller | A callable taking positions and goals in task order | Deterministic output and joint bounds |
| Model | `cubix/learn.py` | MLX checkpoint save/load and held-out evaluation |
| Simulator | Environment protocol and `cubix/steel.py` | State trace after reset with identical actions |
| Dataset or sensor | `cubix/lerobot.py` | Timestamps, calibration, ordering and missing samples |

For example, pass this controller to `rollout(env, task, controller, goals)`.
It moves each joint one tenth of the way to its goal per control tick.

```python
def controller(positions, goals):
    return positions + 0.1 * (goals - positions)
```

See [test_task.py](tests/test_task.py) for an environment you can use without a GPU.
For new observation or action types, document the interface and add an adapter.
Keep optional imports local. Avoid changing the solver for a learning experiment.

Run `python -m pytest -q`. In a pull request describe what changed, the verification
command and any hardware or data needed to reproduce it. Identify external source
revisions, licenses and modifications. Contributions are accepted under Apache-2.0.
