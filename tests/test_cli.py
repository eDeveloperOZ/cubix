"""Check command dispatch without constructing a simulation or touching user files."""

import sys
from pathlib import Path

import pytest

from cubix import cli, tabletop


@pytest.mark.parametrize("verb", ["all", "demo", "train", "evaluate"])
def test_reach_dispatch(monkeypatch, verb):
    calls = []
    monkeypatch.setattr(cli, "experiment", calls.append)
    monkeypatch.setattr(sys, "argv", ["cubix", verb, "scene", "--task", "task.json"])
    cli.main()
    (args,) = calls
    assert (args.command, args.scene, args.task) == (
        verb,
        Path("scene"),
        Path("task.json"),
    )


def test_tabletop_dispatch(monkeypatch):
    calls = []

    def run(example, output):
        calls.append((example, output))
        return {"test": [{"success": True}]}

    monkeypatch.setattr(tabletop, "experiment", run)
    monkeypatch.setattr(sys, "argv", ["cubix", "tabletop", "run", "--run", "out"])
    cli.main()
    assert calls == [(Path("examples/tabletop"), Path("out"))]
