"""Capacity preflight and run-boundary checks, with no model calls."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tools import delegate_media_capacity as capacity
from agent.subagents import spawn as delegate
from agent.subagents import batch as dispatch

MAIN = "media-default"
ELASTIC = "qwen38-27b-nvfp4-256k"


@pytest.mark.parametrize("route,free,count", [(MAIN, 1, 2), (ELASTIC, 1, 2), (ELASTIC, 0, 1), (ELASTIC, 2, 3)])
def test_refuse_before_child_construction(monkeypatch, route, free, count):
    monkeypatch.setattr(delegate, "_load_config", lambda: {"media_route_capacity": True})
    monkeypatch.setattr(delegate, "_get_max_concurrent_children", lambda: 2)
    monkeypatch.setattr(capacity, "free_slots", lambda _: free)
    monkeypatch.setattr(delegate, "_build_children", lambda *a, **kw: pytest.fail("built refused child"))
    result = delegate.delegate_task(parent_agent=SimpleNamespace(model=route),
                                    tasks=[{"goal": str(i)} for i in range(count)])
    assert "error" in json.loads(result)


@pytest.mark.parametrize("route,initial", [(MAIN, 1), (ELASTIC, 2), (ELASTIC, 1)])
def test_overlap_and_release(monkeypatch, route, initial):
    from contextlib import ExitStack
    monkeypatch.setattr(capacity, "_observe", lambda _: (initial, "obs"))
    with ExitStack() as stack:
        for _ in range(initial):
            slot = capacity.acquire_slot(route)
            assert slot is not None
            stack.callback(slot.close)
        assert capacity.acquire_slot(route) is None
    slot = capacity.acquire_slot(route)
    assert slot is not None
    slot.close()


def test_dispatch_rechecks_and_releases_after_error(monkeypatch):
    batch = MagicMock(media_capacity=True)
    batch.parent_agent.model = MAIN
    task, child = {"goal": "offline"}, SimpleNamespace(model=MAIN)
    monkeypatch.setattr(capacity, "_observe", lambda _: (1, "obs"))
    monkeypatch.setattr(delegate, "_run_single_child", MagicMock(side_effect=RuntimeError("fixture")))
    with pytest.raises(RuntimeError, match="fixture"):
        dispatch._Batch.run_child(batch, 0, task, child)
    monkeypatch.setattr(delegate, "_run_single_child", MagicMock(return_value={"status": "completed"}))
    assert dispatch._Batch.run_child(batch, 0, task, child)["status"] == "completed"
    monkeypatch.setattr(capacity, "_observe", lambda _: (0, "obs"))
    release = MagicMock()
    monkeypatch.setattr(dispatch, "_release_unstarted_child", release)
    assert dispatch._Batch.run_child(batch, 0, task, child)["api_calls"] == 0
    release.assert_called_once_with(batch, child)


def test_plain_profile_keeps_existing_cap(monkeypatch):
    monkeypatch.setattr(delegate, "_load_config", lambda: {})
    monkeypatch.setattr(delegate, "_get_max_concurrent_children", lambda: 1)
    monkeypatch.setattr(capacity, "free_slots", lambda _: pytest.fail("unrelated profile probed"))
    reply = delegate.delegate_task(parent_agent=SimpleNamespace(model=ELASTIC),
                                   tasks=[{"goal": "one"}, {"goal": "two"}])
    assert "max_concurrent_children is 1" in json.loads(reply)["error"]


def test_overlapping_processes_cannot_take_one_observed_position(monkeypatch):
    import subprocess
    import sys

    monkeypatch.setattr(capacity, "_observe", lambda _: (1, "obs"))
    code = (
        "from tools import delegate_media_capacity as c\n"
        "c._observe = lambda _: (1, 'obs')\n"
        f"print(c.acquire_slot({ELASTIC!r}) is not None)"
    )
    slot = capacity.acquire_slot(ELASTIC)
    assert slot is not None
    try:
        assert subprocess.check_output([sys.executable, "-B", "-c", code], text=True).strip() == "False"
    finally:
        slot.close()
    assert subprocess.check_output([sys.executable, "-B", "-c", code], text=True).strip() == "True"


def test_two_elastic_children_overlap_at_normal_parallel_dispatch(monkeypatch):
    from threading import Barrier
    from tests.agent.subagents.test_delegate_parallel_interrupt_join import _batch

    both_running = Barrier(2, timeout=5)
    parent = SimpleNamespace(model=ELASTIC, _interrupt_requested=False, quiet_mode=True, _delegate_spinner=None)
    children = [SimpleNamespace(model=ELASTIC, _delegate_role="leaf") for _ in range(2)]
    batch = _batch(children, parent)
    batch.media_capacity = True
    monkeypatch.setattr(capacity, "_observe", lambda _: (2, "obs"))

    def offline_child(task_index, **kwargs):
        both_running.wait()
        return {"status": "completed", "task_index": task_index, "api_calls": 0,
                "duration_seconds": 0, "summary": "offline"}

    monkeypatch.setattr(delegate, "_run_single_child", offline_child)
    results = []
    dispatch._run_children_parallel(batch, results, honor_parent_interrupt=True)
    assert sorted((r["task_index"], r["status"]) for r in results) == [(0, "completed"), (1, "completed")]


@pytest.mark.parametrize("first_finished", [0, 1])
def test_elastic_replacement_accepts_either_completion_order(monkeypatch, first_finished):
    from contextlib import ExitStack
    observation = (2, "idle")
    monkeypatch.setattr(capacity, "_observe", lambda _: observation)
    with ExitStack() as cleanup:
        pair = [cleanup.enter_context(capacity.acquire_slot(ELASTIC)) for _ in range(2)]
        pair[first_finished].close()
        observation = (1, "remaining-lease")
        cleanup.enter_context(capacity.acquire_slot(ELASTIC))
        assert capacity.acquire_slot(ELASTIC) is None


def test_timed_out_child_retains_position_until_terminal_cleanup(monkeypatch, tmp_path):
    from threading import Event
    from tests.agent.subagents.test_delegate_subagent_timeout_diagnostic import _StubChild

    child = _StubChild(api_call_count=1, hang_seconds=10)
    child.model = MAIN
    child.interrupt = lambda: None  # simulate I/O that cannot be interrupted
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.subagents.child_run._get_child_timeout", lambda: 0.1)
    monkeypatch.setattr(capacity, "_observe", lambda _: (1, "idle"))
    parent = MagicMock(model=MAIN)
    parent._current_task_id = None
    batch = SimpleNamespace(media_capacity=True, parent_agent=parent, owner_kwargs=lambda: {})
    terminal = Event()
    closed = []
    acquire = capacity.acquire_slot

    def counted_claim(model):
        slot = acquire(model)
        if slot is None:
            return None

        def close():
            slot.close()
            closed.append(True)
            terminal.set()

        return SimpleNamespace(close=close)

    monkeypatch.setattr(capacity, "acquire_slot", counted_claim)
    try:
        result = dispatch._Batch.run_child(batch, 0, {"goal": "offline timeout"}, child)
        assert result["status"] == "timeout"
        assert not terminal.is_set()
        assert acquire(MAIN) is None
    finally:
        child._hang.set()
    assert terminal.wait(3)
    replacement = acquire(MAIN)
    assert replacement is not None
    replacement.close()
    assert closed == [True]
