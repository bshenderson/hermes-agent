"""Concurrent Dashboard and activation ownership checks for Chatter's shared marker."""
import importlib
import multiprocessing
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gateway import drain_control as drain
from hermes_cli.dashboard_auth import token_auth
from hermes_cli.dashboard_auth.base import TokenPrincipal
from hermes_cli.web_routers.actions import router

URL = "/api/gateway/drain"


class FixtureTokenProvider:
    def verify_token(self, *, token):
        if token in ("fixture-dashboard-a", "fixture-dashboard-b"):
            return TokenPrincipal(principal=token, provider="fixture")


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    provider = FixtureTokenProvider()
    monkeypatch.setattr(token_auth, "list_token_entries", lambda: [("fixture", provider)])
    monkeypatch.setattr(token_auth, "_token_routes", {URL})
    app = FastAPI()
    app.middleware("http")(token_auth.token_auth_middleware)
    app.include_router(router)
    with TestClient(app) as client:
        yield client


def submit(client, action, principal="fixture-dashboard-a"):
    return client.post(URL, json={"action": action}, headers={"Authorization": f"Bearer {principal}"})


def controller_module():
    path = Path(os.environ["GXTD1050_CONTROLLER_FIXTURE"]).resolve()
    sys.path.insert(0, str(path))
    return importlib.import_module("activation")


def setup_controller_drain(directory, root, state):
    controller = controller_module()
    controller.fence_paths = lambda _: (directory / "owned-drain.json", drain.drain_request_path(root))
    controller.publish_fence(directory, state, {"attempt": "gxtd1050-fixture"}, "none")
    return controller


def test_foreign_drain_conflicts_and_dashboard_owner_can_resume(dashboard, tmp_path):
    receipt = tmp_path / "receipt"
    receipt.mkdir()
    state = {}
    controller = setup_controller_drain(receipt, tmp_path, state)
    marker = drain.drain_request_path()
    before = marker.read_bytes(), marker.stat().st_ino
    with ThreadPoolExecutor(2) as pool:
        drain_request = pool.submit(submit, dashboard, "drain")
        resume_request = pool.submit(submit, dashboard, "cancel")
        assert [r.result(timeout=10).status_code for r in (drain_request, resume_request)] == [409, 409]
    assert (marker.read_bytes(), marker.stat().st_ino) == before

    controller.wait_gateway = lambda *_: None
    controller.release_owned(receipt, state, None, "fixture")
    assert not marker.exists()
    assert submit(dashboard, "drain").status_code == 200
    first = marker.read_bytes()
    assert submit(dashboard, "drain", "fixture-dashboard-b").status_code == 409
    assert submit(dashboard, "cancel", "fixture-dashboard-b").status_code == 409
    assert marker.read_bytes() == first
    assert submit(dashboard, "drain").status_code == 200
    assert submit(dashboard, "cancel").json()["was_draining"] is True
    assert submit(dashboard, "cancel").json()["was_draining"] is False


@pytest.mark.parametrize("raw", [b'{"principal":"dashboard"}', b'malformed marker'])
def test_legacy_or_unreadable_marker_is_not_adopted(dashboard, raw):
    marker = drain.drain_request_path()
    marker.write_bytes(raw)
    assert submit(dashboard, "drain").status_code == 409
    assert submit(dashboard, "cancel").status_code == 409
    assert marker.read_bytes() == raw


@pytest.mark.skipif(os.name != "posix", reason="POSIX marker path types")
def test_nonregular_marker_is_preserved(dashboard, tmp_path):
    marker = drain.drain_request_path()
    foreign = tmp_path / "foreign-fifo"
    os.mkfifo(foreign)
    marker.symlink_to(foreign)
    assert submit(dashboard, "drain").status_code == 409
    assert submit(dashboard, "cancel").status_code == 409
    assert marker.is_symlink() and marker.readlink() == foreign
    marker.unlink()
    os.mkfifo(marker)
    assert submit(dashboard, "drain").status_code == 409
    assert submit(dashboard, "cancel").status_code == 409
    assert marker.is_fifo()


def release_worker(directory, root, state, checked, proceed, removed, allow_return, result):
    controller = controller_module()
    controller.fence_paths = lambda _: (directory / "owned-drain.json", drain.drain_request_path(root))
    original = controller.fence_disposition

    def pause_after_check(path, tx):
        disposition = original(path, tx)
        if disposition == "owned" and not checked.is_set():
            checked.set()
            assert proceed.wait(10)
        return disposition

    def pause_after_release(*_):
        removed.set()
        assert allow_return.wait(10)

    controller.fence_disposition = pause_after_check
    controller.wait_gateway = pause_after_release
    try:
        controller.release_owned(directory, state, None, "fixture")
    except controller.core.Refusal as exc:
        result.put(str(exc))
    else:
        result.put("released")


def test_dashboard_requests_serialize_with_controller_check_and_unlink(dashboard, tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("Chatter cross-process controller fixture")
    receipt = tmp_path / "receipt"
    receipt.mkdir()
    state = {}
    setup_controller_drain(receipt, tmp_path, state)
    marker = drain.drain_request_path()
    inode = marker.stat().st_ino
    ctx = multiprocessing.get_context("spawn")
    checked, proceed, removed, allow_return = (ctx.Event() for _ in range(4))
    result = ctx.Queue()
    worker = ctx.Process(target=release_worker,
                         args=(receipt, tmp_path, state, checked, proceed, removed, allow_return, result))
    wanted = ctx.Queue()
    original = drain.drain_marker_lock

    @contextmanager
    def observed_lock(*args, **kwargs):
        wanted.put("waiting")
        with original(*args, **kwargs):
            yield

    monkeypatch.setattr(drain, "drain_marker_lock", observed_lock)
    worker.start()
    try:
        assert checked.wait(12)
        with ThreadPoolExecutor(2) as pool:
            acquire = pool.submit(submit, dashboard, "drain")
            cancel = pool.submit(submit, dashboard, "cancel", "fixture-dashboard-b")
            try:
                assert [wanted.get(timeout=6), wanted.get(timeout=6)] == ["waiting", "waiting"]
                assert not acquire.done() and not cancel.done()
                assert marker.stat().st_ino == inode
            finally:
                proceed.set()
            assert removed.wait(10)
            assert acquire.result(timeout=8).status_code == 200
            assert cancel.result(timeout=8).status_code in (200, 409)
            assert drain.read_drain_request()["owner"] == ["dashboard-token", "fixture", "fixture-dashboard-a"]
            foreign = marker.read_bytes(), marker.stat().st_ino
        allow_return.set()
        assert result.get(timeout=10) == "new drain appeared after release"
        assert (marker.read_bytes(), marker.stat().st_ino) == foreign
    finally:
        proceed.set()
        allow_return.set()
        worker.join(12)
        if worker.is_alive():
            worker.kill()
            worker.join()


def test_controller_begin_cannot_replace_dashboard_marker(dashboard, tmp_path):
    assert submit(dashboard, "drain").status_code == 200
    marker = drain.drain_request_path()
    original = marker.read_bytes(), marker.stat().st_ino
    receipt = tmp_path / "receipt"
    receipt.mkdir()
    with pytest.raises(FileExistsError):
        setup_controller_drain(receipt, tmp_path, {})
    assert (marker.read_bytes(), marker.stat().st_ino) == original
