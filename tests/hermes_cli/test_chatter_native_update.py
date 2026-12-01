from argparse import Namespace
from unittest.mock import Mock

import pytest

from hermes_cli import update_contract


@pytest.fixture
def chatter(monkeypatch, tmp_path):
    monkeypatch.setattr(update_contract, "CHATTER_RUNTIME_ROOT", tmp_path)
    monkeypatch.setattr(update_contract.socket, "gethostname", lambda: "chatter.example")
    return tmp_path


def test_guard_is_scoped(chatter, monkeypatch):
    assert update_contract.chatter_native_update_blocked(chatter)
    assert not update_contract.chatter_native_update_blocked(chatter / "other")
    monkeypatch.setattr(update_contract.socket, "gethostname", lambda: "theotherone")
    assert not update_contract.chatter_native_update_blocked(chatter)


def test_cli_refuses_before_updater_lock(chatter, monkeypatch, capsys):
    from hermes_cli import main, update_cmd_common, update_owning_install

    monkeypatch.setattr(main, "PROJECT_ROOT", chatter)
    monkeypatch.setattr(update_owning_install, "retarget_to_owning_install", Mock(side_effect=AssertionError))
    monkeypatch.setattr(update_cmd_common, "_record_stop", Mock())
    monkeypatch.setattr(main, "_install_hangup_protection", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        main.cmd_update(Namespace())
    assert error.value.code == 2
    assert update_contract.CHATTER_UPDATE_MESSAGE in capsys.readouterr().out


@pytest.mark.asyncio
async def test_gateway_refuses_before_spawn(chatter, monkeypatch):
    from gateway import run, slash_commands
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource

    runner = object.__new__(run.GatewayRunner)
    event = MessageEvent(text="/update", source=SessionSource(
        platform=Platform.TELEGRAM, user_id="1", chat_id="2", chat_type="dm",
    ))
    monkeypatch.setattr(slash_commands, "project_root_str", lambda: str(chatter))
    monkeypatch.setattr(run, "_resolve_hermes_bin", Mock(side_effect=AssertionError))
    assert await runner._handle_update_command(event) == update_contract.CHATTER_UPDATE_MESSAGE


@pytest.mark.asyncio
async def test_dashboard_hides_update_and_refuses_before_spawn(chatter, monkeypatch):
    from hermes_cli import web_server, web_server_files
    from hermes_cli.web_routers import actions

    monkeypatch.setattr(web_server, "PROJECT_ROOT", chatter)
    monkeypatch.setattr(actions, "_server_path", lambda _: chatter)
    monkeypatch.setattr(actions, "_record_completed_action", Mock())
    monkeypatch.setattr(actions, "_spawn_hermes_action", Mock(side_effect=AssertionError))
    assert web_server_files._dashboard_local_update_managed_externally()
    response = await actions.update_hermes()
    assert response["pid"] is None
    assert response["update_command"] == "/hermes-runtime-update"
    assert response["message"] == update_contract.CHATTER_UPDATE_MESSAGE
