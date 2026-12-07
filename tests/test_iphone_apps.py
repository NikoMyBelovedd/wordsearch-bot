"""Apps go through CoreDevice's app service, never DVT: a game launched by DVT writes its
output into DTServiceHub, which hangs after hours and freezes every relaunched game on its
splash (getcolor-bot ac279d0). pid / kill find the process by the app's install folder."""

from __future__ import annotations

import signal
import sys
import types

import pytest

from wsbot.iphone import IPhone

APP = "/private/var/containers/Bundle/Application/ABC/Game.app"


@pytest.fixture
def svc(monkeypatch):
    state = {"apps": [{"bundleIdentifier": "com.game", "path": APP}], "calls": []}

    class FakeAppService:
        def __init__(self, rsd):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def launch_application(self, bundle, args, kill_existing=False):
            state["calls"].append(("launch", bundle, kill_existing))
            return {"processToken": {"processIdentifier": 321}}

        async def list_processes(self):
            return [
                {"processIdentifier": 1, "executableURL": {"relative": "file:///usr/libexec/x"}},
                {"processIdentifier": 77, "executableURL": {"relative": f"file://{APP}/Game"}},
            ]

        async def list_apps(self):
            state["calls"].append(("list_apps",))
            return state["apps"]

        async def send_signal_to_process(self, pid, sig):
            state["calls"].append(("signal", pid, sig))

    mod = types.ModuleType("pymobiledevice3.remote.core_device.app_service")
    mod.AppServiceService = FakeAppService
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return state


def run(p, op, bundle="com.game"):
    return p._call(p._app(op, bundle), 5)


def test_launch_kills_a_running_copy_and_returns_its_pid(svc):
    p = IPhone("fake")
    assert run(p, "launch") == 321
    assert svc["calls"] == [("launch", "com.game", True)]


def test_pid_and_kill_find_the_process_by_install_folder(svc):
    p = IPhone("fake")
    assert run(p, "pid") == 77
    assert run(p, "kill") == 77
    assert ("signal", 77, signal.SIGKILL) in svc["calls"]
    assert svc["calls"].count(("list_apps",)) == 1  # the install folder is remembered


def test_an_app_not_running_or_not_installed_is_pid_0(svc):
    p = IPhone("fake")
    assert run(p, "pid", "com.other") == 0
    svc["apps"][0]["path"] = "/moved/after/update.app"
    assert run(p, "kill") == 0
    assert not any(c[0] == "signal" for c in svc["calls"])


def test_front_brings_a_running_copy_back_without_killing_it(svc):
    p = IPhone("fake")
    assert run(p, "front") == 321
    assert svc["calls"] == [("launch", "com.game", False)]
