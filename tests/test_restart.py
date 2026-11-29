"""The bot restarts itself after giving up (dogman 11/29: stuck 4 min on an unknown
screen stopped the bot; it should close and reopen the game instead)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import wsbot.restart as restart
from wsbot.restart import Restarts
from wsbot.tui import RunScreen


def test_restarts_stop_only_after_a_run_with_no_levels():
    tries = Restarts(limit=3)
    assert tries.again(played=False)
    assert tries.again(played=False)
    assert tries.again(played=True)  # a level in between: the count starts over
    assert tries.again(played=False)
    assert tries.again(played=False)
    assert not tries.again(played=False)


class FakeBot:
    def __init__(self, goal, outcomes):
        self.goal = goal
        self.outcomes = outcomes
        self.fatal = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()

    def run(self):
        levels, fatal = self.outcomes.pop(0)
        self.goal.session_levels += levels
        self.fatal = fatal


def run_screen(outcomes, monkeypatch):
    monkeypatch.setattr(restart, "RESTART_PAUSE_S", 0.0)
    goal = SimpleNamespace(session_levels=0)
    made = []
    logged = []

    def factory(serial, g):
        made.append(FakeBot(g, outcomes))
        return made[-1]

    app = SimpleNamespace(
        serial="emulator-5554", bot_factory=factory, sink=lambda *a: logged.append(a)
    )
    screen = SimpleNamespace(app=app, goal=goal, bot=None, stopping=False, error="")
    RunScreen._run_bot(screen)
    return screen, made, logged


def test_gave_up_bot_is_restarted_and_keeps_playing(monkeypatch):
    outcomes = [(5, "stuck on a screen it doesn't know"), (3, None)]
    screen, made, logged = run_screen(outcomes, monkeypatch)
    assert len(made) == 2
    assert screen.error == ""
    assert any("restarting the bot" in a[2] for a in logged)


def test_stops_after_restarts_that_play_nothing(monkeypatch):
    outcomes = [(0, "lost the game")] * (restart.RESTARTS_WITHOUT_LEVELS + 1)
    screen, made, _ = run_screen(list(outcomes), monkeypatch)
    assert len(made) == restart.RESTARTS_WITHOUT_LEVELS + 1
    assert screen.error.startswith("stopped: lost the game")


def test_finished_run_is_not_restarted(monkeypatch):
    screen, made, _ = run_screen([(10, None)], monkeypatch)
    assert len(made) == 1
    assert screen.error == ""
