"""Command-line entrypoint: `wsbot` (TUI) or `wsbot --headless`."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANDROID_USER_ENV = "AHQ_ANDROID_USER"  # = device.USER_ENV (device.py loads cv2, so not imported)
DEFAULT_SERIAL = "ios"  # the iPhone over USB; --serial picks an adb device
EXIT_ALREADY_RUNNING = 3  # another bot already plays on this phone
EXIT_GAVE_UP = 4  # stuck past every recovery (dead screen stream, lost the game): restart me


def _one_thread_each() -> None:
    """A farm runs one bot per phone: OpenCV's per-call worker threads (one per core,
    in every bot) only add switching. One each unless WSBOT_THREADS says otherwise."""
    import cv2

    cv2.setNumThreads(int(os.environ.get("WSBOT_THREADS") or 1))


def _memory_report() -> None:
    """local/memreport (a file) or $WSBOT_MEMREPORT: log where Python memory goes,
    2 and 10 minutes in (tracemalloc; slows the bot a little, so only on request)."""
    if not (os.environ.get("WSBOT_MEMREPORT") or (ROOT / "local" / "memreport").exists()):
        return
    import threading
    import time
    import tracemalloc

    tracemalloc.start(3)

    def report() -> None:
        from .log import log

        for wait in (120, 480):
            time.sleep(wait)
            snap = tracemalloc.take_snapshot()
            total = sum(s.size for s in snap.statistics("filename"))
            log("DIAG", f"memreport: python-tracked {total / 1e6:.0f} MB")
            for stat in snap.statistics("traceback")[:20]:
                where = " <- ".join(
                    f"{f.filename.rsplit(os.sep, 1)[-1]}:{f.lineno}" for f in stat.traceback
                )
                log("DIAG", f"memreport: {stat.size / 1e6:6.1f} MB x{stat.count} {where}")

    threading.Thread(target=report, daemon=True, name="memreport").start()


def main() -> None:
    from .protect import require
    from .slim import slim

    require(ROOT)

    slim()
    _one_thread_each()
    _memory_report()
    p = argparse.ArgumentParser(prog="wsbot", description="Word Search Explorer auto-solver")
    p.add_argument(
        "--serial",
        help="ADB serial, or ios / ios:UDID for an iPhone over USB (default: $WSBOT_SERIAL or ios)",
    )
    p.add_argument(
        "--android-user",
        type=int,
        help="Android user the game is installed in (work profile 10, Secure Folder 150); "
        "default: $AHQ_ANDROID_USER, else the first user that has the game",
    )
    p.add_argument("--headless", action="store_true", help="run without the TUI")
    p.add_argument(
        "--mode",
        choices=["play", "nonstop", "custom", "single"],
        default="nonstop",
        help="--headless goal: nonstop (or play, the same) = no pace; custom = --per-day levels a day",
    )
    p.add_argument(
        "--per-day", type=int, help="--mode custom: levels per day (default: saved setting)"
    )
    p.add_argument("--fast", action="store_true", help="no idling or breaks (testing)")
    p.add_argument("--levels", type=int, help="stop after this many levels")
    p.add_argument("--dry-run", action="store_true", help="decide everything, touch nothing")
    p.add_argument("--diagnose", action="store_true", help="score every template on this frame")
    p.add_argument("--calibrate", action="store_true", help="save an annotated overlay")
    p.add_argument("--capture", metavar="NAME", help="save a popup template from the screen")
    p.add_argument("--crop", metavar="X,Y,W,H", help="crop box for --capture (calib space)")
    p.add_argument("--level-done", action="store_true", help="--capture: marks level end")
    p.add_argument("--report", action="store_true", help="zip logs + screenshots to send back")
    p.add_argument(
        "--debug", action="store_true", help="detailed logs + snapshots for --report ($WSBOT_DEBUG)"
    )
    args = p.parse_args()
    serial = args.serial or os.environ.get("WSBOT_SERIAL") or DEFAULT_SERIAL
    if args.android_user is not None:  # the Android device reads it from the environment
        os.environ[ANDROID_USER_ENV] = str(args.android_user)
    if args.report:
        from .debug import make_report

        return make_report(ROOT)
    if args.debug or os.environ.get("WSBOT_DEBUG"):
        from .debug import setup

        setup(ROOT)
    if args.capture:
        return capture(serial, args.capture, args.crop, args.level_done)
    if args.diagnose or args.calibrate:
        from .diagnostics import run as diag

        return diag(serial, ROOT, overlay=args.calibrate)
    if args.headless:
        try:
            return headless(serial, args.mode, args.per_day, args.dry_run, args.fast, args.levels)
        except KeyboardInterrupt:  # stopped before the bot was up (its SIGINT handler)
            print("stopped")
            return None

    from .tui import run_tui

    run_tui(serial, ROOT, dry_run=args.dry_run)


def make_goal(mode: str, per_day: int | None, serial: str, fast: bool = False):
    from dataclasses import replace

    from .goal import Goal, Progress, local_file
    from .schedule import load_custom

    progress = Progress(local_file(ROOT, serial, "progress.json"))
    if mode == "single":
        return Goal.single(progress)
    if mode == "custom":
        schedule = load_custom(ROOT / "local" / "settings.json")
        if per_day:
            schedule.per_day = per_day
        goal = Goal.custom(progress, schedule)
    else:  # "play" too: older AutomationHQ versions send it, and it no longer forces a pace
        goal = Goal.nonstop(progress)
    if fast and goal.schedule:
        goal.schedule = replace(goal.schedule, hours_min=0, hours_max=0, break_every_max=0)
    return goal


def headless(
    serial: str, mode: str, per_day: int | None, dry_run: bool, fast: bool, levels: int | None
) -> None:
    from .bot import Bot
    from .log import file_sink, set_sinks, stdout_sink

    (ROOT / "local").mkdir(exist_ok=True)
    set_sinks(stdout_sink, file_sink(ROOT / "local" / "wsbot.log"))
    from .instance import AlreadyRunning

    goal = make_goal(mode, per_day, serial, fast)
    goal.session_target = levels
    try:
        bot = Bot(serial, ROOT, goal, dry_run=dry_run)
    except AlreadyRunning as exc:
        print(f"{exc} ({serial}).", file=sys.stderr)
        sys.exit(EXIT_ALREADY_RUNNING)
    import threading
    import time

    from .log import log
    from .restart import RESTART_PAUSE_S, Restarts

    quit_asked = threading.Event()  # Ctrl+C: stop for good, no restart

    def on_sigint(*_) -> None:
        quit_asked.set()
        bot.stop_event.set()

    signal.signal(signal.SIGINT, on_sigint)
    from .control import listen

    paused = bot.pause_event  # one pause switch for every restart
    listen(paused)
    tries = Restarts()
    while True:
        before = goal.session_levels
        bot.run()
        if not bot.fatal or quit_asked.is_set():
            return
        if not tries.again(played=goal.session_levels > before):
            print(f"The bot stopped: {bot.fatal}", file=sys.stderr)
            sys.exit(EXIT_GAVE_UP)
        log("RECOVERY", f"restarting the bot in {RESTART_PAUSE_S:.0f}s (try {tries.count})")
        if quit_asked.wait(RESTART_PAUSE_S):
            return
        try:
            bot = Bot(serial, ROOT, goal, dry_run=dry_run)
        except Exception as exc:  # phone unplugged, another bot took it: retry or give up
            log("ERROR", f"restarting the bot failed: {exc!r}")
            if not tries.again(played=False):
                print(f"The bot stopped: {exc}", file=sys.stderr)
                sys.exit(EXIT_GAVE_UP)
            time.sleep(RESTART_PAUSE_S)
            continue
        bot.pause_event = paused


def capture(serial: str, name: str, crop: str | None, level_done: bool) -> None:
    from .device import open_device
    from .imgio import imwrite

    device = open_device(serial)
    frame = device.frame()
    if not crop:
        (ROOT / "diagnostics").mkdir(exist_ok=True)
        out = ROOT / "diagnostics" / f"capture_{name}.png"
        imwrite(out, frame)
        print(f"saved full frame to {out}; pick a box INSIDE the button and rerun with --crop")
        return
    x, y, w, h = (int(v) for v in crop.split(","))
    folder = ROOT / device.templates
    imwrite(folder / "popups" / f"{name}.png", frame[y : y + h, x : x + w])
    registry = folder / "popups.json"
    entries = json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else []
    entries = [e for e in entries if e["name"] != name]
    entry = {"name": name, "file": f"{name}.png", "threshold": 0.85, "cooldown": 1.5}
    if level_done:
        entry["level_done"] = True
    entries.append(entry)
    registry.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"registered popup '{name}' ({w}x{h})")


if __name__ == "__main__":
    sys.exit(main())
