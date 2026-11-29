"""iPhone ads (tester iPhone 13, 1080x2337 frames): an ad playing under iOS's App Store
card gets no taps, is logged as a known ad screen, and the unknown-screen relaunch
still comes after its normal timeout. Frames are real, in tests/data/ios_ads."""

from __future__ import annotations

import glob
import threading

import cv2
import numpy as np
import pytest
import test_screens as ts
from test_screens import CALIB, ROOT, run, watcher_on

from wsbot import skoverlay
from wsbot import watcher as watcher_mod
from wsbot.shot import Shot

ADS = ROOT / "tests" / "data" / "ios_ads"


def frame(name: str) -> np.ndarray:
    img = cv2.imread(str(ADS / f"{name}.jpg"))
    assert img is not None, name
    return img


@pytest.fixture
def clock(monkeypatch):
    c = ts.Clock()
    monkeypatch.setattr(watcher_mod.time, "monotonic", c)
    main = threading.main_thread()
    real_sleep = watcher_mod.time.sleep
    monkeypatch.setattr(
        watcher_mod.time,
        "sleep",
        lambda s: None if threading.current_thread() is main else real_sleep(s),
    )
    return c


def shot_of(name: str, seq: int = 1) -> Shot:
    return Shot(seq, frame(name), CALIB)


@pytest.mark.parametrize("name", ["ad_skoverlay_a", "ad_skoverlay_b"])
def test_app_store_card_is_found_on_the_get_capsule(name):
    box = skoverlay.find_card(frame(name))
    assert box is not None
    x0, y0, x1, y1 = box
    assert 760 < x0 < 850 and x1 < 1060 and 2000 < y0 < y1 < 2150  # the grey Get pill


@pytest.mark.parametrize("scale", [0.5, 0.695])  # a 540 wide frame, an SE-wide frame (750)
def test_card_found_at_other_phone_sizes(scale):
    img = cv2.resize(
        frame("ad_skoverlay_a"), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    assert skoverlay.find_card(img) is not None


def test_card_found_on_a_shorter_phone():
    """An SE is 16:9: squash the height; the card is still the lower screen's capsule."""
    img = frame("ad_skoverlay_a")
    short = cv2.resize(img, (750, 1334), interpolation=cv2.INTER_AREA)
    assert skoverlay.find_card(short) is not None


@pytest.mark.parametrize(
    "name", ["appstore_loading", "appstore_product", "home_no_game_icon", "black_bottom_banner"]
)
def test_other_screens_are_not_the_card(name):
    assert skoverlay.find_card(frame(name)) is None


def test_no_game_screen_or_alert_reads_as_the_card():
    seen = []
    for f in glob.glob(str(ROOT / "tests" / "data" / "*" / "*.jpg")):
        img = cv2.imread(f)
        if "ios_ads" not in f and img is not None and skoverlay.find_card(img) is not None:
            seen.append(f)
    assert seen == []


def test_ad_with_app_store_card_gets_no_taps_no_dump_then_relaunch(clock, tmp_path):
    shots = [shot_of("ad_skoverlay_a", i) for i in range(1, 100)]
    w, phone = watcher_on(shots, tmp_path)
    w.last_known = clock.t  # we were in the game when the level ended
    run(w, clock, 30)
    assert phone.taps == []
    assert not w.blind_taps_ok()  # the bot's own clear taps / tutorial taps are off
    assert not list(tmp_path.glob("unknown_popup_*"))  # a known ad screen
    assert phone.launches == 0  # waiting for the ad's own close
    run(w, clock, watcher_mod.UNKNOWN_RELAUNCH_S)
    assert phone.launches == 1
    assert phone.taps == []


def test_black_screen_with_a_bottom_banner_is_not_tapped(clock, tmp_path):
    w, phone = watcher_on([shot_of("black_bottom_banner", i) for i in range(1, 100)], tmp_path)
    w.last_known = clock.t
    run(w, clock, 20)
    banner_top = int(frame("black_bottom_banner").shape[0] * 0.9)
    assert all(y < banner_top for _, y, _ in phone.taps)
    assert w.ad_seen < 0  # not read as an ad card
