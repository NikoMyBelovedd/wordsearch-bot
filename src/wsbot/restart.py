"""The bot gives up when it can't get the game back (stuck on a screen it doesn't know,
a dead screen stream). Instead of stopping there, the headless run and the TUI start a
new bot from scratch (game closed and reopened, phone link reopened). Only after
RESTARTS_WITHOUT_LEVELS restarts in a row with no level played between them does it stop.
"""

from __future__ import annotations

RESTART_PAUSE_S = 20.0
RESTARTS_WITHOUT_LEVELS = 5


class Restarts:
    """Counts restarts in a row with no level played; a played level starts the count over."""

    def __init__(self, limit: int = RESTARTS_WITHOUT_LEVELS) -> None:
        self.limit = limit
        self.count = 0

    def again(self, played: bool) -> bool:
        """Another restart? `played`: a level was played since the last one."""
        self.count = 1 if played else self.count + 1
        return self.count <= self.limit
