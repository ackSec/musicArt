"""Shared runtime status board. Plain attributes only: every field is read or

written atomically under the GIL from different threads (no locks needed by
design — the audio callback never touches this object).
"""

from __future__ import annotations

import time


class Status:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.rtf = 0.0
        self.buffer_s = 0.0
        self.source = "buffer"  # "buffer" | "extender"
        self.underruns = 0
        self.clip_engaged = 0
        self.gen_alive = True
        self.audio_started = False
        self.flushes = 0

    @property
    def uptime_s(self) -> float:
        return time.monotonic() - self.started

    @property
    def health(self) -> str:
        return "ok" if (self.gen_alive and self.source == "buffer") else "degraded"
