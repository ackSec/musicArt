"""ChunkBuffer: chunk queue with state snapshots + lock-free SPSC PCM ring.

Writer side (generator thread): push / flush_to_horizon, guarded by a small
metadata lock the reader never takes. Reader side (audio callback):
read_pcm is wait-free — preallocated ring, two plain int counters whose
loads/stores are atomic under the GIL.

Flush safety: truncation never moves the write head closer than 0.5 s ahead
of the read head, so a reader holding a stale write snapshot can never reach
truncated frames within one callback block.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..config import BufferCfg
from ..constants import BackendSpec


@dataclass
class BufferedChunk:
    samples: np.ndarray  # float32[chunk_frames, 2]
    state: object  # backend state to resume AFTER this chunk
    embedding: np.ndarray


class ResumePoint(NamedTuple):
    state: object
    embedding: np.ndarray


class _Rec(NamedTuple):
    end_abs: int
    state: object
    embedding: np.ndarray


class ChunkBuffer:
    def __init__(self, spec: BackendSpec, cfg: BufferCfg):
        self._sr = spec.sample_rate
        self._target_s = cfg.target_s
        self._arm_s = cfg.arm_extender_s
        self._emergency_s = cfg.emergency_s
        self._recover_s = cfg.recover_s
        self._xf = int(round(cfg.crossfade_ms / 1000.0 * self._sr))
        cap_s = cfg.target_s + 2 * spec.chunk_s + 4.0
        self._cap = int(cap_s * self._sr)
        self._ring = np.zeros((self._cap, spec.channels), dtype=np.float32)
        self._read = 0  # absolute frame counters, monotonic
        self._write = 0
        self._chunks: deque[_Rec] = deque()
        self._meta = threading.Lock()
        if self._xf > 0:
            th = np.linspace(0.0, np.pi / 2.0, self._xf, endpoint=False)
            self._fade_in = np.sin(th).astype(np.float32)[:, None]
            self._fade_out = np.cos(th).astype(np.float32)[:, None]
        self._bstate = "normal"
        self.on_low = threading.Event()
        self.on_emergency = threading.Event()
        self.on_recovered = threading.Event()

    # -- depth ----------------------------------------------------------------
    @property
    def depth_s(self) -> float:
        return max(0, self._write - self._read) / self._sr

    # -- ring helpers (writer side) --------------------------------------------
    def _copy_in(self, abs_pos: int, data: np.ndarray) -> None:
        n = len(data)
        if n == 0:
            return
        i = abs_pos % self._cap
        k = min(n, self._cap - i)
        self._ring[i : i + k] = data[:k]
        if n > k:
            self._ring[: n - k] = data[k:]

    def _mix_tail(self, abs_pos: int, head: np.ndarray) -> None:
        xf = len(head)
        mixed = head * self._fade_in[:xf]
        i = abs_pos % self._cap
        k = min(xf, self._cap - i)
        self._ring[i : i + k] *= self._fade_out[:k]
        self._ring[i : i + k] += mixed[:k]
        if xf > k:
            self._ring[: xf - k] *= self._fade_out[k:xf]
            self._ring[: xf - k] += mixed[k:]

    # -- writer API -------------------------------------------------------------
    def push(self, c: BufferedChunk, stop: threading.Event | None = None) -> bool:
        n = len(c.samples)
        while self.depth_s >= self._target_s:  # blocks at target depth
            if stop is not None and stop.is_set():
                return False
            time.sleep(0.02)
        with self._meta:
            w = self._write
            samples = np.asarray(c.samples, dtype=np.float32)
            if w == 0:
                self._copy_in(0, samples)
                self._write = n
            else:
                xf = min(self._xf, n)
                if xf > 0:
                    self._mix_tail(w - xf, samples[:xf])
                self._copy_in(w, samples[xf:])
                self._write = w + n - xf
            self._chunks.append(_Rec(self._write, c.state, c.embedding))
            r = self._read
            while self._chunks and self._chunks[0].end_abs <= r:
                self._chunks.popleft()
        return True

    def flush_to_horizon(self, keep_s: float) -> ResumePoint | None:
        with self._meta:
            r = self._read
            keep_abs = max(r + int(keep_s * self._sr), r + self._sr // 2)
            cut = None
            for idx, rec in enumerate(self._chunks):
                if rec.end_abs >= keep_abs:
                    cut = idx
                    break
            if cut is None or cut == len(self._chunks) - 1:
                return None  # nothing meaningful to cut
            rec = self._chunks[cut]
            while len(self._chunks) > cut + 1:
                self._chunks.pop()
            self._write = rec.end_abs
            return ResumePoint(rec.state, rec.embedding)

    # -- reader API (audio callback; wait-free) -----------------------------------
    def read_pcm(self, frames: int, out: np.ndarray) -> int:
        r = self._read
        avail = self._write - r
        if avail <= 0 or frames <= 0:
            return 0
        n = min(frames, avail)
        i = r % self._cap
        k = min(n, self._cap - i)
        out[:k] = self._ring[i : i + k]
        if n > k:
            out[k:n] = self._ring[: n - k]
        self._read = r + n
        return n

    # -- threshold state machine (control thread) ---------------------------------
    def poll_events(self) -> list[str]:
        d = self.depth_s
        ev: list[str] = []
        if self._bstate == "normal":
            if d < self._arm_s:
                self._bstate = "low"
                self.on_low.set()
                self.on_recovered.clear()
                ev.append("buffer_low")
        if self._bstate == "low":
            if d < self._emergency_s:
                self._bstate = "emergency"
                self.on_emergency.set()
                ev.append("buffer_emergency")
            elif d >= self._recover_s:
                self._bstate = "normal"
                self.on_low.clear()
                ev.append("buffer_ok")
        if self._bstate == "emergency" and d >= self._recover_s:
            self._bstate = "normal"
            self.on_emergency.clear()
            self.on_low.clear()
            self.on_recovered.set()
            ev.append("buffer_recovered")
        return ev
