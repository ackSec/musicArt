"""GeneratorWorker: the single thread that owns all magenta_rt generation

calls. Loop: snapshot embedding -> generate_chunk -> push to buffer; handles
flush-to-horizon on user events (coalesced) and the debug stall hook.

This file (plus embeddings.py at startup) is the ONLY runtime magenta_rt
import site (CLAUDE.md hard rule) — see RealBackend below.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from ..config import EngineConfig
from ..constants import BackendSpec
from .buffer import BufferedChunk, ChunkBuffer

log = logging.getLogger("continuum.generator")


class GeneratorWorker:
    def __init__(self, backend, steering, buffer: ChunkBuffer, status,
                 cfg: EngineConfig, spec: BackendSpec):
        self._backend = backend
        self._steering = steering
        self._buffer = buffer
        self._status = status
        self._cfg = cfg
        self._spec = spec
        self.stop_event = threading.Event()
        self.heartbeat = time.monotonic()
        self.stall_until = 0.0  # debug hook (POST /debug/stall)
        self.flush_count = 0
        self._last_seq: int | None = None
        self._last_flush_t = -1e9
        self._thread = threading.Thread(target=self._run, name="generator", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def request_stall(self, seconds: float) -> None:
        self.stall_until = time.monotonic() + seconds
        log.warning("debug stall requested: generator suspended for %.1fs", seconds)

    # -- worker body ---------------------------------------------------------
    def _run(self) -> None:
        try:
            self._loop()
        except Exception:
            log.exception("generator thread died (engine error)")
            self._status.gen_alive = False

    def _loop(self) -> None:
        gen = self._cfg.gen
        keep_s = self._cfg.buffer.flush_keep_horizon_s
        target_s = self._cfg.buffer.target_s
        flush_min = self._cfg.flush_min_interval_s
        state = None

        snap = self._steering.snapshot()
        for i in range(gen.warmup_chunks):  # warm-up: generate and discard
            state, _ = self._backend.generate_chunk(
                state=state, style=snap.embedding,
                temperature=gen.temperature, topk=gen.topk)
            self.heartbeat = time.monotonic()
        self._steering.notify_pushed_embedding(snap.embedding)
        self._last_seq = snap.user_event_seq
        log.info("generator warm-up done (%d chunks discarded)", gen.warmup_chunks)

        while not self.stop_event.is_set():
            self.heartbeat = time.monotonic()
            now = time.monotonic()
            if now < self.stall_until:
                time.sleep(0.02)
                continue
            snap = self._steering.snapshot()
            pending = snap.user_event_seq != self._last_seq
            if pending and (now - self._last_flush_t) >= flush_min:
                rp = self._buffer.flush_to_horizon(keep_s)
                self._last_seq = snap.user_event_seq
                self._last_flush_t = now
                pending = False
                if rp is not None:
                    state = rp.state
                    self._steering.notify_pushed_embedding(rp.embedding)
                    snap = self._steering.snapshot()  # recompute against new cap reference
                    self.flush_count += 1
                    self._status.flushes = self.flush_count
                    log.info("flush: truncated to %.2fs, resuming from kept state",
                             self._buffer.depth_s)
            if self._buffer.depth_s >= target_s:
                time.sleep(0.02 if pending else 0.05)
                continue
            t0 = time.perf_counter()
            state2, samples = self._backend.generate_chunk(
                state=state, style=snap.embedding,
                temperature=gen.temperature, topk=gen.topk)
            dt = time.perf_counter() - t0
            self.heartbeat = time.monotonic()
            if dt > gen.slow_call_s:
                log.warning("gen_slow: generate_chunk took %.2fs (stall path, call kept)", dt)
            rtf = self._spec.chunk_s / max(dt, 1e-6)
            self._status.rtf = rtf if self._status.rtf == 0 else (0.8 * self._status.rtf + 0.2 * rtf)
            chunk = BufferedChunk(np.asarray(samples, dtype=np.float32), state2, snap.embedding)
            if self._buffer.push(chunk, stop=self.stop_event):
                self._steering.notify_pushed_embedding(snap.embedding)
                state = state2
        log.info("generator stopped")


class GeneratorSupervisor:
    """Detects a dead/heartbeat-stale generator and rebuilds the backend once

    in a fresh thread (SPEC §6.5). On rebuild failure: log clearly and let
    the extender keep playing until Ctrl-C."""

    def __init__(self, factory, worker: GeneratorWorker, status, timeout_s: float):
        self._factory = factory  # () -> started GeneratorWorker (fresh backend)
        self.worker = worker
        self._status = status
        self._timeout = timeout_s
        self._rebuilding = False
        self._attempted = False
        self._gave_up = False

    def check(self) -> None:
        w = self.worker
        if w.stop_event.is_set() or self._rebuilding:
            return
        dead = (not w.alive) or (time.monotonic() - w.heartbeat > self._timeout)
        if not dead:
            return
        if self._attempted:
            if not self._gave_up:
                self._gave_up = True
                log.error("generator dead again after one rebuild — extender will keep "
                          "playing; restart the app (Ctrl-C) when convenient")
            return
        self._attempted = True
        self._rebuilding = True
        self._status.gen_alive = False
        log.error("generator dead (no heartbeat %.0fs) — rebuilding backend once "
                  "in a fresh thread; extender covers playback", self._timeout)
        threading.Thread(target=self._rebuild, name="gen-rebuild", daemon=True).start()

    def _rebuild(self) -> None:
        try:
            self.worker.stop()
            self.worker = self._factory()
            self._status.gen_alive = True
            log.info("backend rebuilt; generation resumed")
        except Exception:
            log.exception("backend rebuild FAILED — extender keeps playing until Ctrl-C")
        finally:
            self._rebuilding = False


class RealBackend:  # pragma: no cover - exercised only with the real model
    """Adapter for the real Magenta RealTime backend (SPEC §7 reference

    surface). NOTE: per CLAUDE.md Phase 2 this is verified against the
    actually-installed package and adapted before first real use.
    """

    def __init__(self, device: str = "mlx", lazy: bool = False):
        from magenta_rt import system  # the only runtime magenta_rt import

        self._mrt = system.MagentaRT(device=device, lazy=lazy)
        probe = np.asarray(self.embed_style("warm ambient pad, instrumental"),
                           dtype=np.float32).reshape(-1)
        self.embed_dim = len(probe)
        self.sample_rate = int(getattr(self._mrt, "sample_rate", 48000))
        self.channels = 2
        self.chunk_seconds = float(getattr(self._mrt, "chunk_seconds", 2.0))
        version = getattr(__import__("magenta_rt"), "__version__", "unknown")
        self.model_tag = f"magenta-rt-{version}"

    def embed_style(self, text: str) -> np.ndarray:
        return np.asarray(self._mrt.embed_style(text), dtype=np.float32).reshape(-1)

    def generate_chunk(self, state, style, temperature: float, topk: int):
        state, chunk = self._mrt.generate_chunk(
            state=state, style=style, temperature=temperature, topk=topk)
        samples = np.asarray(chunk.samples, dtype=np.float32)
        return state, samples
