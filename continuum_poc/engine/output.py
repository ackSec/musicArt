"""AudioOutput: sounddevice stream + the render path the callback runs.

Callback discipline (SPEC §4): no locks, no allocation, no logging. All
scratch buffers and fade envelopes are preallocated outside the callback;
cross-thread signalling uses plain ints/attribute stores (GIL-atomic).
Source switching (buffer <-> extender) is REQUESTED by the control thread
via request_source(); the callback executes the equal-power fade.

render() is separated from the sounddevice callback so tests and
tests/record_check.py can drive the identical code path without a device.
"""

from __future__ import annotations

import numpy as np
import sounddevice as sd

from ..config import AudioCfg
from ..constants import BackendSpec

SRC_RING = 0
SRC_EXT = 1
_NAMES = {SRC_RING: "buffer", SRC_EXT: "extender"}


class AudioOutput:
    def __init__(self, spec: BackendSpec, cfg: AudioCfg, buffer, extender, status):
        self._sr = spec.sample_rate
        self._ch = spec.channels
        self._bs = cfg.blocksize
        self._gain = float(10.0 ** (cfg.master_gain_db / 20.0))
        self._clip = float(cfg.clip_threshold)
        self._buffer = buffer
        self._ext = extender
        self._status = status
        bs = self._bs
        self._a = np.zeros((bs, self._ch), dtype=np.float32)
        self._b = np.zeros((bs, self._ch), dtype=np.float32)
        self._absbuf = np.zeros((bs, self._ch), dtype=np.float32)
        self._cur = SRC_RING
        self._pending: tuple | None = None  # (to_src, env_in, env_out)
        self._fade_to = SRC_RING
        self._fade_pos = -1
        self._fade_env_in: np.ndarray | None = None
        self._fade_env_out: np.ndarray | None = None
        self._shut_env: np.ndarray | None = None
        self._shut_pos = -1
        self.shutdown_finished = False
        self.underruns = 0
        self.clip_engaged = 0
        self.cb_errors = 0
        self._stream: sd.OutputStream | None = None

    # -- control-thread API ------------------------------------------------------
    def request_source(self, to_src: int, xfade_s: float) -> None:
        n = max(1, int(xfade_s * self._sr))
        th = np.linspace(0.0, np.pi / 2.0, n, endpoint=False)
        self._pending = (to_src, np.sin(th).astype(np.float32), np.cos(th).astype(np.float32))

    def begin_shutdown_fade(self, fade_s: float) -> None:
        n = max(1, int(fade_s * self._sr))
        env = np.cos(np.linspace(0.0, np.pi / 2.0, n, endpoint=False)) ** 2
        self._shut_env = env.astype(np.float32)
        self._shut_pos = 0

    @property
    def source_name(self) -> str:
        if self._fade_pos >= 0:
            return _NAMES[SRC_EXT]  # a fade always involves the extender
        return _NAMES[self._cur]

    def settled_on(self, src: int) -> bool:
        return self._cur == src and self._fade_pos < 0 and self._pending is None

    # -- stream lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=self._sr,
            channels=self._ch,
            blocksize=self._bs,
            dtype="float32",
            callback=self._cb,
        )
        self._stream.start()

    def stream_alive(self) -> bool:
        return self._stream is not None and self._stream.active

    def reopen(self) -> None:
        try:
            if self._stream is not None:
                self._stream.close()
        except Exception:
            pass
        self._stream = None
        self.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    # -- the audio callback ----------------------------------------------------------
    def _cb(self, outdata, frames, time_info, status) -> None:
        if status:
            self.cb_errors += 1
        try:
            self.render(outdata)
        except Exception:
            outdata.fill(0)
            self.cb_errors += 1

    def _read_src(self, src: int, out: np.ndarray) -> int:
        if src == SRC_RING:
            return self._buffer.read_pcm(len(out), out)
        return self._ext.read_pcm(len(out), out)

    def render(self, out: np.ndarray) -> None:
        bs = len(out)
        a = self._a[:bs]
        b = self._b[:bs]
        p = self._pending
        if p is not None and self._fade_pos < 0:
            to, ei, eo = p
            if to == self._cur:
                self._pending = None
            elif to == SRC_RING or self._ext.ready:
                self._fade_to = to
                self._fade_env_in = ei
                self._fade_env_out = eo
                self._fade_pos = 0
                self._pending = None
            # else: keep pending until the extender is ready
        pure_ring = False
        if self._fade_pos >= 0:
            n_from = self._read_src(self._cur, a)
            n_to = self._read_src(self._fade_to, b)
            if n_from < bs:
                a[n_from:] = 0.0
            if n_to < bs:
                b[n_to:] = 0.0
            pos = self._fade_pos
            env_len = len(self._fade_env_in)
            n = min(bs, env_len - pos)
            if n > 0:
                a[:n] *= self._fade_env_out[pos : pos + n, None]
                b[:n] *= self._fade_env_in[pos : pos + n, None]
                a[:n] += b[:n]
            if n < bs:
                a[n:] = b[n:]
            self._fade_pos = pos + bs
            if self._fade_pos >= env_len:
                self._cur = self._fade_to
                self._fade_pos = -1
        else:
            n = self._read_src(self._cur, a)
            if n < bs:
                if self._cur == SRC_RING and self._ext.ready:
                    m = self._ext.read_pcm(bs - n, b)
                    a[n : n + m] = b[:m]
                    n += m
                if n < bs:
                    a[n:] = 0.0
                    self.underruns += 1
            pure_ring = self._cur == SRC_RING
        if pure_ring:
            self._ext.observe(a)
        np.multiply(a, self._gain, out=a)
        if self._shut_pos >= 0:
            pos = self._shut_pos
            env = self._shut_env
            n = max(0, min(bs, len(env) - pos))
            if n > 0:
                a[:n] *= env[pos : pos + n, None]
            if n < bs:
                a[n:] = 0.0
            self._shut_pos = pos + bs
            if self._shut_pos >= len(env):
                self.shutdown_finished = True
        np.abs(a, out=self._absbuf[:bs])
        if bs and float(self._absbuf[:bs].max()) > self._clip:
            self.clip_engaged += 1
            np.clip(a, -self._clip, self._clip, out=a)
        out[:] = a
