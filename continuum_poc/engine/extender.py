"""StallExtender: 30 s history of played audio + simplified texture freeze.

Granular hold per SPEC §6.5: read head drifts at drift_rate× real time
through the last window_s of history, emitting Hann-windowed grains
(grain_ms, 50% overlap, ±jitter_ms start jitter) overlap-added into a
pre-rendered output ring.

Threading: observe() and read_pcm() are called from the audio callback and
are wait-free (preallocated rings, plain int counters). arm()/fill()/disarm()
run on the control thread, which is the sole writer of the output ring.
"""

from __future__ import annotations

import numpy as np

from ..config import ExtenderCfg
from ..constants import BackendSpec


class StallExtender:
    def __init__(self, spec: BackendSpec, cfg: ExtenderCfg, history_s: float, seed: int | None = 0):
        sr = self._sr = spec.sample_rate
        ch = spec.channels
        self._hcap = int(history_s * sr)
        self._hist = np.zeros((self._hcap, ch), dtype=np.float32)
        self._hwrite = 0  # absolute frames observed
        self._win_frames = int(cfg.window_s * sr)
        self._win = np.zeros((self._win_frames, ch), dtype=np.float32)
        self._wlen = 0
        self._grain = max(2, int(cfg.grain_ms / 1000.0 * sr)) & ~1  # even
        self._hop = max(1, int(self._grain * (1.0 - cfg.grain_overlap)))
        self._jit = int(cfg.jitter_ms / 1000.0 * sr)
        self._drift = cfg.drift_rate
        n = self._grain
        self._hann = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / n))).astype(np.float32)[:, None]
        self._gscratch = np.zeros((n, ch), dtype=np.float32)
        self._pre_frames = 4 * sr  # pre-render horizon (SPEC: "pre-render 4 s")
        self._ocap = 8 * sr
        self._oring = np.zeros((self._ocap, ch), dtype=np.float32)
        self._oread = 0
        self._owrite = 0
        self._k = 0  # grain index; grain k starts at output frame k*hop
        self._pos = 0.0  # drifting read head within the window
        self._rng = np.random.default_rng(seed)
        self._armed = False
        self.ready = False

    @property
    def armed(self) -> bool:
        return self._armed

    # -- audio-callback side (wait-free) -------------------------------------
    def observe(self, played: np.ndarray) -> None:
        n = len(played)
        if n == 0:
            return
        i = self._hwrite % self._hcap
        k = min(n, self._hcap - i)
        self._hist[i : i + k] = played[:k]
        if n > k:
            self._hist[: n - k] = played[k:]
        self._hwrite += n

    def read_pcm(self, frames: int, out: np.ndarray) -> int:
        if not self.ready:
            return 0
        r = self._oread
        avail = self._owrite - r
        if avail <= 0 or frames <= 0:
            return 0
        n = min(frames, avail)
        i = r % self._ocap
        k = min(n, self._ocap - i)
        out[:k] = self._oring[i : i + k]
        if n > k:
            out[k:n] = self._oring[: n - k]
        self._oread = r + n
        return n

    # -- control-thread side ---------------------------------------------------
    def arm(self) -> None:
        if self._armed:
            return
        avail = min(self._hwrite, self._hcap)
        need = self._grain + 2 * self._jit + self._hop
        if avail < max(need, self._sr // 2):
            return  # not enough history yet; control retries next tick
        W = min(self._win_frames, avail)
        start = self._hwrite - W
        i = start % self._hcap
        k = min(W, self._hcap - i)
        self._win[:k] = self._hist[i : i + k]
        if W > k:
            self._win[k:W] = self._hist[: W - k]
        self._wlen = W
        # start near the present so the freeze sustains the current character
        self._pos = float(max(0, W - 3 * self._sr))
        self._oring[:] = 0.0
        self._oread = 0
        self._owrite = 0
        self._k = 0
        self._armed = True
        self.fill()
        self.ready = True

    def fill(self) -> None:
        if not self._armed:
            return
        target = self._oread + self._pre_frames
        while self._owrite < target:
            self._render_grain()

    def disarm(self) -> None:
        self._armed = False
        self.ready = False
        self._oread = 0
        self._owrite = 0
        self._k = 0

    # -- granular synthesis -------------------------------------------------------
    def _render_grain(self) -> None:
        gl, hop = self._grain, self._hop
        g0 = self._k * hop
        if self._k == 0:
            self._ozero(0, hop)
        self._ozero(g0 + hop, gl - hop)
        lim = self._wlen - gl - 1
        s = int(self._pos + self._rng.uniform(-self._jit, self._jit))
        s = min(max(s, 0), max(lim, 0))
        np.multiply(self._win[s : s + gl], self._hann, out=self._gscratch)
        self._oadd(g0, self._gscratch)
        self._k += 1
        self._owrite = g0 + hop
        self._pos += hop * self._drift
        wrap = max(lim, 1)
        if self._pos > wrap:
            self._pos = self._pos % wrap

    def _ozero(self, abs_pos: int, n: int) -> None:
        if n <= 0:
            return
        i = abs_pos % self._ocap
        k = min(n, self._ocap - i)
        self._oring[i : i + k] = 0.0
        if n > k:
            self._oring[: n - k] = 0.0

    def _oadd(self, abs_pos: int, data: np.ndarray) -> None:
        n = len(data)
        i = abs_pos % self._ocap
        k = min(n, self._ocap - i)
        self._oring[i : i + k] += data[:k]
        if n > k:
            self._oring[: n - k] += data[k:]
