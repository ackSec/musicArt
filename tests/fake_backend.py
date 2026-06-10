"""Deterministic fake backend: sine-mixture chunks derived from the style

vector. Same surface as the real backend adapter, so the whole app (threads,
buffer, flush, extender) runs unchanged with `continuum-poc --fake-backend`,
and steering tests can assert audible-change timing.

Audibility mapping: the style vector is projected onto fixed random
directions to pick 4 partial frequencies (log-spaced ~78-622 Hz) and their
amplitudes. As the blended embedding morphs, pitch/timbre glide with it.
State carries the running phase of each partial -> chunks are
phase-continuous and any stored state can be resumed (immutable tuple).

Embeddings are unit vectors scaled to 0.35 so typical pairwise distance is
~0.5: with max_embedding_delta=0.10 per 2 s chunk a full single-influence
swap completes in ~5 chunks ~= 10 s, matching SPEC §6.3.
"""

from __future__ import annotations

import hashlib
import time
from typing import NamedTuple

import numpy as np

_EMBED_SCALE = 0.35
_N_PARTIALS = 4


class FakeState(NamedTuple):
    phases: tuple  # per-partial phase (radians) at the start of the next chunk
    n: int  # chunks generated so far


class FakeBackend:
    sample_rate = 48000
    channels = 2
    chunk_seconds = 2.0
    embed_dim = 64
    model_tag = "fake-sine-v1"

    def __init__(self, simulate_rtf: float | None = None, seed: int = 7):
        self.simulate_rtf = simulate_rtf
        rng = np.random.default_rng(seed)
        self._P = rng.standard_normal((_N_PARTIALS, self.embed_dim)).astype(np.float32)
        self._A = rng.standard_normal((_N_PARTIALS, self.embed_dim)).astype(np.float32)
        self.chunk_frames = int(self.chunk_seconds * self.sample_rate)
        self._t = (np.arange(self.chunk_frames) / self.sample_rate).astype(np.float64)

    def embed_style(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        v = rng.standard_normal(self.embed_dim)
        v *= _EMBED_SCALE / np.linalg.norm(v)
        return v.astype(np.float32)

    def partials(self, style: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(freqs_hz, amps) for a style vector — exposed for tests."""
        style = np.asarray(style, dtype=np.float32)
        f = 220.0 * 2.0 ** (1.5 * np.tanh((self._P @ style) / _EMBED_SCALE))
        a_raw = (self._A @ style) / _EMBED_SCALE
        ex = np.exp(a_raw - a_raw.max())
        amps = 0.04 + 0.18 * (ex / ex.sum())
        return f, amps

    def generate_chunk(self, state: FakeState | None, style: np.ndarray,
                       temperature: float = 1.1, topk: int = 40):
        phases = np.zeros(_N_PARTIALS) if state is None else np.asarray(state.phases)
        n = 0 if state is None else state.n
        f, amps = self.partials(style)
        ph = phases[:, None] + 2.0 * np.pi * f[:, None] * self._t[None, :]
        left = (amps[:, None] * np.sin(ph)).sum(axis=0)
        right = (amps[:, None] * np.sin(ph + 0.3)).sum(axis=0)  # slight stereo width
        samples = np.stack([left, right], axis=1).astype(np.float32)
        new_phases = (phases + 2.0 * np.pi * f * self.chunk_seconds) % (2.0 * np.pi)
        if self.simulate_rtf:
            time.sleep(self.chunk_seconds / self.simulate_rtf)
        return FakeState(tuple(new_phases), n + 1), samples
