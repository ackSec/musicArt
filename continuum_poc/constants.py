"""The one constants module (per CLAUDE.md): backend facts live here.

Defaults match SPEC §7. At boot the live backend is probed and a BackendSpec
is built from it; every other module reads sample rate / chunk length /
embedding dim from the spec instance it is handed — never from literals.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackendSpec:
    sample_rate: int = 48000
    channels: int = 2
    chunk_frames: int = 96000  # 2.0 s @ 48 kHz
    embed_dim: int = 768
    model_tag: str = "magenta-rt"

    @property
    def chunk_s(self) -> float:
        return self.chunk_frames / self.sample_rate

    @classmethod
    def from_backend(cls, backend: object) -> "BackendSpec":
        sr = int(backend.sample_rate)
        return cls(
            sample_rate=sr,
            channels=int(backend.channels),
            chunk_frames=int(round(float(backend.chunk_seconds) * sr)),
            embed_dim=int(backend.embed_dim),
            model_tag=str(backend.model_tag),
        )
