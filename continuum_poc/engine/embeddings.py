"""EmbeddingCache: embeds every configured prompt at startup, caches in

memory and on disk (var/embeddings/<sha256(model_tag|prompt)>.npy).
No embedding call ever runs after startup (SPEC §4).

This module is one of the two allowed magenta_rt import sites, but in
practice it stays backend-agnostic: the embed function is injected.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("continuum.embeddings")

IDLE_ID = "_idle_ambient"
IDLE_PROMPT = "slow warm ambient pads, weightless, gentle pulse, instrumental"
_SUFFIX = ", instrumental"


def _full_prompt(prompt: str) -> str:
    # appended centrally per SPEC §7 (skip if the prompt already says so)
    p = prompt.strip()
    return p if p.lower().endswith("instrumental") else p + _SUFFIX


class EmbeddingCache:
    def __init__(self, model_tag: str, cache_dir: str | Path = "var/embeddings"):
        self._tag = model_tag
        self._dir = Path(cache_dir)
        self._vecs: dict[str, np.ndarray] = {}
        self.dim: int | None = None

    def _path(self, text: str) -> Path:
        h = hashlib.sha256(f"{self._tag}|{text}".encode()).hexdigest()
        return self._dir / f"{h}.npy"

    def build(self, influences, embed_fn) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        items = [(IDLE_ID, IDLE_PROMPT)] + [(i.id, i.prompt) for i in influences]
        t0 = time.monotonic()
        misses = 0
        for id_, prompt in items:
            text = _full_prompt(prompt)
            path = self._path(text)
            if path.exists():
                vec = np.load(path)
            else:
                vec = np.asarray(embed_fn(text), dtype=np.float32).reshape(-1)
                np.save(path, vec)
                misses += 1
            vec = np.asarray(vec, dtype=np.float32).reshape(-1)
            if self.dim is None:
                self.dim = len(vec)
            elif len(vec) != self.dim:
                raise RuntimeError(
                    f"embedding dim mismatch for '{id_}': {len(vec)} != {self.dim}"
                )
            self._vecs[id_] = vec
        log.info(
            "embedding cache ready: %d prompts (%d embedded, %d from disk) dim=%d in %.1fs",
            len(items), misses, len(items) - misses, self.dim, time.monotonic() - t0,
        )

    def get(self, id: str) -> np.ndarray:
        vec = self._vecs.get(id)
        if vec is None:
            log.error("embedding cache miss for '%s' — substituting idle embedding", id)
            return self.idle_embedding
        return vec

    @property
    def idle_embedding(self) -> np.ndarray:
        return self._vecs[IDLE_ID]
