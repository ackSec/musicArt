import time

import numpy as np
import pytest

from continuum_poc.config import EngineConfig, InfluencesConfig
from continuum_poc.constants import BackendSpec
from continuum_poc.engine.buffer import ChunkBuffer
from continuum_poc.engine.embeddings import EmbeddingCache
from continuum_poc.engine.generator import GeneratorSupervisor, GeneratorWorker
from continuum_poc.engine.steering import SteeringEngine
from continuum_poc.status import Status

from fake_backend import FakeBackend

INFL = InfluencesConfig.model_validate({
    "version": 1,
    "type_coefficients": {"theme": 0.30, "mood": 0.25, "genre": 0.25,
                          "instrumentation": 0.15, "style": 0.05},
    "max_active": 6,
    "influences": [
        {"id": "serene", "label": "Serene", "type": "mood", "prompt": "calm, spacious"},
        {"id": "storm", "label": "Storm", "type": "theme", "prompt": "rolling thunder"},
    ],
})


def make_stack(tmp_path, backend=None, target_s=4.0):
    cfg = EngineConfig.model_validate({
        "buffer": {"target_s": target_s},
        "gen": {"warmup_chunks": 1},
        "flush_min_interval_s": 0.2,
    })
    backend = backend or FakeBackend()
    spec = BackendSpec.from_backend(backend)
    cache = EmbeddingCache(spec.model_tag, cache_dir=tmp_path / "emb")
    cache.build(INFL.influences, backend.embed_style)
    steering = SteeringEngine(INFL, cache, cfg)
    buffer = ChunkBuffer(spec, cfg.buffer)
    status = Status()
    worker = GeneratorWorker(backend, steering, buffer, status, cfg, spec)
    return cfg, steering, buffer, status, worker


def wait_until(pred, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_worker_fills_buffer_to_target(tmp_path):
    cfg, steering, buffer, status, worker = make_stack(tmp_path)
    worker.start()
    try:
        assert wait_until(lambda: buffer.depth_s >= cfg.buffer.target_s - 0.1)
        assert status.rtf > 1.0  # fake backend generates faster than real time
    finally:
        worker.stop()
        worker.join(3.0)
    assert not worker.alive


def test_user_event_triggers_flush(tmp_path):
    cfg, steering, buffer, status, worker = make_stack(tmp_path)
    worker.start()
    try:
        assert wait_until(lambda: buffer.depth_s >= cfg.buffer.target_s - 0.1)
        steering.set_target("storm", 1.0)  # user event
        # the flush fires (truncation depth itself is covered in test_buffer)
        assert wait_until(lambda: worker.flush_count == 1, timeout=5.0)
        # and the buffer is back at target afterwards
        assert wait_until(lambda: buffer.depth_s >= cfg.buffer.target_s - 0.1)
    finally:
        worker.stop()
        worker.join(3.0)


def test_flushes_coalesce(tmp_path):
    cfg, steering, buffer, status, worker = make_stack(tmp_path)
    worker.start()
    try:
        assert wait_until(lambda: buffer.depth_s >= cfg.buffer.target_s - 0.1)
        for w in (1.0, 0.5, 0.8, 0.3):  # click burst, well inside min interval
            steering.set_target("storm", w)
        time.sleep(0.1)
        assert wait_until(lambda: worker.flush_count >= 1, timeout=5.0)
        time.sleep(0.3)
        assert worker.flush_count <= 2  # not one flush per event
    finally:
        worker.stop()
        worker.join(3.0)


def test_stall_hook_pauses_generation(tmp_path):
    cfg, steering, buffer, status, worker = make_stack(tmp_path)
    worker.start()
    try:
        assert wait_until(lambda: buffer.depth_s >= cfg.buffer.target_s - 0.1)
        worker.request_stall(0.6)
        hb_during = None
        time.sleep(0.3)
        hb_during = worker.heartbeat
        assert time.monotonic() - hb_during < 0.2  # heartbeat stays fresh while stalled
    finally:
        worker.stop()
        worker.join(3.0)


class DyingBackend(FakeBackend):
    """Raises an engine error after a few chunks (forces the rebuild path)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = 0

    def generate_chunk(self, state, style, temperature=1.1, topk=40):
        self.calls += 1
        if self.calls > 3:
            raise RuntimeError("engine exploded")
        return super().generate_chunk(state, style, temperature, topk)


def test_supervisor_rebuilds_once(tmp_path):
    cfg, steering, buffer, status, worker = make_stack(
        tmp_path, backend=DyingBackend(), target_s=8.0)
    spec = BackendSpec.from_backend(FakeBackend())

    def factory():
        w = GeneratorWorker(FakeBackend(), steering, buffer, status, cfg, spec)
        w.start()
        return w

    sup = GeneratorSupervisor(factory, worker, status, timeout_s=15.0)
    worker.start()
    try:
        assert wait_until(lambda: not worker.alive, timeout=10.0)  # dies after 3 chunks
        assert status.gen_alive is False
        sup.check()
        assert wait_until(lambda: status.gen_alive, timeout=5.0)
        assert sup.worker is not worker
        depth0 = buffer.depth_s
        assert wait_until(lambda: buffer.depth_s > depth0 or
                          buffer.depth_s >= cfg.buffer.target_s - 0.1)
    finally:
        sup.worker.stop()
        sup.worker.join(3.0)


def test_embedding_cache_disk_roundtrip(tmp_path):
    backend = FakeBackend()
    cache1 = EmbeddingCache("tag-x", cache_dir=tmp_path / "emb")
    cache1.build(INFL.influences, backend.embed_style)
    calls = []

    def counting_embed(text):
        calls.append(text)
        return backend.embed_style(text)

    cache2 = EmbeddingCache("tag-x", cache_dir=tmp_path / "emb")
    cache2.build(INFL.influences, counting_embed)
    assert calls == []  # everything served from disk
    assert np.allclose(cache1.get("serene"), cache2.get("serene"))
    # unknown id falls back to idle, never crashes
    assert np.allclose(cache2.get("nope"), cache2.idle_embedding)
