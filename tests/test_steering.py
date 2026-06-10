import numpy as np
import pytest

from continuum_poc.config import EngineConfig, InfluencesConfig
from continuum_poc.engine.steering import SteeringEngine

D = 8
TICK = 0.02  # 50 Hz


class StubCache:
    """Orthogonal unit embeddings so blend contributions are separable."""

    def __init__(self, ids):
        self._vecs = {}
        for k, id_ in enumerate(ids):
            v = np.zeros(D, dtype=np.float32)
            v[k % D] = 1.0
            self._vecs[id_] = v
        self.idle_embedding = np.full(D, 0.1, dtype=np.float32)

    def get(self, id_):
        return self._vecs[id_]


def make_engine(**engine_over):
    infl = InfluencesConfig.model_validate({
        "version": 1,
        "type_coefficients": {"theme": 0.30, "mood": 0.25, "genre": 0.25,
                              "instrumentation": 0.15, "style": 0.05},
        "max_active": 6,
        "influences": [
            {"id": "t1", "label": "T1", "type": "theme", "prompt": "a"},
            {"id": "t2", "label": "T2", "type": "theme", "prompt": "b", "base_weight": 2.0},
            {"id": "m1", "label": "M1", "type": "mood", "prompt": "c"},
            {"id": "g1", "label": "G1", "type": "genre", "prompt": "d"},
        ],
    })
    cfg = EngineConfig.model_validate(engine_over)
    cache = StubCache([i.id for i in infl.influences])
    return SteeringEngine(infl, cache, cfg), cache


def run_ticks(eng, seconds):
    for _ in range(int(seconds / TICK)):
        eng.tick(TICK)


def test_idle_when_nothing_active():
    eng, cache = make_engine()
    snap = eng.snapshot()
    assert np.allclose(snap.embedding, cache.idle_embedding)


def test_single_influence_blends_to_its_embedding():
    eng, cache = make_engine()
    eng.set_target("t1", 1.0)
    run_ticks(eng, 12.0)
    snap = eng.snapshot()
    assert np.allclose(snap.embedding, cache.get("t1"), atol=1e-3)


def test_spring_timing_critically_damped():
    eng, _ = make_engine()
    eng.set_target("t1", 1.0)  # tau = 5.0 for a full 0->1 step
    ws = []
    for _ in range(int(10.0 / TICK)):
        eng.tick(TICK)
        ws.append(eng.snapshot().weights["t1"])
    w2s = ws[int(2.0 / TICK) - 1]
    assert 0.3 < w2s < 0.65  # clearly audible motion by 2 s
    assert ws[-1] > 0.99  # converged by 10 s
    assert max(ws) <= 1.0 + 1e-6  # no overshoot (critically damped)
    assert all(b >= a - 1e-9 for a, b in zip(ws, ws[1:]))  # monotonic rise


def test_small_retarget_uses_short_tau():
    eng, _ = make_engine()
    eng.set_target("t1", 1.0)
    run_ticks(eng, 12.0)
    eng.set_target("t1", 0.9)  # |u-w|=0.1 -> tau=1.85 s
    run_ticks(eng, 3.0)
    assert abs(eng.snapshot().weights["t1"] - 0.9) < 0.01


def test_within_type_base_weight_normalization():
    eng, cache = make_engine()
    eng.set_target("t1", 1.0)
    eng.set_target("t2", 1.0)
    run_ticks(eng, 15.0)
    e = eng.snapshot().embedding
    # both fully on: t1 share = 1/(1+2) = 1/3, t2 = 2/3 (base_weight 2)
    assert e @ cache.get("t1") == pytest.approx(1 / 3, abs=2e-3)
    assert e @ cache.get("t2") == pytest.approx(2 / 3, abs=2e-3)


def test_type_coefficients_renormalized_over_active_types():
    eng, cache = make_engine()
    eng.set_target("t1", 1.0)
    eng.set_target("m1", 1.0)
    run_ticks(eng, 15.0)
    e = eng.snapshot().embedding
    # theme 0.30, mood 0.25 -> renormalized 0.545 / 0.455; genre absent must not dilute
    assert e @ cache.get("t1") == pytest.approx(0.30 / 0.55, abs=2e-3)
    assert e @ cache.get("m1") == pytest.approx(0.25 / 0.55, abs=2e-3)


def test_fading_out_influence_keeps_contributing():
    eng, cache = make_engine()
    eng.set_target("t1", 1.0)
    run_ticks(eng, 12.0)
    eng.set_target("t1", 0.0)
    eng.set_target("g1", 1.0)
    run_ticks(eng, 2.0)  # mid-ramp
    e = eng.snapshot().embedding
    assert e @ cache.get("t1") > 0.05  # outgoing still audible in the mix
    assert e @ cache.get("g1") > 0.05  # incoming already present


def test_delta_cap_limits_per_chunk_step():
    eng, cache = make_engine(max_embedding_delta=0.10)
    eng.notify_pushed_embedding(cache.idle_embedding)
    eng.set_target("t1", 1.0)
    run_ticks(eng, 12.0)  # springs fully settled; raw blend is far from idle
    prev = cache.idle_embedding.copy()
    steps = 0
    for _ in range(40):
        snap = eng.snapshot()
        d = float(np.linalg.norm(snap.embedding - prev))
        assert d <= 0.10 + 1e-5
        eng.notify_pushed_embedding(snap.embedding)
        prev = snap.embedding
        steps += 1
        if np.allclose(snap.embedding, cache.get("t1"), atol=1e-3):
            break
    dist = float(np.linalg.norm(cache.get("t1") - cache.idle_embedding))
    assert steps <= int(np.ceil(dist / 0.10)) + 2  # converges near the cap rate


def test_user_event_seq_bumps_on_set_target():
    eng, _ = make_engine()
    s0 = eng.snapshot().user_event_seq
    eng.set_target("t1", 1.0)
    assert eng.snapshot().user_event_seq == s0 + 1
    eng.set_target("t1", 0.5)
    assert eng.snapshot().user_event_seq == s0 + 2


def test_weight_clamped_to_spec_range():
    eng, _ = make_engine()
    eng.set_target("t1", 0.01)  # below the 0.1 floor
    assert eng.user_target("t1") == pytest.approx(0.1)
    eng.set_target("t1", 5.0)
    assert eng.user_target("t1") == pytest.approx(1.0)
    eng.set_target("t1", 0.0)
    assert eng.user_target("t1") == 0.0
