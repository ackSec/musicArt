import threading

import numpy as np
import pytest

from continuum_poc.config import BufferCfg
from continuum_poc.constants import BackendSpec
from continuum_poc.engine.buffer import BufferedChunk, ChunkBuffer

# tiny spec for fast tests: 1 kHz "sample rate", 1 s chunks, 40-frame crossfade
SPEC = BackendSpec(sample_rate=1000, channels=2, chunk_frames=1000,
                   embed_dim=4, model_tag="test")
CFG = BufferCfg(target_s=4.0, arm_extender_s=2.0, emergency_s=1.0,
                flush_keep_horizon_s=1.5, recover_s=3.0, history_s=10.0,
                crossfade_ms=40.0)


def chunk(value: float, state=None, emb=None):
    s = np.full((SPEC.chunk_frames, 2), value, dtype=np.float32)
    return BufferedChunk(s, state if state is not None else f"st-{value}",
                         emb if emb is not None else np.full(4, value, np.float32))


def read_all(buf, n):
    out = np.zeros((n, 2), dtype=np.float32)
    got = buf.read_pcm(n, out)
    return out[:got], got


def test_push_read_roundtrip_with_crossfade():
    buf = ChunkBuffer(SPEC, CFG)
    buf.push(chunk(1.0))
    buf.push(chunk(3.0))
    assert buf.depth_s == pytest.approx((2000 - 40) / 1000)
    out, got = read_all(buf, 2000)
    assert got == 1960
    assert np.allclose(out[:960, 0], 1.0)  # untouched body of chunk 1
    xf = out[960:1000, 0]  # equal-power blend 1.0 -> 3.0
    assert xf[0] == pytest.approx(1.0, abs=0.15)
    assert xf[-1] == pytest.approx(3.0, abs=0.25)
    # stays between the endpoints (allowing the +3 dB correlated-signal bump)
    assert xf.min() >= 1.0 - 1e-4
    assert xf.max() <= 3.0 * 1.45
    assert np.allclose(out[1000:, 0], 3.0)


def test_read_pcm_empty_returns_zero():
    buf = ChunkBuffer(SPEC, CFG)
    out = np.zeros((100, 2), dtype=np.float32)
    assert buf.read_pcm(100, out) == 0


def test_push_blocks_at_target_depth_and_aborts_on_stop():
    buf = ChunkBuffer(SPEC, CFG)
    for v in range(5):  # 5th push reaches depth 4.84 >= target 4.0
        assert buf.push(chunk(float(v)))
    assert buf.depth_s >= CFG.target_s
    stop = threading.Event()
    stop.set()
    assert buf.push(chunk(9.0), stop=stop) is False  # returns instead of blocking


def test_wraparound_integrity():
    buf = ChunkBuffer(SPEC, CFG)
    total_written = 0
    total_read = 0
    out = np.zeros((1300, 2), dtype=np.float32)
    for v in range(30):  # far beyond ring capacity -> exercises wrap
        buf.push(chunk(float(v + 1)))
        total_written += 1000 if v == 0 else 960
        got = buf.read_pcm(1300, out)
        total_read += got
        body = out[:got, 0]
        assert np.all(body >= 0.5)  # never reads zeros/garbage
        # equal-power fade of correlated signals can overshoot to ~1.414x
        assert np.all(body <= (v + 2) * 1.5)
    assert total_read <= total_written


def test_flush_to_horizon_returns_correct_state():
    buf = ChunkBuffer(SPEC, CFG)
    for v in range(4):
        buf.push(chunk(float(v), state=f"after-{v}"))
    out = np.zeros((500, 2), dtype=np.float32)
    buf.read_pcm(500, out)  # play head at 500
    rp = buf.flush_to_horizon(CFG.flush_keep_horizon_s)
    # chunk ends: 1000, 1960, 2920, 3880; keep_abs = 500+1500 = 2000 -> cut at 2920
    assert rp is not None
    assert rp.state == "after-2"
    assert buf.depth_s == pytest.approx((2920 - 500) / 1000)
    # pushing after a flush crossfades at the truncated boundary and plays clean
    buf.push(chunk(7.0, state="after-7"))
    out2 = np.zeros((4000, 2), dtype=np.float32)
    got = buf.read_pcm(4000, out2)
    assert got == 2920 - 500 + 960
    assert np.allclose(out2[got - 500 :got, 0], 7.0)


def test_flush_noop_when_shallow():
    buf = ChunkBuffer(SPEC, CFG)
    buf.push(chunk(1.0))
    assert buf.flush_to_horizon(CFG.flush_keep_horizon_s) is None


def test_threshold_event_state_machine():
    buf = ChunkBuffer(SPEC, CFG)
    for v in range(4):
        buf.push(chunk(float(v)))
    assert buf.poll_events() == []
    out = np.zeros((3000, 2), dtype=np.float32)
    buf.read_pcm(2000, out)  # depth ~1.88
    assert buf.poll_events() == ["buffer_low"]
    assert buf.on_low.is_set()
    buf.read_pcm(1000, out)  # depth ~0.88
    assert buf.poll_events() == ["buffer_emergency"]
    assert buf.on_emergency.is_set()
    for v in range(3):
        buf.push(chunk(float(10 + v)))  # refill past recover_s
    assert buf.poll_events() == ["buffer_recovered"]
    assert buf.on_recovered.is_set()
    assert not buf.on_emergency.is_set()
    assert buf.poll_events() == []


def test_low_then_ok_without_emergency():
    buf = ChunkBuffer(SPEC, CFG)
    for v in range(4):
        buf.push(chunk(float(v)))
    out = np.zeros((2200, 2), dtype=np.float32)
    buf.read_pcm(2200, out)
    assert buf.poll_events() == ["buffer_low"]
    buf.push(chunk(9.0))
    buf.push(chunk(9.0))
    assert buf.poll_events() == ["buffer_ok"]
    assert not buf.on_low.is_set()


def test_chunk_records_pruned_after_play():
    buf = ChunkBuffer(SPEC, CFG)
    for v in range(4):
        buf.push(chunk(float(v)))
    out = np.zeros((2500, 2), dtype=np.float32)
    buf.read_pcm(2500, out)
    buf.push(chunk(9.0))  # prune happens on push
    assert all(rec.end_abs > 2500 for rec in buf._chunks)
    assert len(buf._chunks) <= 3
