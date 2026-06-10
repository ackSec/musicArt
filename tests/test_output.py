import numpy as np
import pytest

from continuum_poc.config import AudioCfg, BufferCfg, ExtenderCfg
from continuum_poc.constants import BackendSpec
from continuum_poc.engine.buffer import BufferedChunk, ChunkBuffer
from continuum_poc.engine.extender import StallExtender
from continuum_poc.engine.output import SRC_EXT, SRC_RING, AudioOutput
from continuum_poc.status import Status

SPEC = BackendSpec(sample_rate=1000, channels=2, chunk_frames=1000,
                   embed_dim=4, model_tag="test")
BCFG = BufferCfg(target_s=4.0, arm_extender_s=2.0, emergency_s=1.0,
                 flush_keep_horizon_s=1.5, recover_s=3.0, history_s=10.0,
                 crossfade_ms=40.0)
ECFG = ExtenderCfg(window_s=4.0, drift_rate=0.85, grain_ms=100.0,
                   grain_overlap=0.5, jitter_ms=20.0,
                   engage_xfade_ms=250.0, recover_xfade_s=1.0)
ACFG = AudioCfg(blocksize=100, master_gain_db=-3.0, clip_threshold=0.89,
                start_buffer_s=2.0, shutdown_fade_s=0.5)
GAIN = 10 ** (-3.0 / 20.0)


def make_stack():
    buf = ChunkBuffer(SPEC, BCFG)
    ext = StallExtender(SPEC, ECFG, BCFG.history_s, seed=3)
    out = AudioOutput(SPEC, ACFG, buf, ext, Status())
    return buf, ext, out


def push_value(buf, value, n=1):
    for _ in range(n):
        s = np.full((SPEC.chunk_frames, 2), value, dtype=np.float32)
        buf.push(BufferedChunk(s, None, None))


def render(out, blocks):
    res = np.zeros((blocks * 100, 2), dtype=np.float32)
    for i in range(blocks):
        out.render(res[i * 100 : (i + 1) * 100])
    return res


def test_render_applies_master_gain():
    buf, ext, out = make_stack()
    push_value(buf, 0.5, n=2)
    res = render(out, 5)
    assert res[:500, 0] == pytest.approx(0.5 * GAIN, abs=1e-5)


def test_clip_guard_engages():
    buf, ext, out = make_stack()
    push_value(buf, 2.0, n=2)
    res = render(out, 3)
    assert float(np.abs(res).max()) <= 0.89 + 1e-6
    assert out.clip_engaged > 0


def test_underrun_zero_fill_counts():
    buf, ext, out = make_stack()
    push_value(buf, 0.5, n=1)
    render(out, 12)  # ring holds 1000 frames; the last 2 blocks are shortfall
    assert out.underruns > 0


def test_render_feeds_extender_history():
    buf, ext, out = make_stack()
    push_value(buf, 0.5, n=3)
    render(out, 10)
    ext.arm()
    assert ext.armed and ext.ready  # only possible if history was observed


def test_emergency_switch_to_extender_and_recover():
    buf, ext, out = make_stack()
    push_value(buf, 0.5, n=4)
    render(out, 25)  # play 2.5 s -> history fed; depth now ~1.38
    ext.arm()
    out.request_source(SRC_EXT, ECFG.engage_xfade_ms / 1000.0)
    res = render(out, 10)  # 250-frame fade then pure extender
    assert not np.allclose(res[500:], 0.0)  # no silence through the switch
    assert out.settled_on(SRC_EXT)
    read_before = buf._read
    render(out, 5)
    assert buf._read == read_before  # ring read head frozen on extender
    # generator "catches up": refill, then recover with 1 s fade
    push_value(buf, 0.5, n=3)
    out.request_source(SRC_RING, ECFG.recover_xfade_s)
    res2 = render(out, 15)  # 1000-frame fade + settle
    assert out.settled_on(SRC_RING)
    assert not np.allclose(res2, 0.0)
    assert float(np.abs(res2[-300:, 0]).mean()) > 0.1  # back on the ring, audible


def test_switch_waits_until_extender_ready():
    buf, ext, out = make_stack()
    push_value(buf, 0.5, n=2)
    out.request_source(SRC_EXT, 0.25)  # extender NOT armed
    render(out, 3)
    assert out.settled_on(SRC_EXT) is False  # pending, not switched
    assert out._cur == SRC_RING
    ext_armed_later = render(out, 2)  # still fine on ring
    assert not np.allclose(ext_armed_later, 0.0)


def test_shutdown_fade_reaches_silence():
    buf, ext, out = make_stack()
    push_value(buf, 0.5, n=4)
    out.begin_shutdown_fade(ACFG.shutdown_fade_s)  # 500 frames
    res = render(out, 8)
    assert out.shutdown_finished
    assert np.allclose(res[600:], 0.0)
    assert float(np.abs(res[:100]).max()) > 0.1  # started loud, faded to zero


def test_source_name_reporting():
    buf, ext, out = make_stack()
    assert out.source_name == "buffer"
    push_value(buf, 0.5, n=4)
    render(out, 25)
    ext.arm()
    out.request_source(SRC_EXT, 0.25)
    render(out, 1)
    assert out.source_name == "extender"
