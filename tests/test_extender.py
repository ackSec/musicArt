import numpy as np

from continuum_poc.config import ExtenderCfg
from continuum_poc.constants import BackendSpec
from continuum_poc.engine.extender import StallExtender

# tiny spec: 1 kHz sample rate -> grain 100 frames, hop 50, jitter 20
SPEC = BackendSpec(sample_rate=1000, channels=2, chunk_frames=1000,
                   embed_dim=4, model_tag="test")
CFG = ExtenderCfg(window_s=4.0, drift_rate=0.85, grain_ms=100.0,
                  grain_overlap=0.5, jitter_ms=20.0,
                  engage_xfade_ms=250.0, recover_xfade_s=1.0)
HISTORY_S = 8.0


def make_history_audio(seconds, sr=1000):
    t = np.arange(int(seconds * sr)) / sr
    sig = (0.5 * np.sin(2 * np.pi * 5.0 * t)).astype(np.float32)
    return np.stack([sig, sig], axis=1)


def fed_extender(seconds=6.0):
    ext = StallExtender(SPEC, CFG, HISTORY_S, seed=42)
    audio = make_history_audio(seconds)
    for i in range(0, len(audio), 100):  # feed in callback-sized blocks
        ext.observe(audio[i : i + 100])
    return ext


def test_not_ready_before_arm():
    ext = fed_extender()
    out = np.zeros((100, 2), dtype=np.float32)
    assert ext.read_pcm(100, out) == 0
    assert not ext.armed


def test_arm_prerenders_and_produces_audio():
    ext = fed_extender()
    ext.arm()
    assert ext.armed and ext.ready
    out = np.zeros((2000, 2), dtype=np.float32)
    got = ext.read_pcm(2000, out)
    assert got == 2000  # 4 s pre-rendered at arm
    src_rms = float(np.sqrt((make_history_audio(6.0)[:, 0] ** 2).mean()))
    out_rms = float(np.sqrt((out[:got, 0] ** 2).mean()))
    assert out_rms > 0.3 * src_rms  # sustains the held texture's energy


def test_long_hold_no_silence():
    ext = fed_extender()
    ext.arm()
    out = np.zeros((500, 2), dtype=np.float32)
    quiet = 0
    for _ in range(40):  # 20 s of output at 1 kHz
        ext.fill()
        got = ext.read_pcm(500, out)
        assert got == 500
        for j in range(0, 500, 50):  # 50 ms windows
            rms = float(np.sqrt((out[j : j + 50, 0] ** 2).mean()))
            if rms < 1e-4:
                quiet += 1
    assert quiet == 0


def test_output_is_not_an_exact_loop():
    ext = fed_extender()
    ext.arm()
    out = np.zeros((4000, 2), dtype=np.float32)
    chunks = []
    for _ in range(3):
        ext.fill()
        got = ext.read_pcm(4000, out)
        chunks.append(out[:got, 0].copy())
    a, b = chunks[0], chunks[2]
    n = min(len(a), len(b))
    # jittered grains: distant segments must not be sample-identical
    assert not np.allclose(a[:n], b[:n], atol=1e-6)


def test_history_wraparound_then_arm():
    ext = StallExtender(SPEC, CFG, HISTORY_S, seed=1)
    audio = make_history_audio(20.0)  # wraps the 8 s history ring twice
    for i in range(0, len(audio), 64):
        ext.observe(audio[i : i + 64])
    ext.arm()
    assert ext.ready
    out = np.zeros((1000, 2), dtype=np.float32)
    assert ext.read_pcm(1000, out) == 1000
    assert float(np.abs(out).max()) > 0.05


def test_arm_with_too_little_history_is_noop():
    ext = StallExtender(SPEC, CFG, HISTORY_S, seed=1)
    ext.observe(make_history_audio(0.1))
    ext.arm()
    assert not ext.armed and not ext.ready


def test_disarm_resets():
    ext = fed_extender()
    ext.arm()
    out = np.zeros((100, 2), dtype=np.float32)
    assert ext.read_pcm(100, out) == 100
    ext.disarm()
    assert not ext.ready
    assert ext.read_pcm(100, out) == 0
