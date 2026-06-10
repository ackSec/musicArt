"""Scripted gaplessness check (SPEC §14.1): taps the PCM ring pre-output by

driving the real AudioOutput.render() path (no audio device needed) for N
minutes while toggling influences, then asserts no interval < -70 dBFS for
> 10 ms.

Usage (from the repo root, venv active):
    python tests/record_check.py                 # full 10 min check
    python tests/record_check.py --seconds 90    # shorter smoke run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from continuum_poc.config import load_engine_config, load_influences  # noqa: E402
from continuum_poc.main import System, setup_logging  # noqa: E402
from fake_backend import FakeBackend  # noqa: E402

TOGGLE_SCRIPT = ["serene", "thunderstorm", "techno", "jellyfish", "serene",
                 "space", "piano", "thunderstorm", "lofi", "techno"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--toggle-every", type=float, default=20.0)
    ap.add_argument("--fake-rtf", type=float, default=2.0)
    args = ap.parse_args()

    setup_logging("var/record_check.log")
    engine_cfg = load_engine_config(REPO / "config" / "engine.yaml")
    influences_cfg = load_influences(REPO / "config" / "influences.yaml")
    system = System(engine_cfg, influences_cfg, FakeBackend(simulate_rtf=args.fake_rtf))
    sr = system.spec.sample_rate
    bs = engine_cfg.audio.blocksize

    system.start_engine()
    if not system.wait_for_buffer(engine_cfg.audio.start_buffer_s):
        print("FAIL: start buffer never filled")
        return 1
    system.headless = True  # render() driven below; keep the device watchdog off
    system.status.audio_started = True

    n_blocks = int(args.seconds * sr / bs)
    tape = np.zeros((n_blocks * bs, 2), dtype=np.float32)
    block = np.zeros((bs, 2), dtype=np.float32)
    block_dur = bs / sr
    t0 = time.perf_counter()
    next_toggle = args.toggle_every
    toggle_i = 0
    print(f"record_check: {args.seconds:.0f}s tap, toggle every {args.toggle_every:.0f}s")
    for i in range(n_blocks):
        system.output.render(block)
        tape[i * bs : (i + 1) * bs] = block
        now = time.perf_counter() - t0
        if args.toggle_every and now >= next_toggle:
            tid = TOGGLE_SCRIPT[toggle_i % len(TOGGLE_SCRIPT)]
            cur = system.steering.user_target(tid)
            system.steering.set_target(tid, 0.0 if cur and cur > 0 else 1.0)
            toggle_i += 1
            next_toggle += args.toggle_every
        target = t0 + (i + 1) * block_dur  # real-time pacing
        lag = target - time.perf_counter()
        if lag > 0:
            time.sleep(lag)

    # analysis: RMS over 10 ms windows, 5 ms hop
    win = int(0.010 * sr)
    hop = win // 2
    mono = tape.mean(axis=1)
    n_win = (len(mono) - win) // hop
    worst = 0.0
    quiet = 0
    for k in range(n_win):
        seg = mono[k * hop : k * hop + win]
        db = 20 * np.log10(float(np.sqrt((seg ** 2).mean())) + 1e-12)
        worst = min(worst, db) if k else db
        if db < -70.0:
            quiet += 1
    st = system.status
    print(f"record_check: worst 10ms window {worst:.1f} dBFS | windows<-70dB: {quiet} | "
          f"underruns={st.underruns} clips={st.clip_engaged} flushes={st.flushes} "
          f"source={st.source}")
    system.stop_event.set()
    system.supervisor.worker.stop()
    system.supervisor.worker.join(3.0)
    if quiet > 0 or st.underruns > 0:
        print("FAIL: audible gap or underrun detected")
        return 1
    print("PASS: no interval below -70 dBFS, zero underruns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
