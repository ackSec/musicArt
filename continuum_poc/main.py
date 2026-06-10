"""Boot, wiring, control loop, Ctrl-C shutdown.

build_system() is shared by the CLI and tests/record_check.py so both run
the identical engine path (threads, buffer, flush, extender).
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import logging.handlers
import sys
import threading
import time
from pathlib import Path

from .config import load_engine_config, load_influences
from .constants import BackendSpec
from .engine.buffer import ChunkBuffer
from .engine.embeddings import EmbeddingCache
from .engine.extender import StallExtender
from .engine.generator import GeneratorSupervisor, GeneratorWorker
from .engine.output import SRC_EXT, SRC_RING, AudioOutput
from .engine.steering import SteeringEngine
from .status import Status

log = logging.getLogger("continuum.main")


def setup_logging(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = logging.handlers.RotatingFileHandler(path, maxBytes=10 * 1024 * 1024, backupCount=3)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(ch)


def _load_fake_backend_cls():
    for base in (Path(__file__).resolve().parents[1], Path.cwd()):
        p = base / "tests" / "fake_backend.py"
        if p.exists():
            spec = importlib.util.spec_from_file_location("fake_backend", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.FakeBackend
    raise SystemExit("--fake-backend requires the repo checkout (tests/fake_backend.py not found)")


class System:
    """All wired components; lifecycle helpers shared by CLI and scripts."""

    def __init__(self, engine_cfg, influences_cfg, backend, backend_factory=None):
        self.engine_cfg = engine_cfg
        self.influences_cfg = influences_cfg
        self.backend = backend
        self._backend_factory = backend_factory or (lambda: type(backend)())
        self.spec = BackendSpec.from_backend(backend)
        self.status = Status()
        self.stop_event = threading.Event()
        self.headless = False  # True when render() is driven externally (record_check)
        self.cache = EmbeddingCache(self.spec.model_tag)
        t0 = time.monotonic()
        self.cache.build(influences_cfg.influences, backend.embed_style)
        log.info("startup phase: embeddings ready in %.1fs (dim=%d)",
                 time.monotonic() - t0, self.cache.dim)
        self._log_embedding_geometry(engine_cfg, influences_cfg)
        self.steering = SteeringEngine(influences_cfg, self.cache, engine_cfg)
        self.buffer = ChunkBuffer(self.spec, engine_cfg.buffer)
        self.extender = StallExtender(self.spec, engine_cfg.extender,
                                      engine_cfg.buffer.history_s)
        self.output = AudioOutput(self.spec, engine_cfg.audio, self.buffer,
                                  self.extender, self.status)
        self.worker = GeneratorWorker(backend, self.steering, self.buffer,
                                      self.status, engine_cfg, self.spec)
        self.supervisor = GeneratorSupervisor(
            self._gen_factory, self.worker, self.status,
            engine_cfg.gen.heartbeat_timeout_s)
        self._control_thread: threading.Thread | None = None

    def _log_embedding_geometry(self, engine_cfg, influences_cfg) -> None:
        import numpy as np

        vecs = [self.cache.get(i.id) for i in influences_cfg.influences]
        if len(vecs) < 2:
            return
        d = [float(np.linalg.norm(a - b)) for i, a in enumerate(vecs) for b in vecs[i + 1:]]
        med = float(np.median(d))
        chunks = med / engine_cfg.max_embedding_delta
        log.info("embedding geometry: median inter-style distance %.2f -> full swap "
                 "~%.1f chunks (~%.0fs) at max_embedding_delta=%.2f",
                 med, chunks, chunks * self.spec.chunk_s, engine_cfg.max_embedding_delta)
        if chunks > 10:
            log.warning("morphs will take >%.0fs — consider raising max_embedding_delta "
                        "in config/engine.yaml toward ~%.1f", chunks * self.spec.chunk_s, med / 5)

    def _gen_factory(self) -> GeneratorWorker:
        # one rebuild attempt: fresh backend instance, fresh worker (SPEC §6.5)
        backend = self._backend_factory()
        w = GeneratorWorker(backend, self.steering, self.buffer, self.status,
                            self.engine_cfg, self.spec)
        w.start()
        return w

    # -- lifecycle -----------------------------------------------------------
    def start_engine(self) -> None:
        self.worker.start()
        self._control_thread = threading.Thread(
            target=self._control_loop, name="control", daemon=True)
        self._control_thread.start()

    def wait_for_buffer(self, depth_s: float, timeout_s: float = 120.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.buffer.depth_s >= depth_s:
                return True
            if not self.worker.alive and not self.status.gen_alive:
                return False
            time.sleep(0.1)
        return False

    def start_audio(self) -> None:
        self.output.start()
        self.status.audio_started = True
        log.info("startup phase: audio stream open (%.1fs buffered)", self.buffer.depth_s)

    def shutdown(self) -> None:
        log.info("shutdown: fading out %.1fs", self.engine_cfg.audio.shutdown_fade_s)
        if self.status.audio_started and self.output.stream_alive():
            self.output.begin_shutdown_fade(self.engine_cfg.audio.shutdown_fade_s)
            deadline = time.monotonic() + self.engine_cfg.audio.shutdown_fade_s + 0.5
            while not self.output.shutdown_finished and time.monotonic() < deadline:
                time.sleep(0.02)
        self.output.stop()
        self.stop_event.set()
        self.supervisor.worker.stop()
        self.supervisor.worker.join(3.0)
        if self._control_thread is not None:
            self._control_thread.join(2.0)
        logging.shutdown()

    # -- 50 Hz control loop: springs, thresholds, extender fill, supervision ----
    def _control_loop(self) -> None:
        cfg = self.engine_cfg
        period = 1.0 / cfg.control.tick_hz
        last = time.monotonic()
        last_slow = 0.0
        while not self.stop_event.is_set():
            now = time.monotonic()
            dt = min(now - last, 0.1)
            last = now
            self.steering.tick(dt)
            self.status.buffer_s = self.buffer.depth_s
            if self.status.audio_started:
                for ev in self.buffer.poll_events():
                    log.warning("%s (depth=%.2fs)", ev, self.buffer.depth_s)
                    if ev == "buffer_low":
                        self.extender.arm()
                    elif ev == "buffer_emergency":
                        self.output.request_source(
                            SRC_EXT, cfg.extender.engage_xfade_ms / 1000.0)
                    elif ev in ("buffer_recovered", "buffer_ok"):
                        self.output.request_source(SRC_RING, cfg.extender.recover_xfade_s)
                if self.buffer.on_low.is_set() and not self.extender.armed:
                    self.extender.arm()  # retry until enough history
                if self.extender.armed:
                    self.extender.fill()
                    if (not self.buffer.on_low.is_set()
                            and self.output.settled_on(SRC_RING)):
                        self.extender.disarm()
                        log.info("extender disarmed (buffer healthy)")
                self.status.source = self.output.source_name
                self.status.underruns = self.output.underruns
                self.status.clip_engaged = self.output.clip_engaged
            if now - last_slow >= 1.0:  # ~1 Hz: supervision + device watchdog
                last_slow = now
                self.supervisor.check()
                if (self.status.audio_started and not self.headless
                        and not self.output.stream_alive()):
                    log.error("audio stream died (device change?) — reopening on default device")
                    try:
                        self.output.reopen()
                    except Exception:
                        log.exception("stream reopen failed; retrying in 1s")
            time.sleep(period)


def cli() -> None:
    ap = argparse.ArgumentParser(prog="continuum-poc")
    ap.add_argument("--fake-backend", action="store_true",
                    help="run the full app against tests/fake_backend.py (no model)")
    ap.add_argument("--check", action="store_true",
                    help="validate config + embed all prompts, then exit (no audio)")
    ap.add_argument("--debug", action="store_true", help="enable /debug endpoints")
    ap.add_argument("--fake-rtf", type=float, default=2.0,
                    help="simulated real-time factor for the fake backend")
    ap.add_argument("--model-size", default="mrt2_base",
                    choices=["mrt2_base", "mrt2_small"],
                    help="real-backend model variant (Phase-2 verified)")
    ap.add_argument("--engine-config", default="config/engine.yaml")
    ap.add_argument("--influences-config", default="config/influences.yaml")
    args = ap.parse_args()

    try:
        engine_cfg = load_engine_config(args.engine_config)
        influences_cfg = load_influences(args.influences_config)
    except Exception as e:
        print(f"CONFIG ERROR:\n{e}", file=sys.stderr)
        raise SystemExit(2)

    setup_logging(engine_cfg.log.path)
    log.info("startup phase: config OK (%d influences)", len(influences_cfg.influences))

    if args.fake_backend:
        FakeBackend = _load_fake_backend_cls()
        backend = FakeBackend(simulate_rtf=args.fake_rtf)
        backend_factory = lambda: FakeBackend(simulate_rtf=args.fake_rtf)  # noqa: E731
        log.info("startup phase: FAKE backend (sine mixture, rtf~%.1f)", args.fake_rtf)
    else:
        from .engine.generator import RealBackend
        log.info("startup phase: loading Magenta RT '%s' (30-60s expected)...",
                 args.model_size)
        backend = RealBackend(size=args.model_size)
        backend_factory = lambda: RealBackend(size=args.model_size)  # noqa: E731

    system = System(engine_cfg, influences_cfg, backend, backend_factory)

    if args.check:
        print(f"OK: config valid, {len(influences_cfg.influences)} influences + idle "
              f"embedded (dim={system.cache.dim}, backend={system.spec.model_tag})")
        raise SystemExit(0)

    try:
        system.start_engine()
        log.info("startup phase: buffering to %.0fs before opening audio...",
                 engine_cfg.audio.start_buffer_s)
        if not system.wait_for_buffer(engine_cfg.audio.start_buffer_s):
            log.error("generator failed to fill the start buffer — aborting")
            raise SystemExit(1)
        system.start_audio()
    except KeyboardInterrupt:
        system.shutdown()
        raise SystemExit(0)

    from .server.app import build_app
    import uvicorn

    app = build_app(system, influences_cfg, debug=args.debug or args.fake_backend)
    url = f"http://localhost:{engine_cfg.server.port}"
    log.info("startup phase: UI ready at %s", url)
    print(f"\n  ▶ Continuum running — open {url}  (Ctrl-C to stop)\n", flush=True)
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=engine_cfg.server.port, log_level="warning"))
    try:
        server.run()  # returns on SIGINT
    finally:
        system.shutdown()
        print("stopped cleanly.")


if __name__ == "__main__":
    cli()
