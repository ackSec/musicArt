"""FastAPI server: static UI, /ws control socket, /healthz, debug hooks.

The engine is authoritative; audio never depends on a connected UI.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

log = logging.getLogger("continuum.server")

STATIC_DIR = Path(__file__).parent / "static"


def build_app(system, influences_cfg, debug: bool = False) -> FastAPI:
    steering = system.steering
    status = system.status
    server_cfg = system.engine_cfg.server
    catalog = [
        {"id": i.id, "label": i.label, "type": i.type, "color": i.color}
        for i in influences_cfg.influences
    ]
    max_active = influences_cfg.max_active
    clients: set[WebSocket] = set()
    debounce: dict[str, float] = {}
    seq = 0

    def state_payload() -> dict:
        nonlocal seq
        seq += 1
        return {
            "type": "state",
            "active": steering.ui_state(),
            "buffer_s": round(status.buffer_s, 2),
            "rtf": round(status.rtf, 2),
            "source": status.source,
            "seq": seq,
        }

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(broadcast_loop())
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def broadcast_loop() -> None:
        period = 1.0 / server_cfg.broadcast_hz
        while True:
            await asyncio.sleep(period)
            if not clients:
                continue
            msg = json.dumps(state_payload())
            dead = []
            for ws in list(clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                clients.discard(ws)

    app = FastAPI(lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz")
    async def healthz():
        return JSONResponse({
            "status": status.health,
            "buffer_s": round(status.buffer_s, 2),
            "rtf": round(status.rtf, 2),
            "active": steering.active_ids(),
            "source": status.source,
            "uptime_s": round(status.uptime_s, 1),
            "underruns": status.underruns,
            "clip_engaged": status.clip_engaged,
        })

    if debug:
        @app.post("/debug/stall")
        async def debug_stall(s: float = 10.0):
            system.supervisor.worker.request_stall(min(max(s, 0.0), 60.0))
            return {"stalled_s": min(max(s, 0.0), 60.0)}

    async def handle(ws: WebSocket, msg: dict) -> None:
        mtype = msg.get("type")
        if mtype == "hello":
            await ws.send_text(json.dumps({
                "type": "catalog", "influences": catalog, "max_active": max_active,
            }))
            await ws.send_text(json.dumps(state_payload()))
            return
        mid = msg.get("id")
        if mid is None or steering.user_target(mid) is None:
            await ws.send_text(json.dumps(
                {"type": "error", "message": f"unknown influence: {mid!r}"}))
            return
        if mtype == "toggle":
            now = time.monotonic()
            if (now - debounce.get(mid, -1e9)) * 1000.0 < server_cfg.debounce_ms:
                return  # per-tile debounce: silently drop
            debounce[mid] = now
            currently_on = steering.user_target(mid) > 0
            if not currently_on and len(steering.active_ids()) >= max_active:
                await ws.send_text(json.dumps({
                    "type": "error",
                    "message": f"Max {max_active} active influences — deactivate one first",
                }))
                return
            steering.set_target(mid, 0.0 if currently_on else 1.0)
            log.info("user event: toggle %s -> %s", mid, "off" if currently_on else "on")
        elif mtype == "set_weight":
            try:
                w = float(msg.get("weight"))
            except (TypeError, ValueError):
                return
            if steering.user_target(mid) <= 0:
                return  # weight only applies to active tiles
            w = min(max(w, 0.1), 1.0)
            steering.set_target(mid, w)
            log.info("user event: set_weight %s -> %.2f", mid, w)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        clients.add(ws)
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                await handle(ws, msg)
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(ws)

    return app
