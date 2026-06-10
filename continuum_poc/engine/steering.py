"""SteeringEngine: 50 Hz critically damped springs, typed/layered blend,

per-chunk embedding delta cap. Pure numpy; no backend imports (SPEC §6).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from ..config import EngineConfig, InfluencesConfig

_EPS_ACTIVE = 1e-3
_EPS_SNAP = 1e-4


@dataclass(frozen=True)
class SteeringSnapshot:
    embedding: np.ndarray  # float32[D], blended + delta-capped
    weights: dict[str, float]  # smoothed, for the UI
    user_event_seq: int  # bumps on set_target -> drives flushes


class _Inf:
    __slots__ = ("type", "base", "E", "u", "w", "v", "omega")

    def __init__(self, type_: str, base: float, E: np.ndarray):
        self.type = type_
        self.base = base
        self.E = E
        self.u = 0.0  # user target
        self.w = 0.0  # smoothed weight
        self.v = 0.0  # spring velocity
        self.omega = 1.0


class SteeringEngine:
    def __init__(self, influences: InfluencesConfig, cache, engine_cfg: EngineConfig):
        self._lock = threading.Lock()
        self._infs: dict[str, _Inf] = {
            i.id: _Inf(i.type, i.base_weight, np.asarray(cache.get(i.id), dtype=np.float32))
            for i in influences.influences
        }
        self._idle = np.asarray(cache.idle_embedding, dtype=np.float32)
        self._coeff = dict(influences.type_coefficients)
        self._cap = engine_cfg.max_embedding_delta
        self._min_s = engine_cfg.ramp.min_s
        self._max_s = engine_cfg.ramp.max_s
        self._seq = 0
        self._e_prev: np.ndarray | None = None

    # -- control ------------------------------------------------------------
    def set_target(self, id: str, weight: float) -> None:
        with self._lock:
            inf = self._infs[id]
            u = 0.0 if weight <= 0 else min(max(weight, 0.1), 1.0)
            tau = self._min_s + (self._max_s - self._min_s) * abs(u - inf.w)
            tau = min(max(tau, self._min_s), self._max_s)
            inf.u = u
            inf.omega = 4.0 / tau
            self._seq += 1

    def tick(self, dt: float) -> None:
        with self._lock:
            for inf in self._infs.values():
                om = inf.omega
                a = om * om * (inf.u - inf.w) - 2.0 * om * inf.v
                inf.v += a * dt
                inf.w = min(max(inf.w + inf.v * dt, 0.0), 1.0)
                if abs(inf.u - inf.w) < _EPS_SNAP and abs(inf.v) < _EPS_SNAP:
                    inf.w = inf.u
                    inf.v = 0.0

    # -- blend --------------------------------------------------------------
    def _blend_locked(self) -> np.ndarray:
        by_type: dict[str, list[_Inf]] = {}
        for inf in self._infs.values():
            if inf.w > _EPS_ACTIVE:
                by_type.setdefault(inf.type, []).append(inf)
        if not by_type:
            return self._idle.astype(np.float32).copy()
        coeff_sum = sum(self._coeff[t] for t in by_type)
        e = np.zeros_like(self._idle, dtype=np.float64)
        for t, members in by_type.items():
            ct = self._coeff[t] / coeff_sum
            denom = sum(m.w * m.base for m in members)
            for m in members:
                e += (ct * (m.w * m.base) / denom) * m.E.astype(np.float64)
        return e.astype(np.float32)

    def snapshot(self) -> SteeringSnapshot:
        with self._lock:
            e = self._blend_locked()
            if self._e_prev is not None:
                d = e - self._e_prev
                n = float(np.linalg.norm(d))
                if n > self._cap:
                    e = self._e_prev + d * (self._cap / n)
            weights = {
                k: inf.w for k, inf in self._infs.items() if inf.u > 0 or inf.w > _EPS_ACTIVE
            }
            return SteeringSnapshot(e.astype(np.float32), weights, self._seq)

    def notify_pushed_embedding(self, e: np.ndarray) -> None:
        with self._lock:
            self._e_prev = np.asarray(e, dtype=np.float32).copy()

    # -- views for server/UI --------------------------------------------------
    def active_ids(self) -> list[str]:
        with self._lock:
            return [k for k, inf in self._infs.items() if inf.u > 0]

    def user_target(self, id: str) -> float | None:
        with self._lock:
            inf = self._infs.get(id)
            return None if inf is None else inf.u

    def ui_state(self) -> list[dict]:
        with self._lock:
            return [
                {"id": k, "user_weight": round(inf.u, 3), "smoothed_weight": round(inf.w, 4)}
                for k, inf in self._infs.items()
                if inf.u > 0 or inf.w > _EPS_ACTIVE
            ]
