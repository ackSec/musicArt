"""Pydantic config models + loaders. Strict: unknown keys are rejected."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

INFLUENCE_TYPES = ("theme", "mood", "genre", "instrumentation", "style")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RampCfg(_Strict):
    min_s: float = Field(1.5, gt=0)
    max_s: float = Field(5.0, gt=0)


class BufferCfg(_Strict):
    target_s: float = Field(8.0, gt=0)
    arm_extender_s: float = Field(4.0, gt=0)
    emergency_s: float = Field(2.0, gt=0)
    flush_keep_horizon_s: float = Field(2.0, gt=0)
    recover_s: float = Field(5.0, gt=0)
    history_s: float = Field(30.0, gt=0)
    crossfade_ms: float = Field(40.0, ge=0)


class ExtenderCfg(_Strict):
    window_s: float = Field(12.0, gt=0)
    drift_rate: float = Field(0.85, gt=0, le=1.0)
    grain_ms: float = Field(100.0, gt=0)
    grain_overlap: float = Field(0.5, ge=0.25, le=0.75)
    jitter_ms: float = Field(20.0, ge=0)
    engage_xfade_ms: float = Field(250.0, gt=0)
    recover_xfade_s: float = Field(1.0, gt=0)


class GenCfg(_Strict):
    temperature: float = Field(1.1, gt=0)
    topk: int = Field(40, gt=0)
    warmup_chunks: int = Field(3, ge=0)
    heartbeat_timeout_s: float = Field(15.0, gt=0)
    slow_call_s: float = Field(4.0, gt=0)


class AudioCfg(_Strict):
    blocksize: int = Field(1024, gt=0)
    master_gain_db: float = -3.0
    clip_threshold: float = Field(0.89, gt=0, le=1.0)
    start_buffer_s: float = Field(6.0, gt=0)
    shutdown_fade_s: float = Field(0.5, gt=0)


class ServerCfg(_Strict):
    port: int = Field(8080, gt=0, lt=65536)
    broadcast_hz: float = Field(10.0, gt=0)
    debounce_ms: float = Field(300.0, ge=0)


class ControlCfg(_Strict):
    tick_hz: float = Field(50.0, gt=0)


class LogCfg(_Strict):
    path: str = "var/continuum.log"


class EngineConfig(_Strict):
    ramp: RampCfg = RampCfg()
    max_embedding_delta: float = Field(0.10, gt=0)
    flush_min_interval_s: float = Field(1.5, gt=0)
    buffer: BufferCfg = BufferCfg()
    extender: ExtenderCfg = ExtenderCfg()
    gen: GenCfg = GenCfg()
    audio: AudioCfg = AudioCfg()
    server: ServerCfg = ServerCfg()
    control: ControlCfg = ControlCfg()
    log: LogCfg = LogCfg()


class Influence(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_]{1,32}$")
    label: str = Field(min_length=1, max_length=24)
    type: Literal["theme", "mood", "genre", "instrumentation", "style"]
    prompt: str = Field(min_length=1, max_length=200)
    base_weight: float = 1.0
    color: str | None = None

    @field_validator("base_weight")
    @classmethod
    def _base_weight_range(cls, v: float) -> float:
        if not (0 < v <= 2):
            raise ValueError("base_weight must be in (0, 2]")
        return v


class InfluencesConfig(_Strict):
    version: int
    type_coefficients: dict[str, float]
    max_active: int = Field(6, gt=0)
    influences: list[Influence]

    @field_validator("type_coefficients")
    @classmethod
    def _coeff_keys(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v) != set(INFLUENCE_TYPES):
            raise ValueError(f"type_coefficients must have exactly the keys {INFLUENCE_TYPES}")
        if any(c <= 0 for c in v.values()):
            raise ValueError("type_coefficients must be positive")
        return v

    @model_validator(mode="after")
    def _unique_ids(self) -> "InfluencesConfig":
        ids = [i.id for i in self.influences]
        dupes = {x for x in ids if ids.count(x) > 1}
        if dupes:
            raise ValueError(f"duplicate influence ids: {sorted(dupes)}")
        return self


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    return data


def load_engine_config(path: str | Path) -> EngineConfig:
    return EngineConfig.model_validate(_load_yaml(Path(path)))


def load_influences(path: str | Path) -> InfluencesConfig:
    return InfluencesConfig.model_validate(_load_yaml(Path(path)))
