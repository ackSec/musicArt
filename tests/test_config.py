from pathlib import Path

import pytest
from pydantic import ValidationError

from continuum_poc.config import (
    EngineConfig,
    Influence,
    InfluencesConfig,
    load_engine_config,
    load_influences,
)

REPO = Path(__file__).resolve().parents[1]


def test_shipped_engine_config_loads():
    cfg = load_engine_config(REPO / "config" / "engine.yaml")
    assert cfg.buffer.target_s == 8.0
    # Phase-2 adaptation: real MusicCoCa distances ~33, so 6.5 ~= dist/5 chunks
    assert cfg.max_embedding_delta == 6.5
    assert cfg.gen.temperature == 1.1
    assert cfg.gen.topk == 40
    assert cfg.audio.blocksize == 1024
    assert cfg.server.port == 8080


def test_shipped_influences_load():
    cfg = load_influences(REPO / "config" / "influences.yaml")
    assert len(cfg.influences) == 20
    assert cfg.max_active == 6
    assert abs(sum(cfg.type_coefficients.values()) - 1.0) < 1e-9
    types = {i.type for i in cfg.influences}
    assert types == {"theme", "mood", "genre", "instrumentation", "style"}


def test_engine_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        EngineConfig.model_validate({"bogus_key": 1})
    with pytest.raises(ValidationError):
        EngineConfig.model_validate({"buffer": {"target_s": 8, "nope": 3}})


def test_influence_validation():
    ok = dict(id="abc", label="Abc", type="mood", prompt="x")
    Influence.model_validate(ok)
    with pytest.raises(ValidationError):
        Influence.model_validate({**ok, "id": "Bad-ID"})
    with pytest.raises(ValidationError):
        Influence.model_validate({**ok, "label": "x" * 25})
    with pytest.raises(ValidationError):
        Influence.model_validate({**ok, "base_weight": 0.0})
    with pytest.raises(ValidationError):
        Influence.model_validate({**ok, "base_weight": 2.5})
    with pytest.raises(ValidationError):
        Influence.model_validate({**ok, "prompt": "y" * 201})
    with pytest.raises(ValidationError):
        Influence.model_validate({**ok, "extra": True})


def _infls_doc(**over):
    doc = {
        "version": 1,
        "type_coefficients": {"theme": 0.3, "mood": 0.25, "genre": 0.25,
                              "instrumentation": 0.15, "style": 0.05},
        "max_active": 6,
        "influences": [
            {"id": "a", "label": "A", "type": "mood", "prompt": "x"},
            {"id": "b", "label": "B", "type": "mood", "prompt": "y"},
        ],
    }
    doc.update(over)
    return doc


def test_duplicate_ids_rejected():
    doc = _infls_doc()
    doc["influences"][1]["id"] = "a"
    with pytest.raises(ValidationError):
        InfluencesConfig.model_validate(doc)


def test_type_coefficients_must_be_complete():
    with pytest.raises(ValidationError):
        InfluencesConfig.model_validate(_infls_doc(type_coefficients={"theme": 1.0}))


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_engine_config("/nonexistent/engine.yaml")
