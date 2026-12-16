import pytest
from pydantic import ValidationError

from tracerag.config.settings import Settings

pytestmark = pytest.mark.unit


def make(**kwargs) -> Settings:
    # _env_file=None keeps a developer's local .env from leaking into tests
    return Settings(_env_file=None, **kwargs)


def test_defaults_match_plan():
    s = make()
    assert s.chunk_size == 500
    assert s.chunk_overlap == 100
    assert s.top_k == 5


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "450")
    assert make().chunk_size == 450


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        make(chunk_size=100, chunk_overlap=100)


def test_non_positive_chunk_size_rejected():
    with pytest.raises(ValidationError):
        make(chunk_size=0)
