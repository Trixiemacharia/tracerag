import math

import numpy as np
import pytest

from tests.fakes import FakeEmbedder
from tracerag.embeddings import SentenceTransformerEmbedder


class StubModel:
    """Mimics SentenceTransformer.encode without loading anything."""

    def __init__(self):
        self.seen: list[str] = []

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        assert kwargs["normalize_embeddings"] is True
        return np.tile(np.array([[1.0, 0.0, 0.0]]), (len(texts), 1))


def test_query_gets_prefix_but_documents_do_not():
    stub = StubModel()
    emb = SentenceTransformerEmbedder(model=stub, query_prefix="Q: ")
    emb.embed_documents(["passage one"])
    emb.embed_query("my question")
    assert stub.seen == ["passage one", "Q: my question"]


def test_empty_documents_returns_empty_without_calling_model():
    stub = StubModel()
    assert SentenceTransformerEmbedder(model=stub).embed_documents([]) == []
    assert stub.seen == []


def test_blank_query_rejected():
    with pytest.raises(ValueError):
        SentenceTransformerEmbedder(model=StubModel()).embed_query("   ")


def test_dimension_comes_from_model():
    assert SentenceTransformerEmbedder(model=StubModel()).dimension == 3


def test_fake_embedder_is_deterministic_and_normalised():
    f = FakeEmbedder()
    a, b = f.embed_documents(["isolate the host"]), f.embed_documents(["isolate the host"])
    assert a == b
    assert math.isclose(sum(x * x for x in a[0]), 1.0, rel_tol=1e-6)


def test_fake_embedder_similar_text_scores_higher():
    f = FakeEmbedder()
    q = f.embed_query("contain the incident")
    close, far = f.embed_documents(["contain the incident quickly", "password hashing rounds"])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert dot(q, close) > dot(q, far)