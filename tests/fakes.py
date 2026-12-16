from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from tracerag.embeddings.base import Embedder


class FakeEmbedder(Embedder):
    """Hashed bag-of-words vectors: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def model_name(self) -> str:
        return "fake"

    @property
    def dimension(self) -> int:
        return self._dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self._dim
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self._dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query must not be blank")
        return self._vec(text)