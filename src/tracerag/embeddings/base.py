from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class Embedder(ABC):
    """Turns text into fixed-size vectors. Implementations must return
    L2-normalised vectors so cosine similarity == dot product."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages for indexing. Empty input returns []."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Raises ValueError on blank input."""
