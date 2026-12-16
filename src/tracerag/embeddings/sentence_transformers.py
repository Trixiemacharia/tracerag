from __future__ import annotations

from typing import Any, Sequence

from tracerag.embeddings.base import Embedder

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder(Embedder):
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        batch_size: int = 32,
        device: str | None = None,
        query_prefix: str = BGE_QUERY_PREFIX,
        model: Any | None = None,  # injectable for tests (no download)
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._query_prefix = query_prefix
        self._model = model

    def _get_model(self) -> Any:
        # Lazy load: importing the package or running unit tests
        # never triggers a model download.
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        model = self._get_model()
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._get_model().encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vectors.tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Query must not be blank")
        return self._encode([self._query_prefix + text])[0]