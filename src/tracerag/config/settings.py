"""Central, validated, environment-driven configuration.

Every tunable value lives here (or in YAML files for prompts) so that nothing
is hardcoded deep in the pipeline. Override any field with a RAG_* env var
or a line in .env, e.g. RAG_CHUNK_SIZE=600.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Tokens reserved for special tokens ([CLS]/[SEP]) and small tokenizer mismatches.
SPECIAL_TOKEN_HEADROOM = 8


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Chunking (measured in tokens, see chunking module)
    chunk_size: int = Field(500, gt=0)
    chunk_overlap: int = Field(100, ge=0)

    # Embeddings + vector store
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_max_tokens: int = Field(512, gt=0)  # input limit of the embedding model above
    chroma_dir: Path = Path("./.chroma")
    collection_name: str = "tracerag"

    # Retrieval
    top_k: int = Field(5, gt=0)

    # Observability
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        limit = self.embedding_max_tokens - SPECIAL_TOKEN_HEADROOM
        if self.chunk_size > limit:
            raise ValueError(
                f"chunk_size ({self.chunk_size}) exceeds what the embedding model can read "
                f"({self.embedding_max_tokens} tokens minus {SPECIAL_TOKEN_HEADROOM} headroom). "
                "Text past the limit would be silently truncated. Lower chunk_size, or set "
                "RAG_EMBEDDING_MAX_TOKENS to match a longer-context embedding model."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
