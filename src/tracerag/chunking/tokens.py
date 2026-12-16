"""Token counting. Chunk sizes are measured in the EMBEDDING MODEL's tokens.

Why not characters or words? The embedding model silently truncates anything
past its input limit. If we measured length with a different tokenizer, a chunk
that looks like 500 tokens to us could be 540 to the model, and its tail would
never be embedded (and therefore never be retrievable).
"""
from collections.abc import Callable
from functools import lru_cache

TokenCounter = Callable[[str], int]


def whitespace_token_counter(text: str) -> int:
    """Crude offline counter (words). For tests and the --approx fallback only."""
    return len(text.split())


@lru_cache(maxsize=4)
def huggingface_token_counter(model_name: str) -> TokenCounter:
    """Count tokens with the tokenizer of `model_name` (downloaded once, then cached)."""
    from transformers import AutoTokenizer  # imported lazily: keeps `import tracerag` light

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # We only count; silence the "sequence longer than model max" warning.
    tokenizer.model_max_length = 10**9

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count
