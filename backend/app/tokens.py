"""Count tokens, the unit LLMs and embedding models read text in.

A token is roughly 3/4 of an English word ("chunking" = "chunk" + "ing").
We measure chunk sizes in tokens, not characters, because model limits
and prices are in tokens too.

We use tiktoken's "cl100k_base" tokenizer. Gemini's own tokenizer is a bit
different, but close enough (within ~10%) for sizing chunks. The first run
downloads a ~1.7 MB file; if that fails (no internet), we fall back to a
simple estimate so nothing breaks.
"""
import re
from functools import lru_cache

_WORDISH = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@lru_cache
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline or blocked download
        return None


def tokenizer_name() -> str:
    return "tiktoken cl100k_base" if _encoder() is not None else "estimate (tiktoken unavailable)"


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    # Estimate: about 1.3 tokens per word or punctuation mark.
    return int(len(_WORDISH.findall(text)) * 1.3) + 1 if text else 0


def split_by_tokens(text: str, size: int) -> list[str]:
    """Last resort: cut text every `size` tokens, used only when there is no space to split on."""
    enc = _encoder()
    if enc is not None:
        ids = enc.encode(text, disallowed_special=())
        return [enc.decode(ids[i : i + size]) for i in range(0, len(ids), size)]
    step = max(1, size * 4)  # ~4 characters per token
    return [text[i : i + step] for i in range(0, len(text), step)]