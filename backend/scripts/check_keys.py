"""Phase 1: check that every API key in backend/.env works.

Run it from the backend folder, with the virtual env active:
    python scripts/check_keys.py

It makes one tiny, free-tier-friendly call to each service and prints
PASS or FAIL. It never prints your full keys.
"""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Load backend/.env no matter which folder you run the script from.
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def mask(value: str | None) -> str:
    """Show only the first 4 and last 4 characters of a secret."""
    if not value:
        return "(empty)"
    if len(value) <= 10:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def need(name: str) -> str:
    """Read a required setting from the environment, or stop with a clear message."""
    value = (os.getenv(name) or "").strip()
    if not value or "YOUR-" in value:
        raise RuntimeError(f"{name} is missing in .env")
    return value


# ---------------------------------------------------------------- the checks
# Each check returns a short success message, or raises an error.

def check_qdrant() -> str:
    from qdrant_client import QdrantClient

    url = need("QDRANT_URL")
    client = QdrantClient(url=url, api_key=need("QDRANT_API_KEY"), timeout=20,
                          check_compatibility=False)
    names = [c.name for c in client.get_collections().collections]
    return f"connected to {url.split('//')[-1].split('.')[0]}..., collections: {names or 'none yet'}"


def check_gemini() -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=need("GEMINI_API_KEY"))
    model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    dim = int(os.getenv("EMBEDDING_DIM", "768"))
    res = client.models.embed_content(
        model=model,
        contents="Hello from Mini RAG",
        config=types.EmbedContentConfig(output_dimensionality=dim),
    )
    got = len(res.embeddings[0].values)
    if got != dim:
        raise RuntimeError(f"expected {dim} numbers, got {got}")
    return f"{model} returned a vector of {got} numbers"


def check_cohere() -> str:
    import cohere

    client = cohere.ClientV2(api_key=need("COHERE_API_KEY"))
    model = os.getenv("RERANK_MODEL", "rerank-v3.5")
    docs = ["Paris is the capital of France.", "Bananas are yellow."]
    res = client.rerank(model=model, query="What is the capital of France?", documents=docs, top_n=1)
    best = res.results[0]
    return f"{model} picked: \"{docs[best.index]}\" (score {best.relevance_score:.2f})"

def check_llm() -> str:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        return check_gemini_llm()
    if provider == "groq":
        return check_groq()
    raise RuntimeError(f"LLM_PROVIDER must be gemini or groq, not {provider!r}")


def check_gemini_llm() -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=need("GEMINI_API_KEY"))
    model = os.getenv("LLM_MODEL", "gemini-3.8-flash")
    resp = client.models.generate_content(
        model=model,
        contents="Reply with exactly: OK",
        config=types.GenerateContentConfig(temperature=0),
    )
    return f"{model} replied: {(resp.text or '').strip()!r}"

def check_groq() -> str:
    from groq import Groq

    client = Groq(api_key=need("GROQ_API_KEY"))
    model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        max_tokens=5,
        temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()
    return f"{model} replied: {text!r}"


CHECKS = [
    ("Qdrant Cloud (vector DB)", "QDRANT_API_KEY", check_qdrant),
    ("Gemini (embeddings)", "GEMINI_API_KEY", check_gemini),
    ("Cohere (reranker)", "COHERE_API_KEY", check_cohere),
    ("LLM", None, check_llm),
]


def main() -> int:
    if not ENV_PATH.exists():
        print(f"No .env file found at {ENV_PATH}")
        print("Copy .env.example to .env and fill in your keys first.")
        return 1
    load_dotenv(ENV_PATH, override=True)
    print(f"Using {ENV_PATH}\n")

    failures = 0
    for label, key_name, fn in CHECKS:
        if key_name is None:
            provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
            label = f"LLM ({provider})"
            key_name = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
        print(f"- {label}  [key {mask(os.getenv(key_name))}]")
        start = time.perf_counter()
        try:
            msg = fn()
            ms = (time.perf_counter() - start) * 1000
            print(f"  PASS  {msg}  ({ms:.0f} ms)\n")
        except Exception as e:  # show the reason, keep going with the next service
            failures += 1
            print(f"  FAIL  {type(e).__name__}: {str(e)[:300]}\n")

    if failures:
        print(f"{failures} of {len(CHECKS)} checks failed. Fix those keys and run again.")
        return 1
    print("All 4 services work. Phase 1 is done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
