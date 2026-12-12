"""Phase 5 + 6: the HTTP API. FastAPI wraps ingest_document() and answer_question().

Start it from the backend folder:
    uvicorn app.main:app --reload

Then open:
    http://127.0.0.1:8000        the web page (frontend/index.html)
    http://127.0.0.1:8000/docs   every endpoint, with a "Try it out" button

Endpoints:
    GET    /api/health            is the server up, and which models it uses
    GET    /api/sources           every document in Qdrant, with its chunk count
    POST   /api/ingest/file       upload a .txt, .md or .pdf (form field "file")
    POST   /api/ingest/text       paste text as JSON {"title", "text"}
    POST   /api/query             ask a question as JSON {"question"}
    DELETE /api/sources/{source}  remove one document and all its chunks

Phase 6 adds a password for the public server. When APP_PASSWORD is set,
every endpoint above except /api/health needs the header
    X-App-Password: <APP_PASSWORD>
otherwise it answers "401". Without it, anyone who finds your Render
address could upload, delete, and use up your free Gemini and Cohere quota.

The embedder, reranker, LLM client and Qdrant connection are created ONCE,
on the first request that needs them (get_services()), and reused after
that. Creating them per request would be slow and open a new connection
every time.
"""
import logging
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .embeddings import make_embedder
from .ingest import ingest_document
from .llm import Generator
from .loaders import SUPPORTED, Document, load_bytes
from .query import answer_question
from .rerank import Reranker
from .vectorstore import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("mini-rag")

# D:\Project\mini-rag\frontend\index.html, found from this file's location.
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "index.html"

settings = get_settings()
app = FastAPI(title="Mini RAG API", version="0.6.0")

# CORS: lets a page served from ANOTHER address call this API. Our own page
# at "/" (locally and on Render) is served by this app, so it doesn't need it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- services
@dataclass
class Services:
    s: Settings
    store: VectorStore
    embedder: object
    reranker: Reranker
    generator: Generator


@lru_cache
def get_services() -> Services:
    """Build the clients once and reuse them for every request."""
    s = get_settings()
    store = VectorStore(s)
    store.ensure_collection()
    return Services(s, store, make_embedder(s), Reranker(s), Generator(s))


# ---------------------------------------------------------------- rate limit
class RateLimiter:
    """At most `per_minute` calls in any 60 seconds (a "sliding window").

    Cohere's trial key allows about 10 rerank calls a minute. Every question
    is one rerank call, so we refuse extra questions here with a clear
    "wait N seconds" instead of letting Cohere fail with a 429.
    """

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()  # requests run in parallel threads

    def wait_seconds(self) -> int:
        """0 = go ahead (and the call is counted). Otherwise how long to wait."""
        if self.per_minute <= 0:  # QUERIES_PER_MINUTE=0 turns the limit off
            return 0
        now = time.monotonic()
        with self.lock:
            while self.calls and now - self.calls[0] >= 60:
                self.calls.popleft()
            if len(self.calls) >= self.per_minute:
                return int(60 - (now - self.calls[0])) + 1
            self.calls.append(now)
            return 0


query_limiter = RateLimiter(settings.queries_per_minute)


# ---------------------------------------------------------------- password
# APIKeyHeader also adds an "Authorize" button to /docs, where you type it once.
password_header = APIKeyHeader(name="X-App-Password", auto_error=False, description="Only if APP_PASSWORD is set")


def check_password(given: str | None = Depends(password_header)) -> None:
    """Refuse the request with 401 unless the right password came in the header.

    No APP_PASSWORD set = no check (your own computer).
    compare_digest() takes the same time for any wrong password, so the
    response time gives no hints about how many letters were right.
    """
    expected = settings.app_password
    if not expected:
        return
    if not given or not secrets.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(401, "Wrong or missing password (X-App-Password header). Enter it at the top of the page.")


# ---------------------------------------------------------------- errors
def run(step: str, fn, *args, **kwargs):
    """Call the pipeline and turn its errors into HTTP errors with a readable message.

    400  a problem with what you sent: empty file, scanned PDF, ...
    429  a free tier said "too many requests"
    500  setup problem: a key missing in .env, wrong vector size, ...
    502  the provider (Gemini, Cohere, Qdrant) failed for another reason
    """
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    except Exception as e:
        code = getattr(e, "status_code", None) or getattr(e, "code", None)
        log.exception("%s failed", step)
        if code == 429:
            raise HTTPException(
                429, f"{step}: a free-tier rate limit was hit ({type(e).__name__}). Wait a minute and try again."
            )
        raise HTTPException(502, f"{step} failed: {type(e).__name__}: {str(e)[:300]}")


def services(_: None = Depends(check_password)) -> Services:
    """Used with Depends(): checks the password first, then builds the clients.

    A missing key becomes a clear 500, not a crash. Every endpoint that uses
    services() is therefore password protected.
    """
    return run("Startup", get_services)


# ---------------------------------------------------------------- models
class TextIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=500_000)
    source: str | None = Field(None, description="Same source again = replace that document")


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=settings.max_question_chars)
    source: str | None = Field(None, description="Only search this one document")
    top_k: int | None = Field(None, ge=1, le=50)
    top_n: int | None = Field(None, ge=1, le=10)


def slug(text: str) -> str:
    """"My Notes!" -> "my-notes", used to name pasted text."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "note"


# ---------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def home():
    if FRONTEND.exists():
        return FileResponse(FRONTEND)
    return JSONResponse({"message": f"API is running. Put the web page at {FRONTEND}. Docs: /docs"})


@app.get("/api/health")
def health():
    """Cheap check: no API calls, no keys needed."""
    s = settings
    return {
        "status": "ok",
        "version": app.version,
        "password_required": bool(s.app_password),  # the page shows a password box when True
        "collection": s.qdrant_collection,
        "embedding": f"{s.embedding_model} ({s.embedding_dim} dims)",
        "reranker": s.rerank_model if s.reranker_provider != "none" else "none",
        "llm": f"{s.llm_provider} / {s.llm_model}",
        "chunking": {"size_tokens": s.chunk_size_tokens, "overlap_tokens": s.chunk_overlap_tokens},
        "retrieval": {"top_k": s.retrieve_top_k, "top_n": s.rerank_top_n, "min_score": s.rerank_min_score},
        "limits": {"max_upload_mb": s.max_upload_mb, "queries_per_minute": s.queries_per_minute},
    }


@app.get("/api/sources")
def list_sources(svc: Services = Depends(services)):
    counts = run("List sources", svc.store.list_sources)
    items = [{"source": k, "chunks": v} for k, v in sorted(counts.items())]
    return {"sources": items, "total_chunks": sum(counts.values())}


@app.post("/api/ingest/file")
async def ingest_file(file: UploadFile = File(...), svc: Services = Depends(services)):
    # Some browsers send a full path like C:\Users\me\notes.md; keep only the name.
    name = Path((file.filename or "upload.txt").replace("\\", "/")).name
    if not name.lower().endswith(SUPPORTED):
        raise HTTPException(415, f"{name}: unsupported file type. Use {', '.join(SUPPORTED)}")
    limit = svc.s.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"{name} is larger than {svc.s.max_upload_mb} MB (MAX_UPLOAD_MB)")
    doc = run("Read file", load_bytes, name, data)
    report = run("Ingest", ingest_document, doc, svc.store, svc.embedder, svc.s)
    log.info("ingested %s: %s chunks in %ss", name, report["chunks"], report["seconds"])
    return report


@app.post("/api/ingest/text")
def ingest_text(body: TextIn, svc: Services = Depends(services)):
    text = body.text.replace("\r\n", "\n")
    if not text.strip():
        raise HTTPException(400, "The text is empty")
    source = body.source or f"pasted-{slug(body.title)}"
    doc = Document(source=source, title=body.title.strip(), text=text)
    report = run("Ingest", ingest_document, doc, svc.store, svc.embedder, svc.s)
    log.info("ingested %s: %s chunks", source, report["chunks"])
    return report


@app.post("/api/query")
def query(body: QueryIn, svc: Services = Depends(services)):
    wait = query_limiter.wait_seconds()
    if wait:
        raise HTTPException(
            429,
            f"Too many questions: the limit is {query_limiter.per_minute} a minute "
            f"(QUERIES_PER_MINUTE). Try again in {wait} s.",
            headers={"Retry-After": str(wait)},
        )
    result = run(
        "Query", answer_question, body.question, svc.store, svc.embedder, svc.reranker, svc.generator, svc.s,
        source=body.source, top_k=body.top_k, top_n=body.top_n,
    )
    log.info("query %.0f ms, grounded=%s: %r", result["timings"]["total_ms"], result["grounded"], body.question[:80])
    return result


@app.delete("/api/sources/{source:path}")
def delete_source(source: str, svc: Services = Depends(services)):
    removed = run("Delete", svc.store.delete_from, source, 0)
    if not removed:
        raise HTTPException(404, f"No document called {source!r}")
    return {"deleted": source, "chunks_removed": removed}
