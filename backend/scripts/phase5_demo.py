"""Phase 5: try every API endpoint, the way the web page uses them.

Start the server first, in its own PowerShell window:
    uvicorn app.main:app --reload

Then, in a second window (backend folder, venv active):
    python scripts/phase5_demo.py
    python scripts/phase5_demo.py --url http://127.0.0.1:8000   # another address

It uses the Phase 3 sample files in backend/sample_docs.
It asks only 3 questions, so it stays well under Cohere's trial limit.

What it does:
  1. GET    /api/health            the server is up
  2. POST   /api/ingest/file       upload the 2 sample files
  3. POST   /api/ingest/text       add a pasted note
  4. GET    /api/sources           list what's stored
  5. POST   /api/query             ask 3 questions (one about the pasted note)
  6. errors                        a bad file type and an empty question
  7. DELETE /api/sources/{source}  remove the pasted note again
"""
import sys
import textwrap
from pathlib import Path

import httpx

BACKEND = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BACKEND / "sample_docs"
SAMPLE_FILES = ["refund-policy.md", "office-handbook.txt"]

NOTE_TITLE = "Team lunch note"
NOTE_TEXT = """# Team lunch

The monthly team lunch is on the last Thursday of the month at 12:30.
Lunch is paid by the company, up to 25 euros per person.
Vegetarian options are always ordered. Tell Priya about allergies by Tuesday."""

QUESTIONS = [
    "How long do card refunds take, and how do I ask for one?",
    "How much does the company pay for the team lunch?",
    "What is the capital of France?",  # not in the documents: expect "cannot answer"
]


def line(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def show_error(r: httpx.Response) -> str:
    try:
        detail = r.json().get("detail")
    except ValueError:
        detail = r.text
    return f"{r.status_code} {detail}"


def main() -> int:
    url = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else "http://127.0.0.1:8000"
    # LLM answers can take a while on free tiers, hence the long timeout.
    api = httpx.Client(base_url=url, timeout=120)

    # ---- 1
    line("1. GET /api/health")
    try:
        h = api.get("/api/health").json()
    except httpx.ConnectError:
        print(f"  Can't reach {url}. Start the server first:  uvicorn app.main:app --reload")
        return 1
    print(f"  status {h['status']}, LLM {h['llm']}, reranker {h['reranker']}")
    print(f"  limits: {h['limits']}")

    # ---- 2
    line("2. POST /api/ingest/file  (upload the sample files)")
    for name in SAMPLE_FILES:
        path = SAMPLE_DIR / name
        if not path.exists():
            print(f"  {name}: missing. Run  python scripts\\phase3_demo.py  first.")
            return 1
        r = api.post("/api/ingest/file", files={"file": (name, path.read_bytes())})
        if r.status_code != 200:
            print(f"  {name}: {show_error(r)}")
            return 1
        rep = r.json()
        print(f"  {rep['source']}: {rep['chunks']} chunks, {rep['tokens']} tokens, {rep['seconds']} s")

    # ---- 3
    line("3. POST /api/ingest/text  (a pasted note)")
    r = api.post("/api/ingest/text", json={"title": NOTE_TITLE, "text": NOTE_TEXT})
    if r.status_code != 200:
        print(f"  {show_error(r)}")
        return 1
    note_source = r.json()["source"]
    print(f"  stored as source '{note_source}' ({r.json()['chunks']} chunk)")

    # ---- 4
    line("4. GET /api/sources")
    d = api.get("/api/sources").json()
    for s in d["sources"]:
        print(f"  {s['chunks']:>3} chunks  {s['source']}")
    print(f"  total: {d['total_chunks']} chunks")

    # ---- 5
    line("5. POST /api/query")
    for q in QUESTIONS:
        r = api.post("/api/query", json={"question": q})
        print(f'\nQ: "{q}"')
        if r.status_code != 200:
            print(f"   {show_error(r)}")
            continue
        res = r.json()
        print("A: " + textwrap.fill(res["answer"], width=88, subsequent_indent="   "))
        for s in res["sources"]:
            mark = "*" if s["cited"] else " "
            print(f"   {mark}[{s['n']}] {s['source']} > {s['section'] or '-'}  (rerank {s['rerank_score']:.3f})")
        t = res["timings"]
        print(f"   grounded={res['grounded']}, citations={res['citations']}, "
              f"total {t['total_ms']:.0f} ms, cost ${res['cost_usd']['total']:.6f}")

    # ---- 6
    line("6. Errors come back as clear messages")
    r = api.post("/api/ingest/file", files={"file": ("photo.png", b"\x89PNG not text")})
    print(f"  upload photo.png      -> {show_error(r)}")
    r = api.post("/api/query", json={"question": ""})
    print(f"  empty question        -> {r.status_code} (validation error from FastAPI)")
    r = api.delete("/api/sources/does-not-exist.md")
    print(f"  delete unknown source -> {show_error(r)}")

    # ---- 7
    line(f"7. DELETE /api/sources/{note_source}")
    r = api.delete(f"/api/sources/{note_source}")
    print(f"  {r.json()}")
    left = [s["source"] for s in api.get("/api/sources").json()["sources"]]
    print(f"  sources now: {left}")

    print(f"\nPhase 5 demo done. Now open {url} in your browser and try the web page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
