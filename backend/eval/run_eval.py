"""Phase 6: score the RAG answers automatically against a gold set.

Start the server first (or use your Render address), then from the backend folder:
    python eval/run_eval.py                                   # local server
    python eval/run_eval.py --url https://NAME.onrender.com --password YOUR-APP-PASSWORD
    python eval/run_eval.py --only dogs,ceo-name              # just some cases
    python eval/run_eval.py --no-ingest                       # docs are already in Qdrant

What it does:
  1. GET  /api/health       wakes the server up (Render's free plan sleeps) and saves its settings
  2. POST /api/ingest/file  uploads the files listed in gold.json from backend/sample_docs
                            (same file again = replaced, never duplicated)
  3. POST /api/query        asks every question in gold.json, at most one every 8 s,
                            so it stays under QUERIES_PER_MINUTE=8 and Cohere's trial limit
  4. Checks each answer and prints a score card
  5. Saves everything to eval/results/eval-<date>-<time>.json and compares with the last run

How an answer is checked:
  answerable case    PASS if  grounded (not "cannot answer")
                          and the right file is cited (expected_source)
                          and every must_include item is in the answer
  unanswerable case  PASS if  the answer is "I cannot answer this based on the provided text."

Exit code 0 if at least --min-pass of the cases pass (default 0.8), else 1.
"""
import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

EVAL_DIR = Path(__file__).resolve().parent
BACKEND = EVAL_DIR.parent
SAMPLE_DIR = BACKEND / "sample_docs"
RESULTS_DIR = EVAL_DIR / "results"
STAGES = ["embed_ms", "retrieve_ms", "rerank_ms", "generate_ms"]


def line(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def short(text: str, n: int = 90) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def detail(r: httpx.Response) -> str:
    try:
        return f"{r.status_code} {r.json().get('detail')}"
    except ValueError:
        return f"{r.status_code} {r.text[:200]}"


def default_password() -> str | None:
    """APP_PASSWORD from the environment or backend/.env (empty locally, usually)."""
    sys.path.insert(0, str(BACKEND))
    try:
        from app.config import get_settings

        return get_settings().app_password or None
    except Exception:
        return None


# ---------------------------------------------------------------- checking
def keyword_ok(answer: str, item: str) -> bool:
    """'3|three' passes if '3' or 'three' is in the answer (any case)."""
    low = answer.lower()
    return any(option.strip().lower() in low for option in item.split("|"))


def check(case: dict, r: dict) -> dict:
    """Score one answer. Returns the checks and why it failed (if it did)."""
    sources = r.get("sources", [])
    files = [s.get("source") for s in sources]
    cited_files = sorted({s.get("source") for s in sources if s.get("cited")})
    out = {"grounded": r.get("grounded", False), "cited_files": cited_files, "passage_files": files}

    if case["answerable"]:
        expected = case["expected_source"]
        out["found"] = expected in files  # the right file reached the LLM (retrieval + rerank worked)
        out["cited"] = expected in cited_files  # ...and the answer cites it
        missing = [k for k in case.get("must_include", []) if not keyword_ok(r.get("answer", ""), k)]
        out["keywords"] = not missing
        reasons = []
        if not out["found"]:
            reasons.append(f"{expected} not in the passages (retrieval/rerank)")
        if not out["grounded"]:
            reasons.append("said 'cannot answer' (false refusal)")
        elif not out["cited"]:
            reasons.append(f"did not cite {expected}")
        if missing and out["grounded"]:
            reasons.append(f"missing {missing}")
        out["passed"] = out["found"] and out["grounded"] and out["cited"] and out["keywords"]
    else:
        out["passed"] = not out["grounded"]
        reasons = [] if out["passed"] else ["answered a question the documents don't cover (hallucination)"]
    out["why"] = "; ".join(reasons)
    return out


# ---------------------------------------------------------------- talking to the API
def wake_up(c: httpx.Client) -> dict:
    print(f"Checking {c.base_url} ... (a sleeping Render server takes about a minute to wake up)")
    t0 = time.perf_counter()
    for attempt in range(4):
        try:
            r = c.get("/api/health", timeout=90)
            if r.status_code == 200:
                print(f"  up after {time.perf_counter() - t0:.1f} s")
                return r.json()
            print(f"  {detail(r)}")
        except httpx.HTTPError as e:
            print(f"  not reachable yet: {type(e).__name__}")
        time.sleep(5)
    sys.exit("The API did not answer. Is the server running? Check --url.")


def ingest(c: httpx.Client, names: list[str]) -> None:
    for name in names:
        path = SAMPLE_DIR / name
        if not path.exists():
            sys.exit(f"{path} is missing. Run  python scripts\\phase3_demo.py  once to create the sample files.")
        r = c.post("/api/ingest/file", files={"file": (name, path.read_bytes())})
        if r.status_code == 401:
            sys.exit("401: the server needs a password. Add  --password YOUR-APP-PASSWORD")
        if r.status_code != 200:
            sys.exit(f"Upload of {name} failed: {detail(r)}")
        j = r.json()
        print(f"  {name}: {j['chunks']} chunks ({j['seconds']} s)")


def ask(c: httpx.Client, question: str) -> tuple[dict | None, str]:
    """POST /api/query. On 429, wait as long as the server says and try again (3 times)."""
    for attempt in range(4):
        try:
            r = c.post("/api/query", json={"question": question})
        except httpx.HTTPError as e:
            return None, f"network error: {type(e).__name__}"
        if r.status_code == 200:
            return r.json(), ""
        if r.status_code == 401:
            sys.exit("401: the server needs a password. Add  --password YOUR-APP-PASSWORD")
        if r.status_code == 429 and attempt < 3:
            wait = int(r.headers.get("Retry-After", "20")) + 1
            print(f"    429, waiting {wait} s ({short(detail(r), 70)})")
            time.sleep(wait)
            continue
        return None, detail(r)
    return None, "429 again after 3 waits"


# ---------------------------------------------------------------- report
def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def summarise(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    ok = [r for r in rows if not r.get("error")]
    lat = [r["timings"]["total_ms"] for r in ok]
    stages = {k: statistics.median([r["timings"].get(k, 0) for r in ok]) for k in STAGES} if ok else {}
    return {
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3) if rows else 0,
        "found_right_file": sum(r.get("found", False) for r in ans),
        "cited_right_file": sum(r.get("cited", False) for r in ans),
        "keywords_ok": sum(r.get("keywords", False) for r in ans),
        "false_refusals": sum(not r.get("grounded", False) and not r.get("error") for r in ans),
        "answerable": len(ans),
        "refused_correctly": sum(r["passed"] for r in unans),
        "unanswerable": len(unans),
        "errors": sum(bool(r.get("error")) for r in rows),
        "latency_ms": {
            "median": round(statistics.median(lat)) if lat else 0,
            "p95": round(sorted(lat)[max(0, round(0.95 * len(lat)) - 1)]) if lat else 0,
            "max": round(max(lat)) if lat else 0,
            "median_by_stage": {k: round(v) for k, v in stages.items()},
        },
        "avg_prompt_tokens": round(statistics.mean([r["tokens"]["prompt"] for r in ok])) if ok else 0,
        "total_cost_usd": round(sum(r["cost_usd"]["total"] for r in ok), 6),
    }


def print_report(rows: list[dict], s: dict) -> None:
    line("Results per question")
    for r in rows:
        mark = "PASS" if r["passed"] else "FAIL"
        ms = f"{r['timings']['total_ms']:.0f} ms" if r.get("timings") else ""
        print(f"{mark}  {r['id']:<20} {ms:>9}  {short(r['question'], 55)}")
        print(f"      A: {short(r.get('answer') or r.get('error'), 100)}")
        if r.get("cited_files"):
            print(f"      cited: {', '.join(r['cited_files'])}")
        if not r["passed"]:
            print(f"      why: {r.get('error') or r['why']}")

    line("Score card")
    print(f"  Overall            {pct(s['passed'], s['total'])} passed")
    print(f"  Retrieval          right file reached the LLM   {pct(s['found_right_file'], s['answerable'])}")
    print(f"  Citations          right file cited             {pct(s['cited_right_file'], s['answerable'])}")
    print(f"  Answer content     must_include found           {pct(s['keywords_ok'], s['answerable'])}")
    print(f"  False refusals     said 'cannot answer' wrongly {s['false_refusals']}")
    print(f"  Refusals           'cannot answer' when right   {pct(s['refused_correctly'], s['unanswerable'])}")
    if s["errors"]:
        print(f"  Errors             {s['errors']} (see 'why' above)")
    L = s["latency_ms"]
    by = ", ".join(f"{k.replace('_ms', '')} {v}" for k, v in L["median_by_stage"].items())
    print(f"  Latency            median {L['median']} ms, p95 {L['p95']} ms, max {L['max']} ms")
    print(f"                     median per step (ms): {by}")
    print(f"  Tokens             {s['avg_prompt_tokens']} prompt tokens per question on average")
    print(f"  Cost               ${s['total_cost_usd']:.4f} for the whole run (estimate)")


def compare_with_last(s: dict) -> None:
    old = sorted(RESULTS_DIR.glob("eval-*.json"))
    if not old:
        return
    prev = json.loads(old[-1].read_text(encoding="utf-8"))
    p = prev["summary"]
    line(f"Compared with the last run ({old[-1].name})")
    print(f"  passed          {p['passed']}/{p['total']}  ->  {s['passed']}/{s['total']}")
    print(f"  median latency  {p['latency_ms']['median']} ms  ->  {s['latency_ms']['median']} ms")
    changed = [k for k in ("llm", "reranker", "chunking", "retrieval") if prev["config"].get(k) != s.get("_config", {}).get(k)]
    if changed:
        print(f"  settings that changed: {', '.join(changed)}")
    was = {c["id"]: c["passed"] for c in prev["cases"]}
    for c in s.get("_rows", []):
        if c["id"] in was and was[c["id"]] != c["passed"]:
            print(f"  {c['id']}: {'FAIL -> PASS' if c['passed'] else 'PASS -> FAIL'}")


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Score the Mini RAG answers against eval/gold.json")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="the API address")
    ap.add_argument("--password", default=None, help="APP_PASSWORD of that server (default: from .env)")
    ap.add_argument("--gold", default=str(EVAL_DIR / "gold.json"))
    ap.add_argument("--only", default="", help="comma-separated case ids")
    ap.add_argument("--no-ingest", action="store_true", help="don't upload the sample files first")
    ap.add_argument("--pause", type=float, default=8.0, help="seconds between questions (8 = 7.5 a minute)")
    ap.add_argument("--min-pass", type=float, default=0.8, help="exit code 1 below this pass rate")
    a = ap.parse_args()

    gold = json.loads(Path(a.gold).read_text(encoding="utf-8"))
    cases = gold["cases"]
    if a.only:
        wanted = {x.strip() for x in a.only.split(",")}
        cases = [c for c in cases if c["id"] in wanted]
        if not cases:
            sys.exit(f"No case with id in {sorted(wanted)}")

    password = a.password or default_password()
    headers = {"X-App-Password": password} if password else {}
    # LLM answers on free tiers can be slow, hence the long timeout.
    with httpx.Client(base_url=a.url.rstrip("/"), headers=headers, timeout=120) as c:
        line("1. Server")
        health = wake_up(c)
        print(f"  LLM {health.get('llm')}, reranker {health.get('reranker')}, "
              f"top_k {health['retrieval']['top_k']} -> top_n {health['retrieval']['top_n']}, "
              f"min_score {health['retrieval']['min_score']}")

        if not a.no_ingest:
            line("2. Upload the gold set's documents")
            ingest(c, gold.get("docs", []))

        line(f"3. Ask {len(cases)} questions (one every {a.pause:.0f} s, about {len(cases) * a.pause / 60:.1f} min)")
        rows, last_start = [], 0.0
        for i, case in enumerate(cases, 1):
            wait = last_start + a.pause - time.monotonic()
            if wait > 0 and i > 1:
                time.sleep(wait)
            last_start = time.monotonic()
            print(f"  [{i}/{len(cases)}] {case['id']}")
            r, err = ask(c, case["question"])
            row = {"id": case["id"], "question": case["question"], "answerable": case["answerable"]}
            if r is None:
                row.update(passed=False, error=err, why=err)
            else:
                row.update(answer=r["answer"], timings=r["timings"], tokens=r["tokens"],
                           cost_usd=r["cost_usd"], citations=r["citations"], **check(case, r))
            rows.append(row)

    s = summarise(rows)
    print_report(rows, s)
    s_cmp = {**s, "_config": health, "_rows": rows}
    compare_with_last(s_cmp)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"eval-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"when": datetime.now().isoformat(timespec="seconds"), "url": a.url,
                               "config": health, "summary": s, "cases": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(BACKEND)}")

    ok = s["pass_rate"] >= a.min_pass
    print(f"{'GOOD' if ok else 'BELOW TARGET'}: pass rate {s['pass_rate']:.0%} (target {a.min_pass:.0%})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
