# Phase 5: The API and the web page

Goal: run the RAG pipeline as a web server. A **FastAPI** backend exposes
upload, ask, list and delete as HTTP endpoints, and a one-file web page lets
you drop in documents, ask questions, click a `[1]` citation to see the
exact chunk, and read the timings, tokens and cost of every answer.

All commands are for **PowerShell**, run from `D:\Project\mini-rag\backend`
with the virtual env active.

---

## 5.1 The ideas, in plain words

- **API (Application Programming Interface)**: a set of web addresses
  ("endpoints") that programs call instead of people. Our web page, the demo
  script and later any other app all talk to the RAG pipeline the same way:
  by sending HTTP requests to these endpoints and reading JSON back.
- **FastAPI**: the Python library that turns ordinary functions into
  endpoints. You write `def query(body: QueryIn)`, and FastAPI reads the
  JSON, checks it (a missing or empty `question` gets a `422` error
  automatically), calls your function and sends the result back as JSON.
  It also builds an interactive page of every endpoint at `/docs`.
- **Uvicorn**: the web server that runs the FastAPI app and listens on
  `http://127.0.0.1:8000`. `--reload` restarts it whenever you save a `.py`
  file.
- **HTTP methods**: `GET` reads, `POST` sends something new, `DELETE` removes.
- **Status codes**: `200` OK. `400` something wrong with what you sent.
  `404` not found. `413` file too big. `415` unsupported file type. `422`
  the JSON doesn't match what the endpoint expects. `429` too many
  requests. `500` setup problem (such as a missing key). `502` a provider
  (Gemini, Cohere, Qdrant) failed.
- **Create the clients once**: connecting to Qdrant and creating the
  Gemini and Cohere clients takes time. `get_services()` builds them on the
  first request and reuses them for every request after. This is why
  Phase 4's `answer_question()` takes them as arguments.
- **Rate limit**: Cohere's trial key allows about 10 rerank calls a
  minute, and every question is one rerank call. The API counts questions
  in a sliding 60-second window and, past `QUERIES_PER_MINUTE` (default
  8), answers `429 Try again in N s` itself, before Cohere is called.
  Uploads don't count: they don't use the reranker.
- **CORS (Cross-Origin Resource Sharing)**: browsers block a page from
  calling an API on a *different* address unless the API allows it. Our
  page is served by the API itself, so it doesn't need CORS. It matters in
  Phase 6 if the page and the API live on different addresses; that's what
  `CORS_ORIGINS` is for.
- **Uploads are files, pasted text is JSON**: a file upload is sent as a
  form (`multipart/form-data`, which needs `python-multipart`). Pasted text
  is sent as JSON `{"title", "text"}` and stored as source
  `pasted-<title>`, so pasting with the same title again replaces it.

## 5.2 Files in this phase

Copy each file to the exact path shown. `NEW` = a new file, `CHANGED` =
replace your whole file with the new version.

| Path | | What it is |
|------|---|------------|
| `D:\Project\mini-rag\backend\app\main.py` | NEW | The FastAPI app: 6 endpoints, rate limit, error messages, serves the page |
| `D:\Project\mini-rag\backend\app\config.py` | CHANGED | + `cors_origins`, `max_upload_mb`, `max_question_chars`, `queries_per_minute` |
| `D:\Project\mini-rag\backend\requirements.txt` | CHANGED | + `fastapi`, `uvicorn[standard]`, `python-multipart`, `httpx` |
| `D:\Project\mini-rag\backend\.env.example` | CHANGED | Every setting from Phases 1 to 5 in one place |
| `D:\Project\mini-rag\backend\scripts\phase5_demo.py` | NEW | Calls every endpoint against the running server |
| `D:\Project\mini-rag\frontend\index.html` | NEW | The web page: upload, paste, ask, citations, sources, metrics |

The `frontend` folder is new and sits next to `backend`, not inside it:

```
D:\Project\mini-rag\
├── backend\
│   ├── .env                 + the Phase 5 lines (see 5.3)
│   ├── .env.example         CHANGED
│   ├── requirements.txt     CHANGED
│   ├── app\
│   │   ├── config.py        CHANGED
│   │   ├── main.py          NEW
│   │   └── ...              (Phases 2 to 4, unchanged)
│   └── scripts\
│       └── phase5_demo.py   NEW
├── frontend\
│   └── index.html           NEW
└── docs\
    └── phase-5-api-and-ui.md
```

Who imports whom (arrows point to what a file imports). Nothing imports
`main.py`, so there are no circular imports:

```
main.py -> query.py      -> llm.py, telemetry.py, tokens.py, vectorstore.py
        -> ingest.py     -> chunking.py, vectorstore.py
        -> loaders.py    -> chunking.py
        -> embeddings.py, rerank.py, llm.py, vectorstore.py -> config.py
```

## 5.3 Settings (`.env`)

Add these lines to the end of your `backend\.env` (your keys stay as they
are):

```
# ---- API server (Phase 5) ----
CORS_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
MAX_UPLOAD_MB=5
MAX_QUESTION_CHARS=2000
QUERIES_PER_MINUTE=8
```

| Setting | Default | What it does |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Browser addresses allowed to call the API |
| `MAX_UPLOAD_MB` | `5` | Bigger files get `413 File too large` |
| `MAX_QUESTION_CHARS` | `2000` | Longer questions get `422` |
| `QUERIES_PER_MINUTE` | `8` | Questions allowed per 60 s before a `429`. `0` turns it off (only with `RERANKER_PROVIDER=none` or a paid Cohere key) |

`.env` is read once when the server starts. After you change it, stop the
server (`Ctrl+C`) and start it again. `--reload` only watches `.py` files.

## 5.4 Run it

**Install the new packages** (once):

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Window 1: start the server** and leave it running:

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

You should see:

```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

**Window 2: run the demo.** Phase 3's sample files must exist in
`backend\sample_docs` (`python scripts\phase3_demo.py` creates them).

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
python scripts\phase5_demo.py
```

What the demo does, through the API only:

1. `GET /api/health`: the server is up and shows its models and limits.
2. `POST /api/ingest/file`: uploads the 2 sample files.
3. `POST /api/ingest/text`: adds a short pasted note about a team lunch.
4. `GET /api/sources`: lists every document and its chunk count.
5. `POST /api/query`: asks 3 questions: refunds, the team lunch (only in
   the pasted note), and France (not in any document).
6. Sends a `.png`, an empty question and an unknown delete, to show the
   error messages.
7. `DELETE /api/sources/pasted-team-lunch-note`: removes the note again.

It asks only 3 questions, so it stays under the Cohere limit. Wait a minute
before running it twice in a row.

**Then open the web page**: <http://127.0.0.1:8000>

1. Drop `backend\sample_docs\refund-policy.md` (or any `.pdf`, `.md`,
   `.txt`) on the upload box. It appears under **Documents in Qdrant**.
2. Ask `How long do card refunds take?` and press **Ask** (or `Ctrl+Enter`).
3. Click a blue `1` in the answer: the page jumps to source `[1]` and
   opens its chunk text.
4. Use the drop-down next to **Ask** to search only one document.
5. Click **Delete** next to a document to remove it from Qdrant.

**And the API docs page**: <http://127.0.0.1:8000/docs>. Open
`POST /api/query`, click **Try it out**, put
`{"question": "Can I bring my dog?"}` in the box and click **Execute**.
You get the same JSON the web page uses.

## 5.5 Expected output (your numbers and wording will differ)

```
=== 1. GET /api/health ==========================================
  status ok, LLM gemini / gemini-3.8-flash, reranker rerank-v3.5
  limits: {'max_upload_mb': 5, 'queries_per_minute': 8}

=== 2. POST /api/ingest/file  (upload the sample files) =========
  refund-policy.md: 5 chunks, 353 tokens, 1.2 s
  office-handbook.txt: 1 chunks, 249 tokens, 0.6 s

=== 3. POST /api/ingest/text  (a pasted note) ===================
  stored as source 'pasted-team-lunch-note' (1 chunk)

=== 4. GET /api/sources =========================================
    1 chunks  office-handbook.txt
    1 chunks  pasted-team-lunch-note
    5 chunks  refund-policy.md
  total: 7 chunks

=== 5. POST /api/query ==========================================

Q: "How long do card refunds take, and how do I ask for one?"
A: Card refunds take 5 to 10 working days to appear on your statement [1].
   To ask for one, email billing@northwind.example or open a ticket from
   Settings, then Billing, then Request refund [2].
   *[1] refund-policy.md > Processing time  (rerank 0.7xx)
   *[2] refund-policy.md > How to request a refund  (rerank 0.6xx)
    [3] ...
   grounded=True, citations=[1, 2], total 2400 ms, cost $0.002000

Q: "How much does the company pay for the team lunch?"
A: The company pays for the team lunch up to 25 euros per person [1].
   *[1] pasted-team-lunch-note > Team lunch  (rerank 0.8xx)
   grounded=True, citations=[1], total 2100 ms, cost $0.002000

Q: "What is the capital of France?"
A: I cannot answer this based on the provided text.
   grounded=False, citations=[], total 600 ms, cost $0.002000

=== 6. Errors come back as clear messages =======================
  upload photo.png      -> 415 photo.png: unsupported file type. Use .txt, .md, .markdown, .pdf
  empty question        -> 422 (validation error from FastAPI)
  delete unknown source -> 404 No document called 'does-not-exist.md'

=== 7. DELETE /api/sources/pasted-team-lunch-note ===============
  {'deleted': 'pasted-team-lunch-note', 'chunks_removed': 1}
  sources now: ['office-handbook.txt', 'refund-policy.md']
```

Meanwhile, window 1 logs one line per request, for example
`INFO query 2400 ms, grounded=True: 'How long do card refunds take...'`.

## 5.6 Success criteria

Phase 5 is done when all of these are true:

- [ ] `uvicorn app.main:app --reload` starts with no errors, and
      <http://127.0.0.1:8000/api/health> shows `"status": "ok"`.
- [ ] `python scripts\phase5_demo.py` runs to the end: the team lunch
      question is answered from `pasted-team-lunch-note` with a `[1]`
      citation, and France gets **"I cannot answer this based on the
      provided text."**
- [ ] Step 6 shows `415`, `422` and `404`, not a crash or a `500`.
- [ ] In the web page you can upload a file of your own (a PDF works),
      see it in the list, ask about it and get a cited answer.
- [ ] Clicking a citation badge opens the matching source, and the
      **Metrics** card shows time per step (`generate` biggest), tokens and cost.
- [ ] Asking 9 questions within one minute gives a yellow
      **"429: Too many questions ... Try again in N s"** message instead of
      a Cohere error. (Optional, since it uses up your Cohere minute.)
- [ ] Deleting a document in the page removes it from the list, and
      questions about it now get "cannot answer".
- [ ] `git status` doesn't list `.env`. Then commit:

```powershell
cd D:\Project\mini-rag
git add .
git commit -m "Phase 5: FastAPI endpoints and web page"
git push
```

## 5.7 Try it yourself

- Upload `refund-policy.md`, edit it in Notepad (delete a section), and
  upload it again. The upload message says how many old chunks were removed,
  and the chunk count in the list goes down.
- Paste text with the same title twice. It replaces the first one instead of
  adding a copy.
- In `/docs`, call `POST /api/query` with `"top_n": 1`, then `"top_n": 6`,
  and compare the `sources` and `tokens.prompt`.
- Set `QUERIES_PER_MINUTE=2` in `.env`, restart the server and ask 3 quick
  questions in the page. Put it back to 8.
- Stop the server and reload the page: the header says
  "API not reachable". Start it again and reload.

## 5.8 If something fails

| Error | Fix |
|-------|-----|
| `uvicorn` is not recognized | The venv isn't active, or the packages aren't installed. Activate it and run `pip install -r requirements.txt`. |
| `Error loading ASGI app. Could not import module "app.main"` | You're not in the `backend` folder, or `main.py` isn't in `backend\app\`. |
| `ImportError: cannot import name 'SUPPORTED'` (or another name) | One of the Phase 3/4 files is old. Make sure `loaders.py`, `ingest.py`, `query.py`, `llm.py`, `rerank.py` are the latest versions. |
| `Form data requires "python-multipart"` | Run `pip install -r requirements.txt`. |
| `[WinError 10048] ... only one usage of each socket address` | Port 8000 is taken (an old server still running?). Close it, or run `uvicorn app.main:app --reload --port 8001` and use that port everywhere (`python scripts\phase5_demo.py --url http://127.0.0.1:8001`). |
| The page shows `{"message": "API is running. Put the web page at ..."}` | `index.html` isn't at `D:\Project\mini-rag\frontend\index.html`. Check the folder name and that it's next to `backend`. |
| `500 GEMINI_API_KEY is not set in backend/.env` (or another key) | Add the key to `backend\.env`, then stop and restart the server. |
| `429 Too many questions ... (QUERIES_PER_MINUTE)` | Our own limit doing its job. Wait the seconds it says. |
| `429 Query: a free-tier rate limit was hit (TooManyRequestsError)` | Cohere's or Gemini's own limit. Wait a minute. Lower `QUERIES_PER_MINUTE`, or set `RERANKER_PROVIDER=none` for a while. |
| `502 Ingest failed: ...` or `502 Query failed: ...` | A provider error. Window 1 shows the full traceback. A Qdrant timeout often means the free cluster was suspended: resume it in the Qdrant dashboard. |
| `400 ... no text found. Scanned PDFs ...` | That PDF is images of text. Use a PDF with selectable text. |
| `413 ... larger than 5 MB` | Raise `MAX_UPLOAD_MB` in `.env` and restart, or split the file. |
| Changed `.env` but nothing changed | Restart the server. `--reload` doesn't watch `.env`. |
| The page loads but uploads/questions fail with `Failed to fetch` | The server stopped. Look at window 1 for the error, and start it again. |

## 5.9 What's next

The plan for Phase 6: deploy the API and the page so it works from any
browser, not just your computer, and add an evaluation set that checks
answers and citations automatically.
