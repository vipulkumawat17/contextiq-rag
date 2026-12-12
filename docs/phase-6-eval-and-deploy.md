# Phase 6: Check the answers automatically, then put it online

Goal: two things.

1. **Evaluation and tests.** A gold set of 13 questions with known right
   answers gets scored automatically: did search find the right file, did
   the answer cite it, does it contain the right facts, and does it say
   "cannot answer" when the documents don't cover the question? Next to
   that, 33 offline tests check the code itself in about 3 seconds, with
   no keys and no cost, and GitHub runs them on every push.
2. **Deployment.** The API and the web page run on **Render**'s free plan
   at `https://<name>.onrender.com`, so they work from any browser and
   phone. A password keeps strangers from using up your free quotas.

All commands are for **PowerShell**, run from `D:\Project\mini-rag\backend`
with the virtual env active, unless a step says otherwise.

---

## 6.1 The ideas, in plain words

- **Evaluation ("eval")**: running a fixed list of questions with known
  answers through the whole pipeline and scoring the results. Without it,
  "I changed `RERANK_TOP_N` and it feels better" is a guess. With it you
  get "11/13 before, 13/13 after".
- **Gold set**: that fixed list (`eval\gold.json`). Each case says which
  file the answer must come from (`expected_source`) and which words must
  be in it (`must_include`). `"3|three"` means either word is fine,
  because the LLM words things differently each time.
- **What gets measured**, from the first step to the last:

  | Check | What it means | If it fails, look at |
  |---|---|---|
  | Retrieval | The right file is in the passages sent to the LLM | Chunking, `RETRIEVE_TOP_K`, `RERANK_MIN_SCORE` |
  | Citations | The answer cites that file with `[n]` | The prompt in `llm.py` |
  | Answer content | The `must_include` words are in the answer | The prompt, the model, or the gold set itself |
  | False refusal | It said "cannot answer" although the answer was there | `RERANK_MIN_SCORE` too high |
  | Refusal | It said "cannot answer" for a question the files don't cover | If it answered anyway, that's a **hallucination** |

- **Latency p95**: 95% of the questions were answered faster than this.
  The median says what's normal, p95 says how bad the slow ones are.
- **Unit tests (pytest)**: small automatic checks of the code, not of the
  LLM. They swap Gemini, Cohere and Qdrant Cloud for **fakes**: an
  in-memory Qdrant, a word-hash "embedder" and a pretend LLM. So they are
  fast, free, give the same result every time, and run without keys.
- **Eval vs tests**: tests ask "does the code do what I wrote?" (every
  change, seconds, free). The eval asks "are the answers good?" (after
  changing settings or prompts, about 2 minutes, uses 13 Cohere calls).
- **CI (Continuous Integration)**: GitHub runs the tests on its own
  computer after every `git push` (GitHub Actions). A green tick means
  they passed. Render waits for that tick before deploying.
- **Deploy**: running the app on a server that is always on the internet.
  **Render** reads `render.yaml` from your repo, installs
  `requirements.txt`, starts uvicorn, and gives you an `https://` address.
- **Environment variables**: on Render there is no `.env` file (it must
  never go to GitHub). You type the same names and values into Render's
  dashboard instead. `config.py` reads both: environment variables win
  over `.env`.
- **Free plan sleep**: a free Render server stops after 15 minutes without
  visits and takes about a minute to wake up on the next visit. Your
  documents are safe: they live in Qdrant Cloud, not on Render.
- **APP_PASSWORD**: once the app is public, anyone who finds the address
  could upload, delete, and use up your Gemini and Cohere free tiers.
  With `APP_PASSWORD` set, every `/api/...` call except `/api/health`
  needs the header `X-App-Password`, or gets `401`. The page shows a
  password box and remembers the password in that browser.

## 6.2 Files in this phase

Copy each file to the exact path shown. `NEW` = a new file, `CHANGED` =
replace your whole file with the new version.

| Path | | What it is |
|------|---|------------|
| `D:\Project\mini-rag\backend\eval\gold.json` | NEW | 13 questions: 10 answerable, 3 not in the documents |
| `D:\Project\mini-rag\backend\eval\run_eval.py` | NEW | Asks every question through the API, scores it, saves and compares results |
| `D:\Project\mini-rag\backend\tests\__init__.py` | NEW | Empty file that makes `tests` a package |
| `D:\Project\mini-rag\backend\tests\conftest.py` | NEW | The fakes: in-memory settings, fake embedder, fake LLM |
| `D:\Project\mini-rag\backend\tests\test_chunking.py` | NEW | 7 tests: chunk sizes, overlap, sections, stable ids |
| `D:\Project\mini-rag\backend\tests\test_answers.py` | NEW | 11 tests: citations, "cannot answer", loaders, re-ingest, the query pipeline |
| `D:\Project\mini-rag\backend\tests\test_api.py` | NEW | 15 tests: every endpoint, error codes, rate limit, password |
| `D:\Project\mini-rag\backend\pytest.ini` | NEW | Tells pytest where the tests and the `app` package are |
| `D:\Project\mini-rag\backend\requirements-dev.txt` | NEW | `requirements.txt` + `pytest` |
| `D:\Project\mini-rag\backend\app\config.py` | CHANGED | + `app_password` |
| `D:\Project\mini-rag\backend\app\main.py` | CHANGED | + password check on every endpoint but health, version 0.6.0, `password_required` in health |
| `D:\Project\mini-rag\backend\.env.example` | CHANGED | + `APP_PASSWORD=` |
| `D:\Project\mini-rag\frontend\index.html` | CHANGED | + password box in the header (only shown when the server wants one) |
| `D:\Project\mini-rag\render.yaml` | NEW | How Render builds and starts the app |
| `D:\Project\mini-rag\.github\workflows\tests.yml` | NEW | GitHub Actions: run pytest on every push |

`render.yaml` and `.github` go in the **repo root**, next to `backend`,
not inside it. `.github` starts with a dot. In File Explorer, create it
with `mkdir` in PowerShell if Explorer refuses the name:

```powershell
cd D:\Project\mini-rag
mkdir .github\workflows
```

The layout after this phase:

```
D:\Project\mini-rag\
├── .github\
│   └── workflows\
│       └── tests.yml        NEW
├── render.yaml              NEW
├── backend\
│   ├── .env                 + APP_PASSWORD= (empty, see 6.3)
│   ├── .env.example         CHANGED
│   ├── pytest.ini           NEW
│   ├── requirements-dev.txt NEW
│   ├── app\
│   │   ├── config.py        CHANGED
│   │   ├── main.py          CHANGED
│   │   └── ...              (Phases 2 to 5, unchanged)
│   ├── eval\
│   │   ├── gold.json        NEW
│   │   ├── run_eval.py      NEW
│   │   └── results\         (created by the first eval run)
│   ├── tests\
│   │   ├── __init__.py      NEW (empty)
│   │   ├── conftest.py      NEW
│   │   ├── test_answers.py  NEW
│   │   ├── test_api.py      NEW
│   │   └── test_chunking.py NEW
│   ├── sample_docs\         (from Phase 3)
│   └── scripts\             (Phases 1 to 5, unchanged)
├── frontend\
│   └── index.html           CHANGED
└── docs\
    └── phase-6-eval-and-deploy.md
```

## 6.3 Settings (`.env`)

Add this to the end of your `backend\.env`, and **leave it empty** on your
computer:

```
# ---- Deployment (Phase 6) ----
APP_PASSWORD=
```

| Setting | Default | What it does |
|---|---|---|
| `APP_PASSWORD` | empty | Empty = no password. Set = every `/api/...` call except `/api/health` needs header `X-App-Password` with this value. Set it **only on Render** (step 6.7). |

If you set it locally too, the Phase 5 demo script stops working (it sends
no password), and the page asks for it.

## 6.4 Run the tests (no keys, no server)

Install pytest (once):

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

Run them:

```powershell
pytest
```

Expected output:

```
.................................                                        [100%]
33 passed in 3.05s
```

To see each test's name: `pytest -v`. To run one file: `pytest tests\test_api.py`.
To run tests whose name contains a word: `pytest -k password`.

If one fails, pytest prints the test's name, the line, and the values that
didn't match, for example:

```
FAILED tests/test_api.py::test_password_protects_everything_but_health
    assert 200 == 401
```

Try it once on purpose: in `app\llm.py`, change `NO_ANSWER` to
`"I don't know."`, run `pytest`, see what fails, then change it back.

## 6.5 Run the evaluation (local server)

It needs Phase 3's sample files in `backend\sample_docs`
(`python scripts\phase3_demo.py` creates them if they're missing).

**Window 1: the server**, as in Phase 5:

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

**Window 2: the eval:**

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
python eval\run_eval.py
```

What it does, through the API only:

1. `GET /api/health`: checks the server is up and records its settings.
2. `POST /api/ingest/file`: uploads `refund-policy.md` and
   `office-handbook.txt` (same file again = replaced, never duplicated).
3. `POST /api/query`: asks the 13 questions, **one every 8 seconds**, so it
   stays under `QUERIES_PER_MINUTE=8` and Cohere's ~10 calls a minute. It
   takes about 2 minutes. If it still gets a `429`, it waits the seconds
   the server says and tries again.
4. Prints a line per question and a score card.
5. Saves everything to `eval\results\eval-<date>-<time>.json` and, from
   the second run on, compares with the last run.

It uses 13 of Cohere's ~1000 trial calls a month. Don't run it in a loop.

Useful options:

| Option | What it does |
|---|---|
| `--only dogs,ceo-name` | Ask only these case ids |
| `--no-ingest` | Skip the upload (the files are already in Qdrant) |
| `--url https://...` | Another server, such as your Render address |
| `--password ...` | That server's `APP_PASSWORD` |
| `--pause 10` | Seconds between questions (default 8) |
| `--min-pass 0.9` | Pass rate below which it ends with exit code 1 (default 0.8) |

## 6.6 Expected eval output (your numbers and wording will differ)

```
=== 1. Server ===================================================
Checking http://127.0.0.1:8000 ... (a sleeping Render server takes about a minute to wake up)
  up after 0.1 s
  LLM gemini / gemini-3.8-flash, reranker rerank-v3.5, top_k 12 -> top_n 4, min_score 0.15

=== 2. Upload the gold set's documents ==========================
  refund-policy.md: 5 chunks (1.1 s)
  office-handbook.txt: 1 chunks (0.6 s)

=== 3. Ask 13 questions (one every 8 s, about 1.7 min) ==========
  [1/13] refund-window
  [2/13] card-refund-time
  ...
  [13/13] ceo-name

=== Results per question ========================================
PASS  refund-window          2310 ms  How many days do I have to ask for a full refund?
      A: You can ask for a full refund within 30 days of your first payment on any plan [1].
      cited: refund-policy.md
PASS  card-refund-time       2150 ms  How long do card refunds take to show up on my state...
      A: Card refunds take 5 to 10 working days to appear on your statement [1].
      cited: refund-policy.md
...
PASS  dogs                   1980 ms  Can I bring my dog to the office?
      A: Yes, well-behaved dogs are welcome on Fridays. Keep them on a lead in shared areas ... [1].
      cited: office-handbook.txt
...
PASS  capital-france          610 ms  What is the capital of France?
      A: I cannot answer this based on the provided text.
PASS  vacation-days          1720 ms  How many paid vacation days do employees get each year?
      A: I cannot answer this based on the provided text.
PASS  ceo-name               1650 ms  What is the name of Northwind's CEO?
      A: I cannot answer this based on the provided text.

=== Score card ==================================================
  Overall            13/13 (100%) passed
  Retrieval          right file reached the LLM   10/10 (100%)
  Citations          right file cited             10/10 (100%)
  Answer content     must_include found           10/10 (100%)
  False refusals     said 'cannot answer' wrongly 0
  Refusals           'cannot answer' when right   3/3 (100%)
  Latency            median 2050 ms, p95 2600 ms, max 2600 ms
                     median per step (ms): embed 310, retrieve 140, rerank 380, generate 1250
  Tokens             1150 prompt tokens per question on average
  Cost               $0.0260 for the whole run (estimate)

Saved eval\results\eval-20261212-151203.json
GOOD: pass rate 100% (target 80%)
```

A `FAIL` line always says why, for example:

```
FAIL  core-hours             2400 ms  What are the core hours when everyone must be online?
      A: Core hours are from ten in the morning to four in the afternoon [1].
      cited: office-handbook.txt
      why: missing ['10', '4']
```

That one is a fair answer that the gold set is too strict about. Fix the
gold set (`"must_include": ["10|ten", "4|four"]`), not the app. Read each
failure and decide which side is wrong.

The `capital-france` time is short because no chunk passed
`RERANK_MIN_SCORE`, so the LLM was skipped (Phase 4).

**Then see the comparison.** Change one setting in `.env`, for example
`RERANK_TOP_N=2`, restart the server (Ctrl+C, then start it again), wait a
minute, and run the eval again. The end of the output now has:

```
=== Compared with the last run (eval-20261212-151203.json) ======
  passed          13/13  ->  12/13
  median latency  2050 ms  ->  1900 ms
  settings that changed: retrieval
  bank-transfer-time: PASS -> FAIL
```

Put the setting back afterwards.

## 6.7 Put it online (Render)

**Before you start**: `git status` must not list `.env`. Your keys must
never reach GitHub.

**Step 1. Push the Phase 6 files to GitHub:**

```powershell
cd D:\Project\mini-rag
git status
git add .
git commit -m "Phase 6: eval set, tests, password, Render config"
git push
```

**Step 2. Check the tests ran on GitHub.** Open your repo on github.com,
then the **Actions** tab. A run called **tests** appears. After 1 to 2
minutes it shows a green tick. A red cross: click it, then **pytest**, to
see which test failed.

**Step 3. Create the Render service:**

1. Go to <https://render.com>, click **Get Started**, and sign up with
   **GitHub**. Allow Render to see your `mini-rag` repo. No card is needed
   for the free plan.
2. In the dashboard click **New**, then **Blueprint**.
3. Pick the `mini-rag` repo. Render finds `render.yaml` and shows one web
   service called `mini-rag`.
4. Render asks for the 5 secret values. Copy them from your
   `backend\.env`:

   | Key | Value |
   |---|---|
   | `QDRANT_URL` | same as in `.env` (with the `:6333`) |
   | `QDRANT_API_KEY` | same as in `.env` |
   | `GEMINI_API_KEY` | same as in `.env` |
   | `COHERE_API_KEY` | same as in `.env` |
   | `APP_PASSWORD` | a **new** password you make up, such as 4 random words |

5. Click **Deploy Blueprint** (the button may be called **Apply**).

If you changed any other setting in your own `.env` (say `LLM_MODEL` or
`RERANK_MIN_SCORE`), add it too: open the service, then **Environment**,
then **Add Environment Variable**. Everything else uses the defaults in
`config.py`, which match `.env.example`.

**Step 4. Wait for "Live".** Open the service and its **Logs**. The first
build takes 3 to 5 minutes. At the end you should see:

```
==> Running 'cd backend && uvicorn app.main:app --host 0.0.0.0 --port $PORT'
INFO:     Uvicorn running on http://0.0.0.0:10000 (Press CTRL+C to quit)
INFO:     Application startup complete.
==> Your service is live 🎉
```

The address is at the top of the page, like
`https://mini-rag-a1b2.onrender.com`.

**Step 5. Use it from the browser** (try your phone too):

1. Open `https://mini-rag-XXXX.onrender.com/api/health`. It shows
   `"status": "ok"`, `"version": "0.6.0"` and `"password_required": true`.
2. Open `https://mini-rag-XXXX.onrender.com`. The header shows a
   **Password** box. Type your `APP_PASSWORD` and click **Save**.
3. **Documents in Qdrant** lists the same files as on your computer,
   because both use the same Qdrant cluster.
4. Ask `How long do card refunds take?` and get a cited answer.

**Step 6. Run the eval against Render** (window 2, local server not needed):

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
python eval\run_eval.py --url https://mini-rag-XXXX.onrender.com --password "YOUR-APP-PASSWORD" --no-ingest
```

If the server was asleep, step 1 says `up after 50.3 s`. The score
should match your local run. The latency is usually a bit higher.

**From now on**, every `git push` runs the tests, and when they pass,
Render deploys the new version by itself (`autoDeployTrigger: checksPass`).
Under the service's **Events** you see each deploy.

## 6.8 Success criteria

Phase 6 is done when all of these are true:

- [ ] `pytest` shows **33 passed**, with no keys needed.
- [ ] `python eval\run_eval.py` runs to the end against your local server
      with a pass rate of **at least 80%**, and you read every `FAIL` and
      decided whether the app or the gold set was wrong.
- [ ] Running it twice shows the **Compared with the last run** block.
- [ ] On GitHub, the **Actions** tab shows a green tick for your last push.
- [ ] `https://<your-app>.onrender.com/api/health` shows `"status": "ok"`
      and `"password_required": true`.
- [ ] Without the password, the page's document list says
      **"401: Wrong or missing password"**. With it, you can upload, ask
      and delete, also from your phone.
- [ ] `python eval\run_eval.py --url https://<your-app>.onrender.com --password ... --no-ingest`
      gives about the same score as locally.
- [ ] `git status` doesn't list `.env`, and the Render dashboard (not
      GitHub) is the only other place your keys are.

Then commit the eval results as a record of this baseline:

```powershell
cd D:\Project\mini-rag
git add backend\eval\results
git commit -m "Phase 6: first eval baseline"
git push
```

## 6.9 Try it yourself

- Add 3 questions about a PDF of your own to `gold.json` (put the PDF in
  `backend\sample_docs` and its name in `"docs"`). Questions that need
  two sections at once are the hardest.
- Set `RERANK_MIN_SCORE=0.6`, restart, re-run the eval. Watch **False
  refusals** go up. Then try `0.0` and watch whether the unanswerable
  questions still pass.
- Set `RERANKER_PROVIDER=none`, restart, re-run. How much does Cohere's
  reranker add to the score, and how much time does it cost?
- In `/docs` on Render, click **Authorize**, enter the password, and call
  `POST /api/query` from there.
- Leave Render alone for 20 minutes, then time how long the page takes to
  open. That's the free plan waking up.

## 6.10 If something fails

| Error | Fix |
|-------|-----|
| `pytest` is not recognized | Run `pip install -r requirements-dev.txt` with the venv active. |
| `ModuleNotFoundError: No module named 'app'` in pytest | You're not in the `backend` folder, or `pytest.ini` isn't in `backend\`. |
| `ImportError: cannot import name 'make_settings'` | `tests\conftest.py` is missing or old. |
| A test about chunk sizes or overlap fails | One of the Phase 3 files (`chunking.py`, `tokens.py`) is not the latest version. |
| `test_password_...` fails with `200 == 401` | `main.py` is still the Phase 5 version. |
| Eval: `...sample_docs\refund-policy.md is missing` | Run `python scripts\phase3_demo.py` once. |
| Eval: `The API did not answer` | Start the server in window 1, or check the `--url`. |
| Eval: `401: the server needs a password` | Add `--password "..."`. If it's your local server, `APP_PASSWORD` in `.env` should be empty: empty it and restart the server. |
| Eval: many `429, waiting ...` lines | Normal now and then. If every question waits, use `--pause 12`, or wait a minute before you start (another run or the page used up the minute). |
| Eval: every answer is `502 Query failed` | A provider problem. Window 1 shows the full error. A Qdrant timeout often means the free cluster was suspended: resume it in the Qdrant dashboard. |
| GitHub Actions: no run appears | `tests.yml` must be in `D:\Project\mini-rag\.github\workflows\` (repo root, with the dot). Check on github.com that the folder is there. |
| GitHub Actions: red cross | Click the run, then **pytest**, and read the failing test. Run `pytest` locally, fix, push again. |
| Render: `No render.yaml found` | It must be in the repo root (`D:\Project\mini-rag\render.yaml`), committed and pushed. |
| Render build: `Could not open requirements file` | The build command expects `backend\requirements.txt`. Check the folder name is exactly `backend`. |
| Render logs: `GEMINI_API_KEY is not set in backend/.env` (or another key) | That variable is missing in Render: service, **Environment**, add it, **Save, rebuild and deploy**. |
| Render page: `{"message": "API is running. Put the web page at ..."}` | `frontend\index.html` isn't committed. `git add frontend`, commit, push. |
| Render: deploy stays at "Waiting for checks" | The GitHub tests haven't passed for that commit. Fix them, or set **Auto-Deploy** to **On Commit** in the service settings. |
| Render: first visit shows a loading page for a minute | The free plan was asleep. Normal. |
| Render: `Collection 'mini_rag' stores 768-dim vectors but EMBEDDING_DIM=...` | You set `EMBEDDING_DIM` differently on Render. Make it the same as your `.env`. |
| Page on Render keeps saying 401 after Save | The password has a typo, or has spaces at the start or end. Change it in Render's **Environment** if you forgot it (that restarts the server). |

## 6.11 What's next

The plan for Phase 7: make the answers better and cheaper using the eval
as the judge, for example answers that stream in word by word, a hybrid
search that also matches exact words (names, codes), and a small cache for
repeated questions, each change measured with `run_eval.py` before it
stays.
