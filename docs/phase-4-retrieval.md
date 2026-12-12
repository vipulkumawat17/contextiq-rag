# Phase 4: Retrieval, rerank and cited answers

Goal: ask a question in plain English and get a short answer that only uses
your documents, with `[1]`-style citations pointing at the chunks it used.
If the documents don't contain the answer, say so instead of guessing. Every
answer also reports how long each step took, how many tokens it used and
what it cost.

All commands are for **PowerShell**, run from `D:\Project\mini-rag\backend`
with the virtual env active.

---

## 4.1 The ideas, in plain words

The query pipeline has 5 steps:

```
question
  -> 1. embed      Gemini turns the question into a 768-number vector
  -> 2. retrieve   Qdrant returns the 12 closest chunks (cosine)
  -> 3. rerank     Cohere re-scores those 12 and keeps the best 4
  -> 4. filter     drop chunks with rerank score < 0.15 (off-topic)
  -> 5. generate   the LLM writes the answer from those chunks, with [n] citations
```

- **Why retrieve 12 and keep 4?** Vector search is fast but rough: the
  question and each chunk were turned into vectors *separately*, so a chunk
  can rank high just for using similar words. A **reranker** reads the
  question and the chunk *together* and scores how well the chunk answers
  it (0 to 1). It is too slow to run on every chunk in the database, so we
  let vector search pick 12 candidates and the reranker choose the best 4.
  Sending only 4 chunks to the LLM keeps the prompt small, cheap and focused.
- **Vector score vs rerank score**: the vector score is cosine similarity
  (closeness of two vectors). The rerank score is Cohere's relevance score.
  They are on different scales, so only compare scores of the same kind.
- **Grounding**: the LLM is told to use *only* the numbered passages, never
  its own knowledge. This is what stops it from making things up.
- **Citations**: the passages go to the LLM numbered `[1]` to `[4]`, each with
  its source and section. The model puts `[n]` after every sentence. Our code
  then removes any number that doesn't exist (a made-up `[7]`) and marks
  which passages were really cited.
- **The "cannot answer" fallback** happens in two places:
  1. **Before the LLM**: if no chunk scores at least `RERANK_MIN_SCORE`
     (0.15), nothing is relevant. We return
     `I cannot answer this based on the provided text.` and skip the LLM call,
     which is faster and free.
  2. **Inside the LLM**: if the chunks are on-topic but don't hold the answer
     (for example "Who is the CEO?"), the prompt tells the model to reply
     with that exact sentence.
- **Telemetry** (measuring the pipeline):
  - **Latency**: milliseconds per step (`embed`, `retrieve`, `rerank`,
    `generate`) and in total. The LLM is almost always the slowest step.
  - **Tokens**: `prompt` (what we sent the LLM) and `completion` (what it
    wrote, including Gemini's hidden "thinking" tokens, which are billed).
  - **Cost**: tokens times the prices in `.env`, plus a fixed price per
    rerank call. On free tiers the real cost is 0; the prices show what it
    *would* cost on a paid plan.

## 4.2 Files in this phase

```
backend\
├── .env / .env.example     + pipeline knobs and prices
├── app\
│   ├── config.py           + reranker, LLM, top_k/top_n/min score, prices
│   ├── telemetry.py        NEW  Timer: milliseconds per step
│   ├── rerank.py           NEW  Reranker: Cohere rerank-v3.5 (or none)
│   ├── llm.py              NEW  prompt, numbered context, citations, Generator (Gemini or Groq)
│   └── query.py            NEW  answer_question(): the whole pipeline
└── scripts\
    └── phase4_demo.py      NEW  the hands-on demo
```

`requirements.txt` doesn't change: `cohere`, `groq` and `google-genai` were
added in Phase 1.

Who imports whom (arrows point to what a file imports):

```
phase4_demo.py -> query.py -> llm.py       -> config.py
                           -> telemetry.py
                           -> tokens.py
                           -> vectorstore.py
               -> rerank.py -> config.py
               -> embeddings.py, ingest.py, loaders.py   (from Phases 2 and 3)
```

`query.py` gets the embedder, reranker and LLM passed in as arguments
instead of creating them. That makes it easy to test with fake ones and lets
Phase 5's API create them once and reuse them for every request.

## 4.3 Settings (`.env`)

| Setting | Default | What it does |
|---|---|---|
| `RERANKER_PROVIDER` | `cohere` | `none` skips Cohere and keeps the vector order |
| `RERANK_MODEL` | `rerank-v3.5` | Cohere's reranker |
| `LLM_PROVIDER` | `gemini` | or `cohere` (uses `COHERE_API_KEY`, `LLM_MODEL=` a `command-...` model) or `groq` |
| `LLM_MODEL` | `gemini-3.8-flash` | the model that writes the answer |
| `LLM_TEMPERATURE` | `0.1` | low = stick closely to the text |
| `RETRIEVE_TOP_K` | `12` | candidates from vector search |
| `RERANK_TOP_N` | `4` | chunks kept after rerank and sent to the LLM |
| `RERANK_MIN_SCORE` | `0.15` | below this, a chunk counts as off-topic |
| `LLM_PRICE_IN_PER_M` / `LLM_PRICE_OUT_PER_M` | `0` | USD per million prompt / completion tokens |
| `EMBED_PRICE_PER_M` | `0` | USD per million embedding tokens |
| `RERANK_PRICE_PER_1K_SEARCHES` | `2.0` | USD per 1000 rerank calls (Cohere's listed price) |

Prices change. Check the provider's pricing page before you quote a cost.

## 4.4 Run it

Phase 3's sample files must exist in `backend\sample_docs` (the Phase 3
demo creates them). If they aren't in Qdrant, this demo ingests them.

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
python scripts\phase4_demo.py
```

Ask your own questions (each one in quotes):

```powershell
python scripts\phase4_demo.py "Can I work from home on Fridays?" "Are refunds paid in my currency?"
```

What the demo does:

1. Checks the 2 sample documents are in the collection.
2. Shows the 12 vector-search hits next to the 4 reranked ones, with each
   chunk's old position, so you can see the reranker reorder them.
3. Answers 3 questions with citations, sources, timings, tokens and cost.
4. Asks 2 questions the documents can't answer, to show both fallbacks.

## 4.5 Expected output (your numbers and wording will differ)

```
=== 2. Vector search (top 12) vs rerank (top 4) =================
Q: "How long until I see my money back on my card?"

  Vector search order (cosine score):
    1. 0.7xx  [refund-policy.md > Processing time]  ## Processing time ...
    2. 0.6xx  [refund-policy.md > Eligibility]  ...
    ...
  After rerank (relevance 0 to 1), only the best 4:
    1. 0.8xx  [refund-policy.md > Processing time]  (was #1)
    2. 0.1xx  [refund-policy.md > How to request a refund]  (was #3)
    ...

=== 3. Answers with citations ===================================
Q: "How long do card refunds take, and how do I ask for one?"
A: Card refunds take 5 to 10 working days to appear on your statement [1].
   To ask for one, email billing@northwind.example or open a ticket from
   Settings, then Billing, then Request refund [2].
   Sources:
   *[1] refund-policy.md > Processing time  (rerank 0.7xx, vector 0.7xx)
   *[2] refund-policy.md > How to request a refund  (rerank 0.6xx, vector 0.6xx)
    [3] ...
   (* = cited in the answer)
   Time:   2400 ms  (embed 350, retrieve 150, rerank 300, generate 1600)
   Tokens: prompt 900, completion 250, question ~14
   Cost:   $0.002000  (llm 0.000000, rerank 0.002000, embed 0.000000)

=== 4. Questions the documents can't answer =====================
Q: "What is the capital of France?"
A: I cannot answer this based on the provided text.
   Retrieved 6 chunks, none passed RERANK_MIN_SCORE=0.15 (...). The LLM was not called.
```

The tests that matter:

- In step 2, the `Processing time` chunk ends up **first after rerank**.
- Each answer in step 3 has **[n] citations**, and the cited sources are the
  right sections (refunds from `refund-policy.md`, dogs and home working
  from `office-handbook.txt`).
- Step 4 answers **"I cannot answer this based on the provided text."** for
  both questions. The France question should say "The LLM was not called".
  The CEO question may get past the score filter and be refused by the LLM
  instead; both are correct.
- Every answer shows a **Time** line where `generate` is the biggest number.

## 4.6 Try it yourself

- Set `RERANKER_PROVIDER=none` in `.env` and run again. Compare which
  chunks get picked and how the answers change. Put it back to `cohere`.
- Set `RERANK_MIN_SCORE=0.6` and ask the dog question. Too strict a filter
  turns good questions into "cannot answer". Then try `0.0` with the France
  question: now the LLM gets called and has to refuse on its own.
- Set `RERANK_TOP_N=1`. Answers that need two sections (the refund question
  above) lose half their content.
- Put Gemini's paid-tier prices into `LLM_PRICE_IN_PER_M` and
  `LLM_PRICE_OUT_PER_M` and watch the cost line change.
- Ingest your own PDF with the Phase 3 demo and ask about it here.

## 4.7 If something fails

| Error | Fix |
|-------|-----|
| `COHERE_API_KEY is not set` | Add your Cohere key to `backend\.env`. |
| `TooManyRequestsError` or `429` from Cohere | Trial keys allow about 10 rerank calls a minute. Wait a minute and rerun, or set `RERANKER_PROVIDER=none` for now. |
| `429 RESOURCE_EXHAUSTED` from Gemini | Free-tier limit. Wait a minute and run again. If it says `limit: 0`, that model has no free tier: pick another `LLM_MODEL`, or set `LLM_PROVIDER=cohere`. |
| `503 UNAVAILABLE` from Gemini | Google's servers are busy. `with_retry()` in `llm.py` waits and retries 3 times; if it still fails, rerun later or switch model. |
| `404 ... model not found` from Gemini | `LLM_MODEL` is wrong. Check the model name in Google AI Studio and fix `.env`. |
| `ModuleNotFoundError: app.query` | `query.py` isn't in `backend\app\`, or the file name has a typo. |
| `ImportError: cannot import name 'is_no_answer'` | `llm.py` is an old or partial paste. Replace the whole file. |
| Every question says "cannot answer" | Look at the `best rerank scores` line. If they're all low, the collection may be empty: run `python scripts\phase3_demo.py`. If they're just under 0.15, lower `RERANK_MIN_SCORE` a little. |
| Empty answer from Gemini | Rerun. If it keeps happening, try another `LLM_MODEL` or `LLM_PROVIDER=groq`. |

## 4.8 What's next

Phase 5 wraps `ingest_document()` and `answer_question()` in FastAPI
endpoints, and builds a simple web page to upload files, ask questions, and
see the sources and metrics.
