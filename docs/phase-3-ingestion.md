# Phase 3: Ingestion and chunking

Goal: turn real files (.txt, .md, .pdf) into chunks of about 1000 tokens,
store them in Qdrant with useful metadata, and make re-uploads replace the
old version cleanly instead of adding duplicates.

All commands are for **PowerShell**, run from `D:\Project\mini-rag\backend`
with the virtual env active.

---

## 3.1 The ideas, in plain words

- **Ingestion**: the 4 steps that get a file into the vector DB:
  **load** (file to text), **chunk** (text to pieces), **embed** (pieces to
  vectors), **store** (upsert into Qdrant).
- **Token**: the unit models read text in, about 3/4 of a word.
  1000 tokens is roughly 750 words, about 1.5 pages. We count with
  `tiktoken` (`cl100k_base`), which is close enough to Gemini's count.
- **Why chunk?** One vector for a whole 30-page PDF would blur every topic
  together. Small chunks give focused vectors, so search can find the one
  paragraph that answers the question, and Phase 4 only sends the best few
  chunks to the LLM.
- **Chunk size 1000, overlap 150**: each chunk has at most 1000 tokens. The
  next chunk repeats the last ~150 tokens of the previous one, so a sentence
  cut at the border is still complete in one of them.
- **Recursive splitting**: we cut at the nicest place available: between
  paragraphs first, then lines, then sentences, then words.
- **Sections**: a chunk never crosses a markdown heading (`#`, `##`, ...), and
  each chunk remembers its heading in `section`. For PDFs, each page is a
  section (`Page 1`, `Page 2`, ...). Because of this, a short section becomes
  a short chunk. That's fine: it makes citations more precise.
- **Metadata (payload)** stored with every chunk:

  | Field         | Example                          | Used for                           |
  |---------------|----------------------------------|------------------------------------|
  | `source`      | `refund-policy.md`               | which file; filter and re-upload   |
  | `title`       | `Northwind Software Refund Policy` | a friendly name in answers       |
  | `section`     | `Processing time` or `Page 3`    | where in the file                  |
  | `chunk_index` | `0, 1, 2, ...`                   | position in the file; the id       |
  | `text`        | the chunk itself                 | shown to the LLM and the user      |
  | `token_count` | `412`                            | stats and cost estimates           |

- **Deterministic ids**: a chunk's id is `uuid5(source + "::" + chunk_index)`.
  Upload `refund-policy.md` again and chunk 0 gets the same id as before,
  so the upsert **overwrites** it. (Phase 2 built ids from the text. Here we
  use the position, because an edited file has different text but must
  still replace the old version.)
- **Stale chunks**: if the new version of a file is shorter (say 3 chunks
  instead of 5), chunks 3 and 4 of the old version would stay behind. After
  every upsert we delete this source's chunks with `chunk_index >= new count`.
  That's why the collection needs the `chunk_index` payload index from Phase 2.

## 3.2 Files in this phase

```
backend\
├── requirements.txt        + pypdf, tiktoken
├── .env.example            + CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS
├── app\
│   ├── config.py           + chunk_size_tokens, chunk_overlap_tokens
│   ├── tokens.py           NEW  count_tokens()
│   ├── chunking.py         NEW  split_sections(), chunk_text(), build_chunks()
│   ├── loaders.py          NEW  load_file(), load_bytes() for .txt .md .pdf
│   ├── ingest.py           NEW  ingest_document(): chunk -> embed -> upsert -> delete stale
│   └── vectorstore.py      CHANGED  batched upsert, count(source), delete_from(), list_sources()
├── sample_docs\            created by the demo (2 small files)
└── scripts\
    └── phase3_demo.py      NEW  the hands-on demo
```

Who imports whom (arrows point to what a file imports). No file imports
`ingest.py` or a script, which is how we avoid circular imports:

```
phase3_demo.py -> ingest.py -> chunking.py -> tokens.py
                            -> loaders.py  -> chunking.py
                            -> vectorstore.py -> config.py
               -> embeddings.py -> config.py
```

## 3.3 Run it

```powershell
cd D:\Project\mini-rag\backend
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\phase3_demo.py
```

To also ingest your own files, add their paths (quotes if they have spaces):

```powershell
python scripts\phase3_demo.py "D:\Docs\some-report.pdf" "D:\Docs\notes.md"
```

What the demo does:

1. Writes `refund-policy.md` and `office-handbook.txt` into `backend\sample_docs`.
2. Counts the tokens in one sentence.
3. Chunks the handbook with tiny chunks (100 tokens, 30 overlap) and shows the shared text.
4. Chunks every file for real (1000 / 150) and prints one chunk's metadata.
5. Ingests all files into `mini_rag`.
6. Ingests them again. The point count stays the same.
7. Ingests a test file, then a shorter version of it. The leftover chunks are deleted.
8. Searches 2 questions and shows `[source > section]` for each hit.

## 3.4 Expected output (your numbers will differ a little)

```
=== 3. Tiny chunks (100 tokens, 30 overlap) to SEE the overlap ==
  #0   9x tokens  Northwind Office Handbook Opening hours. ...
  #1   9x tokens  ...
  Chunk #1 starts with text that is also the end of chunk #0:
  "...."  (2x tokens shared)

=== 4. Real chunking (1000 tokens, 150 overlap) =================
  refund-policy.md: title='Northwind Software Refund Policy', ~300 tokens -> 5 chunk(s)
  office-handbook.txt: title='office-handbook', ~230 tokens -> 1 chunk(s)

=== 5. Ingest into 'mini_rag' ===================================
  Points in collection: 6

=== 6. Ingest the same files again ==============================
  Points in collection: 6  (was 6: same ids -> overwritten)

=== 7. Re-upload a file that got shorter ========================
  Version 1: 3 or 4 chunks stored
  Version 2: 1 chunks stored, 2 or 3 old chunks deleted
  Chunks for shrink-test.txt in Qdrant now: 1

Q: "How long until I see my money back on my card?"
  1. 0.6xx  [refund-policy.md > Processing time] #3  ...
Q: "Can I bring my dog to work?"
  1. 0.6xx  [office-handbook.txt] #0  ...
```

The tests that matter:

- Step 6 shows the **same** count as step 5 (no duplicates).
- Step 7 ends with exactly **1** chunk for `shrink-test.txt` (stale chunks removed).
- Step 8 puts the **right file** first for each question.

Run the demo twice: the second run says "Found" for the sample files and the
count is still 6 (plus any files of your own).

To remove the sample chunks from `mini_rag`:

```powershell
python scripts\phase3_demo.py --cleanup
```

## 3.5 Try it yourself

- Edit `sample_docs\refund-policy.md` (add a `## Support hours` section), run
  the demo again, and watch the chunk count for that file change while the
  total has no duplicates.
- Ingest a PDF of your own and look at the `section` values (`Page 1`, ...).
- In `.env`, set `CHUNK_SIZE_TOKENS=300` and `CHUNK_OVERLAP_TOKENS=50`, run
  again, and compare the number of chunks. Put them back to 1000 / 150 after.
  (Re-ingesting with a different size is still clean: stale chunks are deleted.)
- Open Qdrant Cloud, then `mini_rag`, and look at a point's payload.

## 3.6 If something fails

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: pypdf` or `tiktoken` | Run `pip install -r requirements.txt` with the venv active. |
| `ImportError: ... circular import` | A file has another file's code in it. Each new file's first line is its docstring: `tokens.py` "Count tokens", `chunking.py` "Cut a document", `loaders.py` "Read .txt", `ingest.py` "Ingestion = load". `chunking.py` and `tokens.py` must never import `ingest` or `loaders`. |
| `Tokenizer: estimate (tiktoken unavailable)` | tiktoken could not download its file (no internet or a firewall). Everything still works with a rough estimate. |
| `no text found. Scanned PDFs ...` | The PDF is pictures of text. Try another PDF. |
| `Bad Request: Index required but not found for "chunk_index"` | The collection was made before Phase 2's payload indexes. Delete `mini_rag` in Qdrant Cloud and run `phase2_demo.py` once to create it again. |
| `429 RESOURCE_EXHAUSTED` from Gemini | Free-tier rate limit. Wait a minute and run again. Big PDFs use more requests. |

## 3.7 What's next

Phase 4 takes the top 12 chunks from search, reranks them with Cohere to the
best 4, and asks the LLM to answer with `[1]`-style citations that point back
to `source` and `section`.