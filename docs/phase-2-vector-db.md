# Phase 2: Vector DB basics

Goal: create the Qdrant collection, turn a few sentences into vectors, store
them, search them, and understand why the results come back in that order.

All commands are for **PowerShell**, run from `Documents\mini-rag\backend`
with the virtual env active.

---

## 2.1 The ideas, in plain words

- **Embedding / vector**: a list of 768 numbers that captures what a sentence
  *means*. Sentences with similar meaning get similar numbers.
- **Collection**: like a table in Qdrant. Every vector in it has the same size
  (768). Ours is called `mini_rag` (`QDRANT_COLLECTION` in `.env`).
- **Point**: one row in a collection = an **id** + a **vector** + a **payload**.
- **Payload**: plain JSON stored next to the vector, such as the original text
  and the file it came from (`source`). Search returns it, so we can show the text.
- **Cosine similarity**: how close two vectors point. 1.0 = same meaning,
  around 0 = unrelated. We normalise every vector to length 1, so cosine is
  just the dot product.
- **Upsert**: insert, or overwrite if the id already exists. We build each id
  from the text itself (UUID v5), so running the same data twice never
  creates duplicates. Phase 3 relies on this for clean re-uploads.
- **Payload index**: Qdrant Cloud can only filter on fields that have an index,
  so we index `source` and `chunk_index` when the collection is created.
- **Document vs query embedding**: Gemini embeds stored text with task
  `RETRIEVAL_DOCUMENT` and questions with `RETRIEVAL_QUERY`. This makes
  question-to-answer matching a bit better.

## 2.2 Files added in this phase

```
backend\
├── requirements.txt        + pydantic-settings>=2.4
├── app\
│   ├── __init__.py         empty, marks "app" as a Python package
│   ├── config.py           Settings class, reads backend\.env
│   ├── embeddings.py       GeminiEmbedder: embed_documents(), embed_query()
│   └── vectorstore.py      VectorStore: ensure_collection(), upsert(), search(), count()
└── scripts\
    └── phase2_demo.py      the hands-on demo
```

`app\` is the real code that later phases keep building on.
`scripts\phase2_demo.py` is only for learning.

## 2.3 Run it

```powershell
cd $HOME\Documents\mini-rag\backend
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\phase2_demo.py
```

What the demo does:

1. Creates the real collection `mini_rag` (768 dims, cosine) and leaves it empty for Phase 3.
2. Creates a separate `mini_rag_playground` collection for the demo.
3. Embeds 8 sentences from 3 pretend files (`pets.txt`, `space.txt`, `cooking.txt`).
4. Upserts them twice. The count stays at 8, which shows that upsert doesn't duplicate.
5. Asks 3 questions that share almost no words with the answers.
6. Repeats one search, filtered to `source = space.txt`.
7. Computes the dot product by hand and checks that it equals Qdrant's score.

## 2.4 Expected output (your numbers will differ)

```
'mini_rag': created now, 768 dims, cosine, 0 points
'mini_rag_playground': created now
Got 8 vectors, each with 768 numbers
Length of the vector: 1.0000
After 1st upsert: 8 points
After 2nd upsert: 8 points  (same ids -> overwritten, no duplicates)

Q: "Which pet naps the most?"
  1. 0.7xx  [pets.txt] Cats sleep for up to sixteen hours a day.
Q: "Why does the fourth planet look rusty?"
  1. 0.7xx  [space.txt] Mars is called the Red Planet ...
Q: "How do I make spaghetti?"
  1. 0.6xx  [cooking.txt] Boil pasta in salted water ...

Match!
```

The test is that **the right sentence comes first** for each question.
The exact scores don't matter. A second run says "already existed" and still shows 8 points.

## 2.5 Try it yourself

- Add your own sentences to `SENTENCES` and questions to `QUESTIONS`, then run again.
- Ask something none of the sentences answers. All scores drop. This is why
  Phase 4 adds a "cannot answer" fallback.
- Open Qdrant Cloud, go to your cluster, then Collections, then `mini_rag_playground`, and look at the points and payloads.
- When you're done, run `python scripts\phase2_demo.py --cleanup` to delete the playground.
  `mini_rag` stays.

## 2.6 If something fails

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: pydantic_settings` | Run `pip install -r requirements.txt` with the venv active. |
| `ModuleNotFoundError: app` | Check that `app\__init__.py` exists and you run from `backend\`. |
| `GEMINI_API_KEY is not set` | Check the key is in `backend\.env`, then run `check_keys.py`. |
| `401` / `403` from Qdrant | `QDRANT_URL` or `QDRANT_API_KEY` is wrong, so run `check_keys.py`. |
| `stores 3072-dim vectors but EMBEDDING_DIM=768` | An old collection has another size. Delete it in the Qdrant dashboard or change `QDRANT_COLLECTION`. |
| `429` / `RESOURCE_EXHAUSTED` | Gemini free-tier rate limit. Wait a minute and run again. |

## 2.7 Save your progress

```powershell
cd $HOME\Documents\mini-rag
git add .
git status          # make sure .env is NOT listed
git commit -m "Phase 2: Qdrant collection, Gemini embeddings, search demo"
git push
```

## Phase 2 done checklist

- [ ] `phase2_demo.py` runs with no errors
- [ ] Each question's top hit is the right sentence
- [ ] The second upsert still shows 8 points
- [ ] Step 7 prints `Match!`
- [ ] `mini_rag` collection exists in Qdrant Cloud (0 points)
- [ ] Committed and pushed, without `.env`