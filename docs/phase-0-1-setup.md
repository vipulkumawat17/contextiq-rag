# Phase 0 and Phase 1: project folder, tools and API keys (Windows)

Goal: by the end you have a `mini-rag` folder on your computer, saved to GitHub,
with a Python virtual environment and 4 working API keys, proven by one script.

All commands are for **PowerShell** (press Start, type `PowerShell`, open it).
Lines that start with `#` are comments, you don't type them.

---

## Phase 0: tools and the project folder

### 0.1 Install the tools (skip any you already have)

Check what you have first:

```powershell
python --version     # need 3.11 or newer
py --list            # shows every Python installed on Windows
git --version
code --version       # VS Code (optional but recommended)
```

Install what is missing:

```powershell
winget install Python.Python.3.12
winget install Git.Git
winget install Microsoft.VisualStudioCode
```

Close and reopen PowerShell after installing, so the new commands are found.

First time with Git? Tell it who you are (this name shows on your commits):

```powershell
git config --global user.name "Your Name"
git config --global user.email "the-email-you-use-on-github@example.com"
```

### 0.2 Create the project folder

We'll put it in Documents. Final layout after this phase:

```
Documents\mini-rag\
├── .gitignore              # tells Git which files to never upload (.env, .venv)
├── docs\                   # this guide and later notes
└── backend\                # all Python code lives here
    ├── .venv\              # the virtual env (not uploaded)
    ├── .env                # YOUR SECRET KEYS (not uploaded)
    ├── .env.example        # same names, empty values (uploaded)
    ├── requirements.txt    # list of Python packages
    └── scripts\
        └── check_keys.py   # tests every key
```

A `frontend\` folder joins in Phase 5.

```powershell
cd $HOME\Documents
mkdir mini-rag
cd mini-rag
mkdir backend, docs, backend\scripts
```

Now copy the files I gave you into these folders (same names, same places):
`.gitignore` into `mini-rag\`, and `.env.example`, `requirements.txt`,
`scripts\check_keys.py` into `mini-rag\backend\`.

> Tip: Windows hides "dot files" sometimes. In VS Code (`code .` inside the
> folder) you will see them all.

### 0.3 Start Git

```powershell
cd $HOME\Documents\mini-rag
git init -b main
git status          # .env and .venv must NOT appear in this list later
```

### 0.4 Create the virtual environment

A **virtual environment** ("venv") is a private box of Python packages just for
this project, so it can't clash with other projects on your computer.

```powershell
cd backend
py -3.12 -m venv .venv          # or: python -m venv .venv
.venv\Scripts\Activate.ps1      # turn it on
```

Your prompt now starts with `(.venv)`. Do the activate step every time you open
a new PowerShell window for this project.

If you get *"running scripts is disabled on this system"*, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install the packages:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 0.5 Put it on GitHub

1. Go to https://github.com/new
2. Name: `mini-rag`. Choose Public or Private. **Don't** tick "Add a README"
   (the repo must be empty).
3. Click **Create repository**, then run (put your username in):

```powershell
cd $HOME\Documents\mini-rag
git add .
git status                       # check: no .env, no .venv in the list
git commit -m "Phase 0: project skeleton"
git remote add origin https://github.com/YOUR-USERNAME/mini-rag.git
git push -u origin main
```

A browser window may pop up to sign in to GitHub the first time. That's normal.

---

## Phase 1: the 4 API keys

What each service does in our RAG app:

| Service | Role in the app | Free plan |
|---|---|---|
| **Qdrant Cloud** | Vector database: stores text chunks as vectors and finds similar ones | 1 free cluster (1 GB RAM, 4 GB disk, roughly 1 million 768-dim vectors) |
| **Cohere** | Reranker: re-sorts the found chunks by how well they answer the question | Trial key: 10 rerank calls/minute, 1,000 calls/month |
| **Google Gemini** | Two jobs with one key: embeddings (text to 768 numbers) and the LLM that writes the final answer with citations | Free tier in Google AI Studio |
| **Groq** (optional) | Alternative LLM, only if you set `LLM_PROVIDER=groq` | Free tier with rate limits |

First create your `.env` file from the example:

```powershell
cd $HOME\Documents\mini-rag\backend
copy .env.example .env
code .env        # or: notepad .env
```

Paste each key right after its `=`, with no quotes and no spaces.
**Never paste keys in chat, in code files, or anywhere except `.env`.**

### 1.1 Qdrant Cloud (vector database)

1. Go to https://cloud.qdrant.io and sign up (Google or GitHub sign-in works).
2. Open **Clusters** and click **+ Create**. Pick **Free**, pick a provider and a
   region close to you, then **Create**. It may ask for billing details first;
   the free cluster is still free.
3. Wait until the cluster shows as running (a minute or two).
4. Open the cluster. Copy its **Endpoint / URL** (looks like
   `https://abc123-xyz.europe-west3-0.gcp.cloud.qdrant.io`).
   In `.env`, set `QDRANT_URL=` to it **with `:6333` added at the end**.
5. Open the cluster's **API Keys** tab, create a key, and copy it right away
   (it is shown only once). Put it in `QDRANT_API_KEY=`.

> Heads-up: a free cluster that isn't used for 1 week is suspended, and deleted
> after 4 weeks. If a later phase suddenly fails, check the dashboard and click
> to resume it.

### 1.2 Google Gemini (embeddings)

1. Go to https://aistudio.google.com/apikey and sign in with your Google account.
2. Accept the terms. New users get a default project and key created for them.
   Otherwise click **Create API key**.
3. Copy the key into `GEMINI_API_KEY=`.

We use the model `gemini-embedding-001` with 768 dimensions (the older
`text-embedding-004` has been retired, so don't use tutorials that mention it).
This one key also runs the LLM: `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.8-flash`
(already in .env.example). Check your free-tier limits at https://aistudio.google.com/rate-limit.

### 1.3 Cohere (reranker)

1. Go to https://dashboard.cohere.com and sign up.
2. Open **API Keys** (https://dashboard.cohere.com/api-keys). A **Trial key** is
   already there; copy it (or create a new trial key).
3. Put it in `COHERE_API_KEY=`.

### 1.4 Groq (LLM)

We use Gemini as the LLM, so skip this. To try Groq later, set LLM_PROVIDER=groq and LLM_MODEL=llama-3.3-70b-versatile, then:

1. Go to https://console.groq.com and sign up.
2. Open **API Keys** (https://console.groq.com/keys), click **Create API Key**,
   give it a name like `mini-rag`, and copy it (shown only once).
3. Put it in `GROQ_API_KEY=`.

### 1.5 Test all keys

Save `.env`, then:

```powershell
cd $HOME\Documents\mini-rag\backend
.venv\Scripts\Activate.ps1          # if (.venv) isn't already showing
python scripts\check_keys.py
```

Success looks like:

```
- Qdrant Cloud (vector DB)  [key eyJh...x9Qk]
  PASS  connected to abc123-xyz..., collections: none yet  (850 ms)

- Gemini (embeddings)  [key AIza...3fGh]
  PASS  gemini-embedding-001 returned a vector of 768 numbers  (420 ms)

- Cohere (reranker)  [key Ab12...Zz90]
  PASS  rerank-v3.5 picked: "Paris is the capital of France." (score 0.98)  (510 ms)

- Groq (LLM)  [key gsk_...k2Lm]
  PASS  llama-3.3-70b-versatile replied: 'OK'  (300 ms)

- LLM (gemini)  [key AIza...3fGh]
  PASS  gemini-3.8-flash replied: 'OK'  (900 ms)

All checks passed. Phase 1 is done!


```

### 1.6 If something fails

| You see | What to do |
|---|---|
| `... is missing in .env` | The line is empty, or the file is still named `.env.example` / `.env.txt`. In PowerShell run `dir -Force` and check the name is exactly `.env`. |
| Qdrant `401` / `Unauthorized` / `forbidden` | Wrong API key, or a key made for another cluster. |
| Qdrant timeout / connection error | URL is wrong, or missing `:6333`, or the cluster is suspended. |
| Gemini `API key not valid` | Copy the key again from AI Studio. |
| Gemini `429` / `RESOURCE_EXHAUSTED` | Free-tier limit hit. Wait a minute and run again. |
| Cohere `401` / `invalid api token` | Copy the trial key again. |
| Groq `401` / `invalid_api_key` | Create a new key and paste it. |
| `ModuleNotFoundError` | The venv isn't active. Activate it and run `pip install -r requirements.txt`. |
| Gemini LLM `404` / `model not found` | Set `LLM_MODEL=gemini-3.6-flash` (or `gemini-3.5-flash-lite`) and run again. |

### 1.7 Save your progress

```powershell
cd $HOME\Documents\mini-rag
git status          # .env must NOT be listed. If it is, stop and check .gitignore
git add .
git commit -m "Phase 1: key check script"
git push
```

---

## Phase 1 done checklist

- [ ] `python --version` shows 3.11 or newer inside the venv
- [ ] Code is on GitHub, and `.env` is **not** in the repo
- [ ] `python scripts\check_keys.py` shows 4 PASS lines

When all 3 are ticked, we move to **Phase 2: vector DB basics**.
