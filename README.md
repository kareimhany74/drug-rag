# Drug Consumption Survey – RAG Assistant (Vercel edition)

Ask questions in **English or Arabic** about the UCI *Drug consumption (quantified)* survey. Gemini writes the
answers using only passages retrieved from the data, and cites them as **[S1], [S2]…**. Click a citation to see
its source.

The whole app runs **free** on Vercel's Hobby plan and the Gemini API free tier. There are no model downloads,
no PyTorch and no database server.

```
data/drug_consumption.csv
   │  build_index.py  (run ONCE on your computer)
   ▼
documents (1,885 respondents + 66 statistics) → chunks → Gemini Embedding API (768-d)
   ▼
data/index/  embeddings.npy (float16, ~3 MB) · chunks.json.gz (~0.3 MB) · manifest.json   ← committed to Git
   ▼  Vercel
public/ (HTML/CSS/JS, CDN)  ──►  app.py (FastAPI, one Vercel Function)
                                   question → Gemini embedding → cosine similarity in NumPy
                                   → Top-K records + statistics → Gemini answer with [S#] citations
```

## What changed from the Streamlit version

| Before | Now |
|---|---|
| Streamlit UI | Static `public/` site (HTML/CSS/JS, no build step), English/Arabic with RTL, chat, clickable citations, sources, model selector, settings, retrieval inspector, data page |
| `multilingual-e5-small` + PyTorch | **Gemini Embedding API** (`gemini-embedding-001`, 768 dims, batched); nothing to download |
| ChromaDB on disk | Pre-computed vectors in `data/index/`, loaded into memory; exact cosine search with NumPy (~1 ms for ~2,000 chunks) |
| Local app | `app.py` FastAPI app that Vercel runs as a serverless function; reads `GEMINI_API_KEY` from environment variables |
| Kept as before | CSV header fix (`FIX_DRUG_HEADERS`), the 1,885 respondent documents and 66 statistics documents, chunking, respondent-ID detection, metadata filters, grounding prompt, evaluation questions |

---

## Project structure

```
├── app.py                 FastAPI app = the Vercel Function (/api/*)
├── public/                Frontend, served by Vercel's CDN
│   ├── index.html  styles.css  app.js  favicon.svg
├── rag/                   Runtime code (small: FastAPI + NumPy + google-genai)
│   ├── config.py          settings from environment variables
│   ├── embeddings.py      Gemini Embedding API (shared with the index builder)
│   ├── vector_index.py    load index files, cosine search, filters
│   ├── retriever.py  prompts.py  generator.py  pipeline.py  security.py
├── build_index.py         ONE-TIME local script: CSV → embeddings → data/index/
├── ingestion/             Used only by build_index.py (pandas)
│   ├── codebook.py  data_loader.py (header fix)  preprocessing.py  documents.py  chunking.py
├── data/
│   ├── drug_consumption.csv
│   └── index/             ← generated; commit it
├── dev_server.py          run the full site locally without the Vercel CLI
├── scripts/check_index.py verify the index before deploying
├── evaluation/            22 questions with computed answers + evaluate.py
├── tests/                 offline unit tests
├── utils/helpers.py
├── requirements.txt       what Vercel installs (fastapi, numpy, google-genai)
├── requirements-dev.txt   local tools (pandas, uvicorn, pytest, python-dotenv)
├── vercel.json  .python-version  .vercelignore  .gitignore  .env.example
```

---

## Step-by-step: from ZIP to a live website

### What you need (all free)
- **Python 3.12**: <https://www.python.org/downloads/>. On Windows, tick *Add python.exe to PATH*.
- **Git**: <https://git-scm.com/downloads>
- A **GitHub** account (<https://github.com>) and a **Vercel** account (<https://vercel.com/signup>, sign up with GitHub)
- Your **Gemini API key** from <https://aistudio.google.com/apikey>

### 1. Unzip and open the folder
Unzip `drug-rag-vercel.zip`, then in VS Code use **File → Open Folder → drug-rag-vercel** and open
**Terminal → New Terminal**.

### 2. Create a local Python environment (only for building the index)
Windows:
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```
macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 3. Put your API key in `.env` (local only)
Copy `.env.example` to `.env` (`copy .env.example .env` on Windows, `cp .env.example .env` on Mac). Then paste
the key after the `=`, with no spaces or quotes:
```
GEMINI_API_KEY=AIzaSy...your key...
```
`.env` is in `.gitignore`, so it never goes to GitHub.

### 4. Build the vector index (one time)
```bash
python build_index.py --dry-run     # checks the data: 1,885 rows, header fix, 1,951 documents, 1,952 chunks
python build_index.py               # calls the Gemini Embedding API
python scripts/check_index.py --query "heroin use"   # verify
```
The builder sends about 120 batched requests of 16 passages each. It paces itself to stay under the free-tier
limits for `gemini-embedding-001` (roughly 100 requests/min, 30,000 tokens/min and 1,000 requests/day; check
yours at <https://aistudio.google.com/rate-limit>). The dataset is about 650k tokens, so the **token limit
makes it take about 25–30 minutes**. The script prints an estimate when it starts. If you still get 429 errors,
lower the pace, e.g. `python build_index.py --tpm 15000 --rpm 20`.

Progress is saved after every batch: if it stops (network, daily quota), run the same command again and it
continues where it left off. It writes three files to `data/index/`, about 3.3 MB in total.

> **Why not `gemini-embedding-2`?** It is multimodal. When you send a list of inputs, it combines them into
> **one** embedding, so every passage needs its own request: 1,952 requests, more than the free daily quota of
> about 1,000. It still works (`python build_index.py --model gemini-embedding-2`), but it is slow and may need
> two days on the free tier. `gemini-embedding-001` is text-only and multilingual (Arabic questions work), and it
> returns one embedding per text in a batch.

> Optional: `python -m evaluation.evaluate --retrieval-only` measures retrieval quality on the 22 test questions.
> It also prints the typical top similarity for answerable vs. unanswerable questions, which helps you choose
> `RELEVANCE_THRESHOLD`. Run it without `--retrieval-only` to test Gemini's answers too.

### 5. Try it locally (optional)
```bash
python dev_server.py
```
Open <http://localhost:8000>. Alternatively, `vercel dev` runs it the same way Vercel will.

### 6. Push to GitHub
1. On GitHub, click **New repository**, name it (for example `drug-rag`), and keep it Private or Public. Do not
   add a README.
2. In the terminal:
```bash
git init
git add .
git status            # check: data/index/*.npy, *.json.gz and manifest.json listed; .env and .venv NOT listed
git commit -m "Drug consumption RAG on Vercel"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/drug-rag.git
git push -u origin main
```

### 7. Deploy on Vercel
1. Go to <https://vercel.com/new>, then **Import** your `drug-rag` repository.
2. **Framework Preset:** Vercel should detect **FastAPI** from `requirements.txt`. If not, choose *FastAPI*. Leave
   Root Directory, Build and Output settings empty or default.
3. Open **Environment Variables** and add:
   - `GEMINI_API_KEY` = your key (tick Production, Preview and Development)
   - optional `APP_ACCESS_CODE` = a password visitors must type in Settings. Strongly recommended if the URL is
     public, because every question uses your Gemini quota.
   - optional `GEMINI_MODEL`, `RELEVANCE_THRESHOLD`, `RATE_LIMIT_PER_MINUTE`, `ALLOWED_GEMINI_MODELS` (see `.env.example`)
4. Click **Deploy**. When it finishes, open the URL.
5. Check it worked: `https://YOUR-APP.vercel.app/api/health` should show
   `{"ok":true,"index_loaded":true,"chunks":1952,"has_api_key":true}`.

If you add or change an environment variable later, go to **Deployments → ⋯ → Redeploy**: variables only apply
to new deployments. Every `git push` to `main` redeploys automatically.

---

## Using the app
- **Chat:** type a question or click an example. Answers cite **[S1] [S2]**; click a citation to open and highlight
  its source. Each source shows its ID (`record:12` = respondent 12, `summary:drug:heroin` = statistics),
  its metadata and its similarity.
- **عربي / English** (top right): switches the interface language and direction. You can ask in either language;
  answers come back in the language of the question.
- **Settings:** choose the Gemini model, Top-K records, number of statistics chunks, relevance threshold, search
  scope, and filters (gender, age group, country, education, ethnicity). You can also enter the access code and
  clear the conversation.
- **Retrieval inspector:** runs only the vector search so you can see what a question retrieves.
- **About the data:** index facts, document types and the header-correction notice.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | index loaded? key set? |
| GET | `/api/meta` | dataset/index facts, defaults, filter options |
| GET | `/api/models` | Gemini models available to your key (cached 10 min) |
| POST | `/api/chat` | `{question, history?, model?, top_k?, summary_k?, threshold?, scope?, filters?}` → answer + sources |
| POST | `/api/retrieve` | same options, retrieval only |

Interactive docs: `/api/docs`.

## Design notes
- **Same embedding space for documents and questions.** `build_index.py` saves the model, dimension and input
  style in `manifest.json`. The API embeds questions with exactly those settings, so changing
  `EMBEDDING_MODEL` means re-running `build_index.py`.
  - The default `gemini-embedding-001` takes `RETRIEVAL_QUERY` / `RETRIEVAL_DOCUMENT` task types and is sent in
    batches.
  - `gemini-embedding-2` (optional) takes text prefixes instead (`task: search result | query: …` /
    `title: … | text: …`) and gets one passage per request, because it combines lists into a single
    embedding.
  - All vectors are L2-normalised, so the shown **similarity is the cosine similarity** (dot product), not a
    converted distance.
- **Retrieval:** each question runs two searches, Top-K respondent records plus the top statistics chunks.
  - Statistics chunks hold population figures for "how many / what share" questions.
  - A respondent ID in the question ("respondent 12", "المشارك 12") becomes a metadata filter.
  - Short follow-ups ("and for women?") are expanded with the previous question.
- **Grounding:** Gemini must answer only from the retrieved context, cite every claim, keep numbers exact, label
  interpretations, say when the data doesn't cover a question, and answer in the user's language. When nothing
  passes the threshold, Gemini is not called.
- **Header fix:** in this CSV the columns labelled Cannabis / Chocolate / Cocaine / Caffeine actually hold
  Caffeine / Cannabis / Chocolate / Cocaine.
  - The proof is the never-used counts, which match the official UCI figures (Caffeine 27, Cannabis 413,
    Chocolate 32, Cocaine 1,038) only after relabelling.
  - `build_index.py` fixes it when `FIX_DRUG_HEADERS=auto` (the default); `off` keeps the file's labels.
- **Protection:** set an optional access code (`APP_ACCESS_CODE`). There is also a per-visitor rate limit
  (`RATE_LIMIT_PER_MINUTE`), held in memory on each instance. Question length and model names are validated,
  and API keys are redacted from logs.
- **Small bundle:** the function installs only `fastapi`, `numpy` and `google-genai`. `vercel.json` excludes the
  CSV, the ingestion code, tests and evaluation from the function.

## Tests
```bash
python -m pytest -q        # 41 offline tests (Gemini replaced by stubs)
python scripts/check_index.py --query "cannabis use by gender"   # real index + one real search
python -m evaluation.evaluate --retrieval-only                   # real retrieval metrics
python -m evaluation.evaluate --judge                            # + answers and faithfulness
```

## Troubleshooting
| Symptom | Fix |
|---|---|
| Yellow banner "vector index is not deployed" | Run `python build_index.py`, then commit and push `data/index/` |
| "GEMINI_API_KEY is not set on the server" | Add it in Vercel → Settings → Environment Variables, then **Redeploy** |
| `build_index.py` keeps waiting on rate limits | Lower the pace: `--tpm 15000 --rpm 20`. Stop and re-run any time; it resumes |
| "Daily embedding quota reached" | Run the same command after midnight Pacific time; finished batches are kept |
| "model … not found" | Choose another model in Settings (the list comes from your key), or set `GEMINI_MODEL` |
| Too many "not enough information" answers | Lower the relevance threshold in Settings; check typical similarities in the Retrieval inspector |
| 401 "Access code required" | Enter the code (`APP_ACCESS_CODE`) in Settings |

**Limits of the data:** it is a self-selected online sample (mostly UK and USA), associations are not causes,
and the personality values are standardised scores.

Dataset: Fehrman, Egan & Mirkes (2015), *Drug consumption (quantified)*, UCI Machine Learning Repository #373.
