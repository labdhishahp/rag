# Knowledge Assistant

Ask questions about your own documents and source files, and get answers grounded
in them with citations back to the exact page or section. If the documents do not
contain the answer, the system says so instead of inventing one.

**Live demo:** https://rag-ivory-phi.vercel.app

---

## 1. Overview

Upload a PDF, Word document or source file and ask questions about it in natural
language. Every answer cites the passages it came from, and the UI can show
exactly what was retrieved, what was added around it, and the precise text the
model read.

**The problem.** A plain LLM answers from memory and cannot cite anything. A
naive RAG pipeline retrieves whatever *resembles* the question, which is not the
same as what *answers* it — and when it retrieves nothing useful, the model
tends to fill the gap anyway.

**Why it is technically interesting.** The design goal was *never answer from
nothing*, and that goal is enforced by measurement rather than by prompt wording.
The similarity thresholds that decide "is this evidence good enough?" were
derived from the observed score distribution of answerable versus unanswerable
questions on a labelled gold set — not chosen by feel — and they are keyed per
embedding model, because a 0.62 cosine score means different things under
different models.

## 2. Key features

| Feature | What it does |
|---|---|
| **Grounded Q&A** | Retrieval → evidence assembly → generation, with inline `[S#]` citations resolving to document, page and section |
| **Citation verification** | Any citation pointing at a passage that does not exist is stripped before the answer is shown |
| **Evidence gate** | When the best match falls below a measured floor, the system declines **without an LLM call** |
| **Conversational follow-ups** | "Explain it in more detail" is resolved against the previous turn for *retrieval only*; the model still answers the question actually asked |
| **Provider selection** | Choose GPT-5.5 (`gpt-5.5-2026-04-23`) or Gemini per request. No silent fallback — an unavailable provider is an error naming it |
| **Mixed ingestion** | PDF, DOCX, and source/text files (`.py .js .ts .jsx .tsx .md .txt`) |
| **Summarize** | Walks the document in reading order instead of searching it, so every section is represented |
| **Compare** | Two subjects get two independent retrievals and separate `[A#]`/`[B#]` evidence sets |
| **Retrieval inspector** | Per answer: matched vs. expanded chunks, evidence level, and the exact text sent to the model |

## 3. Architecture

```
Browser
   │  same-origin /api/*                    (the API key never reaches the browser)
   ▼
Next.js route handler  ── attaches the key server-side, forwards over a private binding
   ▼
FastAPI  (no public route; reachable only through the Vercel service binding)
   │
   ├── routers/     health · documents · chat
   ├── storage.py   Postgres: documents, chunks + vectors, sessions, turns
   └── src/         the RAG pipeline, one file per stage
```

**Request flow for one question:**

```
  upload ─→ pdf_layout.py      read the PDF's real geometry, not guessed structure
            document_loader.py PDF / DOCX / source file → pages
            chunker.py         split on sentence boundaries, never mid-word
            embeddings.py      chunks → vectors (OpenAI text-embedding-3-small @1536)
            storage.py         persist chunks + vectors

  question ─→ task_router.py        answer, summarize, or compare?
              query_understanding   how much evidence does this question need?
              conversation.py       resolve "explain it more" against prior turns
              retriever.py          embed the query, exact cosine search
              context_builder.py    add same-section neighbours, merge, budget
              rag.py                evidence gate — enough to answer at all?
              prompt_builder.py     evidence + question → grounded prompt
              llm.py                GPT-5.5 (default) or Gemini, chosen per request
              rag.py                verify every citation against real passages
            ─→ answer + sources
```

**The two ideas that carry the system:**

- **Similarity finds the entry point; adjacency completes the thought.** A symbol
  table like `P = principal, r = rate` does not resemble a question, so no amount
  of top-k tuning retrieves it. `context_builder.py` expands from each hit to its
  neighbours *within the same section*, then merges and trims to a budget.
- **Fallback at index time, never at query time.** A 1536-d, 768-d and 384-d
  vector are different coordinate systems, not different lengths. Each document records the
  provider that embedded it and is always searched with that same provider; the
  similarity floors travel with it.

## 4. Tech stack

| Layer | Choice |
|---|---|
| Frontend | Next.js 16 (App Router), React 19, TypeScript |
| Backend | FastAPI, Python 3.10+ |
| PDF extraction | PyMuPDF — block/span geometry, font sizes, bounding boxes |
| Embeddings | OpenAI `text-embedding-3-small` (1536-d), each chunk embedded under its document title. Documents indexed earlier with `bge-small` (384-d) or `gemini-embedding-001` (768-d) are still searched with the provider that built them |
| Vector search | numpy — exact cosine similarity over one document's vectors |
| LLM | OpenAI `gpt-5.5-2026-04-23` (default); Google `gemini-3.5-flash-lite` selectable per request |
| Database | Postgres (Supabase) — vectors as `BYTEA`, chunk metadata as `JSONB` |
| Hosting | Vercel Services — one project, two services, private backend |

## 5. Evaluation

Two harnesses, both reproducible. The retrieval one makes **zero LLM calls**, so
it can run on every change.

```bash
python eval/run_retrieval.py --provider openai                      # held-out test set
python eval/run_retrieval.py --provider openai --gold eval/dev.jsonl # tuning set
python eval/run_tasks.py                              # task plans, no LLM calls
python eval/run_tasks.py --provider openai            # + citations, groundedness
```

**Retrieval** — gold specified as *text needles* rather than chunk ids so the
set survives re-chunking. Design decisions are made on `eval/dev.jsonl`; the
held-out `eval/gold.jsonl` (32 questions: 27 answerable, 5 absent) is run once
per frozen configuration.

Current provider, OpenAI `text-embedding-3-small` with title headers, on the
held-out set:

| Metric | Value |
|---|---|
| Recall@3 | 0.74 |
| Answerable questions with the gold passage in context, not refused | 0.81 |
| Absent questions rejected by the similarity gate | 4/5 (the fifth is refused by the model) |
| Answerable questions falsely rejected | 0 |

Earlier measurement under the former `bge-small` provider (28-question set):

| Metric | Value |
|---|---|
| Recall@1 / @3 / @10 | 0.609 / **0.826** / 0.957 |
| MRR@10 | 0.725 |
| Gold passage present in final context | 0.826 |
| Retrieval latency | 374-471 ms |

**Where the thresholds come from.** Each provider has its own floors, measured for it (`backend/src/config.py`). Under `bge-small`, four of the five absent
questions score at most 0.506 while the lowest answerable one scores 0.622 — so
the hard floor sits at 0.55, inside that gap, and the soft floor at 0.65. The
fifth absent question ("Acme's stock price", asked of Acme's financial report)
scores 0.758 and lands inside the answerable range: a genuine hard negative that
no threshold can catch under either model measured, which is why the prompt
carries a refusal rule as well. The full derivation is in
`backend/src/config.py`.

An alternative recursive-separator chunker was A/B-tested against the same gold
set and **rejected on the evidence** — 0.783 against 0.826.

**Task plans** — 15 cases covering summarize, compare and controls. Identical
results on both providers:

| Metric | Result |
|---|---|
| Task detection | 15/15 |
| Summary coverage (first and last section present) | 7/7 |
| Compare `[A#]`/`[B#]` citation isolation | 0 leaks |
| Citation validity | 15/15 clean |
| Answer groundedness | 1.00 |

## 6. Run locally

Two terminals, from the repository root.

```bash
# 1. backend -> http://localhost:8000
pip install -r backend/requirements.txt
cp .env.example .env            # fill in the keys below
uvicorn api.main:app --reload --port 8000 --app-dir backend

# 2. frontend -> http://localhost:3000
cd frontend && npm install
cp .env.example .env.local      # points at http://localhost:8000
npm run dev
```

With no `DATABASE_URL` set the backend keeps everything in memory, so no database
is needed to try it locally.

**Required:**

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | GPT-5.5 answer generation and `text-embedding-3-small` embeddings |

**Optional:** `GEMINI_API_KEY` (Gemini as a selectable answer model, and the
embedding fallback unless disabled), `HF_TOKEN` (only to search documents
indexed earlier with `bge-small`).

**Deployment-only:** `DATABASE_URL` (Postgres — required on Vercel, since
serverless instances do not persist), `API_KEY` (shared secret the frontend
attaches server-side), `ALLOWED_ORIGINS`.

**Optional, with sensible defaults:** `LLM_PROVIDER` (`openai`),
`EMBEDDING_PROVIDER` (`openai`), `EMBEDDING_FALLBACK_PROVIDER` (set it to
`openai` to disable the fallback),
`EMBEDDING_DIMENSION`, `EMBEDDING_RPM`, `MAX_UPLOAD_BYTES`, and the
`RATE_LIMIT_*` caps. See `.env.example` for the full list.

## 7. Live demo

**https://rag-ivory-phi.vercel.app**

Worth trying:

- Upload a PDF and ask a direct question — then open **Sources and retrieval
  details** to see which chunks matched, which were added by expansion, and the
  exact evidence the model read.
- Ask something the document does not contain. The answer is a refusal, and the
  panel shows **LLM called: no** — the gate declined before spending a call.
- Ask a follow-up like *"explain that in more detail"* and watch the rewritten
  retrieval query appear in the panel.
- Switch the provider in the sidebar and ask the same question twice.
- Upload a `.py` file and ask what a function does.

The deployment runs on free tiers: the database sleeps after a period of
inactivity (the UI says so rather than failing silently), and Gemini's free tier
caps daily generations.

## 8. Limitations

- **One document per session.** A new upload starts a new conversation. The
  chunk and vector layer is already keyed by `document_id`, but multi-document
  retrieval is not wired through the API or UI.
- **Dense retrieval only.** No BM25 or reranking. Measured consequence: Recall@3
  is 0.826 while Recall@10 is 0.957 — for most failures the right chunk *is*
  retrieved, just ranked below the cut-off. Reranking is the obvious next step.
- **Summaries of very long documents are sampled.** Past about 43 sections the
  per-section excerpt would fall below a readable floor, so sections are sampled
  evenly across the document — first and last always pinned — and the answer says
  it is working from a sample.
- **Compare handles two subjects in one document**, detected by pattern matching.
  Anaphoric comparisons ("compare the first and second method") fall through to
  the normal answer path.
- **Scanned PDFs are rejected.** There is no OCR; a PDF with no text layer
  returns a clear error rather than an empty index.
