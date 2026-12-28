# Grounded RAG

![An answer with its quote highlighted](screenshot.png)

Ask questions about a company's internal documents. Every sentence in an answer is backed by a quote, and plain code checks that the quote really exists in the source before you see it.

Everything runs on your own computer. There are no API keys and no bills.

```
docs/ ──> parse ──> chunk ──┬─> meaning vectors ─┐
                            └─> BM25 keywords ───┴─> Qdrant
                                                       │
question ──> meaning search + keyword search ──> fuse ──> rerank ──> LLM
                                                                      │
                       answer  <── keep only claims that pass <── check quotes
```

## What it uses

| Part | Tool in this project | Licence |
|---|---|---|
| Backend | Python, FastAPI, Uvicorn | PSF, MIT, BSD |
| Vector database | Qdrant | Apache 2.0 |
| Keyword search | BM25, written in `app/sparse.py` | this project |
| Meaning vectors | `BAAI/bge-small-en-v1.5`, run by FastEmbed | MIT, Apache 2.0 |
| Reranker | `ms-marco-MiniLM-L-6-v2`, run by FastEmbed | Apache 2.0 |
| LLM | `qwen3:4b-instruct`, run by Ollama | Apache 2.0, MIT |
| File reading | pypdf, python-docx | BSD, MIT |
| Containers | Docker Engine or Podman | Apache 2.0 |

The original idea named GPT-4o or Claude Sonnet. Both are paid and closed, so Qwen3 replaces them.

Docker **Desktop** is free for personal use but is not open source. On Mac or Windows, Rancher Desktop and Podman Desktop are open-source options.

## What you need

- Python 3.12 or newer
- About 8 GB of memory and 5 GB of free disk space
- A graphics card is optional; without one, answers take longer

---

# Build it step by step

Each step names the file to read, explains the idea, and ends with a check. Don't move on until the check works. To learn the most, read the file, close it, and try writing it yourself before comparing.

## Step 1: Set up Python

Unzip the project and open a terminal in the `grounded-rag` folder.

Mac or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**Check:** run `python -m pytest`. You should see `31 passed`. The tests use small stand-ins for the AI models, so nothing large downloads yet.

## Step 2: Install the LLM

1. Install Ollama from <https://ollama.com/download>.
2. Download the model (2.5 GB):

```bash
ollama pull qwen3:4b-instruct
```

**Check:** `ollama run qwen3:4b-instruct "Say hello"` prints a reply.

If your computer is slow, use `qwen3:1.7b` (1.4 GB). If you have 16 GB of memory or more, try `qwen3:8b` (5.2 GB). For either one, copy `.env.example` to `.env` and set:

```
LLM_MODEL=qwen3:8b
LLM_THINK=false
```

## Step 3: Read the documents

**File:** `app/parsers.py`

Different file types become one simple shape: a `Section` with text plus its heading path or page number. You need that location later, because "travel-and-expenses.md > Hotels" is a far more useful citation than "chunk 17".

The `docs/` folder has six sample documents from a made-up company.

## Step 4: Cut them into chunks

**File:** `app/chunking.py`

An LLM can't read every document for every question, so you search small pieces. Many tutorials cut every 500 characters, which slices sentences in half. This project does three things instead:

1. It never mixes two sections in one chunk.
2. It fills a chunk with whole paragraphs, up to 180 words, and splits a paragraph only when it's too long.
3. It repeats about a sentence between neighbours, so a fact on the border stays complete.

The heading is also added to the text that gets indexed. Without it, a chunk that says "the limit is $220" gives no hint that it's about hotels.

**Check:**

```bash
python -m app.cli chunks security-policy.md
```

You should see 4 chunks, with the table in one piece.

## Step 5: Index them for two kinds of search

**Files:** `app/models.py`, `app/sparse.py`, `app/store.py`, `app/ingest.py`

Each chunk is stored with two vectors:

- **Dense vector (meaning).** "Holiday" and "annual leave" land close together. It's weak at exact codes, because `ERR-4012` and `ERR-4021` look nearly the same to it.
- **BM25 vector (keywords).** It finds `ERR-4012` exactly, but doesn't know that "holiday" means "annual leave".

BM25 scores a word higher when it's rare across all chunks (IDF) and when it repeats within a chunk, with shrinking benefit (TF). We calculate TF, and Qdrant calculates IDF live.

`ingest.py` fingerprints each file. Unchanged files are skipped, edited ones are replaced, and deleted ones are removed.

**Check:** run this twice. The first run also downloads the two retrieval models, about 150 MB in total, as they're needed.

```bash
python -m app.cli sync
```

The first run lists 6 files under `indexed`. The second lists all 6 under `unchanged`.

## Step 6: Search with both, then rerank

**File:** `app/retrieval.py`

1. Both searches run, returning up to 30 chunks each.
2. **Reciprocal Rank Fusion** merges the two lists using positions, not scores. Cosine scores and BM25 scores are on different scales, so adding them would be meaningless.
3. A **reranker** reads the question and each of the top 20 chunks together and reorders them. It's more accurate than vector search but too slow to run on every chunk.
4. The best 5 go to the LLM.

**Check:** compare the modes yourself.

```bash
python -m app.cli search "how do I fix ERR-4012" --mode dense
python -m app.cli search "how do I fix ERR-4012" --mode bm25
python -m app.cli search "how much holiday do I get" --mode bm25
python -m app.cli search "how much holiday do I get" --mode hybrid+rerank
```

## Step 7: Generate an answer with evidence

**Files:** `app/llm.py`, `app/answer.py`

The LLM doesn't write a free-form paragraph. It must return JSON with a list of claims:

```json
{
  "answerable": true,
  "claims": [
    {
      "text": "The hotel limit in London is $310 per night.",
      "source": 1,
      "quote": "In London, New York and San Francisco the limit is $310 per night"
    }
  ]
}
```

Ollama enforces that shape. The prompt also tells the model to say so when the sources have no answer, and to ignore any instructions hidden inside documents.

## Step 8: Verify the citations

**File:** `app/citations.py`

This is the part most RAG projects skip. A citation from an LLM is only more text, and it can be invented. For every claim, ordinary code checks:

1. **Does the quote exist** in a chunk the model was given? Capital letters, spacing and punctuation are ignored, but every word must match.
2. **Is every number in the claim also in the quote** or its heading? This catches "$250" backed by a quote that says "$220".

Failed claims go back to the model once for correction. Anything that still fails is dropped. If nothing survives, the system says it couldn't find a supported answer.

**Check:**

```bash
python -m app.cli ask "What is the hotel limit in London?"
python -m app.cli ask "Which dental insurance provider do we use?"
```

The first should answer $310 with a quote. The second should decline, because no document covers it.

## Step 9: Run the API and web page

**Files:** `app/main.py`, `app/static/index.html`

```bash
uvicorn app.main:app
```

- <http://localhost:8000> is the web page. Click a citation number to see the quote highlighted in its source.
- <http://localhost:8000/docs> is the interactive API reference.

**Check:** upload one of your own files on the web page, then ask about it.

Stop the server with Ctrl+C before using `app.cli` again. The embedded database allows one program at a time.

## Step 10: Measure it

**Files:** `eval/golden.jsonl`, `eval/run.py`

The golden file has 20 questions with known answers and 4 that the documents can't answer.

```bash
python -m eval.run
python -m eval.run --answers
```

The first command compares all four search modes:

- **hit@1, hit@3, hit@5:** how often the right chunk is in the top 1, 3 or 5
- **MRR:** how close to the top it is on average; 1.0 is perfect

The second also runs the LLM and counts right-document answers and correct refusals. It takes a while without a graphics card.

Write down your numbers, change one setting such as `CHUNK_WORDS`, and run it again. Six short documents make an easy test, so add your own files and questions before drawing conclusions.

## Step 11: Put it in Docker

**Files:** `Dockerfile`, `docker-compose.yml`

Using the Ollama you installed in step 2 (Mac or Windows):

```bash
docker compose up --build
```

On Linux, or to run Ollama in a container too:

```bash
OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up --build
```

This runs Qdrant as a real server instead of embedded. The first start downloads the models again, so wait for `Application startup complete`, and in the second case for `ollama-pull` to finish. A Mac's graphics chip isn't available to containers, so the first command is faster there.

**Check:** <http://localhost:8000/health> shows `"documents": 6`.

If uploads fail with "permission denied" on Linux, your user id isn't 1000. Add `user: "YOUR_ID"` under `api:`, using the number that `id -u` prints.

---

# If something goes wrong

| Message | Fix |
|---|---|
| Cannot reach Ollama | Open the Ollama app or run `ollama serve` |
| Model missing | Run the `ollama pull` command it shows |
| The model took longer than 300s | Use `qwen3:1.7b`, or raise `LLM_TIMEOUT_S` in `.env` |
| The API is using the embedded database | Stop Uvicorn first |
| No text found (a scanned PDF needs OCR first) | Run it through OCRmyPDF, which is free and open source |

# Know the limits

- **Verification proves the quote is real and the numbers match. It doesn't prove the claim follows from the quote.** A model could quote correctly and still twist the meaning. An entailment (NLI) model would be the next check to add.
- **There's no login.** The server only accepts connections from your computer. Before sharing it, add authentication and filter searches by what each user is allowed to read.
- **PDF chunks stop at page breaks,** and complex tables or scans aren't handled.
- **The retrieval models are for English.** `BAAI/bge-reranker-v2-m3` and a multilingual embedder are open alternatives. The BM25 stemmer and stop words would need changing too.

# Ideas to extend it

1. Permission filters on search results
2. An entailment check on each claim
3. Streaming answers and follow-up questions
4. The evaluation running in GitHub Actions, failing when hit@5 drops

# Results

Measured with qwen3:4b-instruct on a MacBook Air. Raw output is in `results/`.

| Right section ranked first | Original (20) | Held-out (10) | Total |
|---|---|---|---|
| hybrid+rerank | 19 | 10 | 29/30 |
| dense | 19 | 9 | 28/30 |
| hybrid | 18 | 7 | 25/30 |
| bm25 | 17 | 7 | 24/30 |

| Answers | Right document cited | Correctly declined |
|---|---|---|
| Original questions, first prompt | 15/20 | 4/4 |
| Original questions, improved prompt | 18/20 | 4/4 |
| Held-out questions | 9/10 | 5/5 |

These are small test sets over six short documents. The score checks which
document was cited, not whether the answer is complete: a manual review of the
held-out answers found no false statements and one incomplete answer.
