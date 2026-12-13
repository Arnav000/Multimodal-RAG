# Multimodal RAG Project

This repository contains a full-stack Multimodal Retrieval-Augmented Generation (RAG) backend powered by **FastAPI**, **PostgreSQL/pgvector**, and **Google Gemini** integration.

## Features

- **Document Ingestion:** Processes PDF files extracting text (and theoretically images) chunks.
- **Vector Search:** Converts text into embeddings (via `gemini-embedding-001`) and performs fast similarity searches using `pgvector`.
- **Chat API:** Uses context mapped from vector searches to answer user queries with `gemini-3.5-flash-lite`.
- **Frontend UI:** Interactive Chat and Document uploading natively in `index.html`.

## Working

https://github.com/user-attachments/assets/b9abde3c-690a-4888-b6ee-36525ac3b630

## Prerequisites

- Python 3.9+
- Docker and Docker Compose (to run the PostgreSQL + pgvector instance)
- A `.env` file containing your valid **Google Gemini API Key**:
  ```env
  GEMINI_API_KEY=your_api_key_here
  ```

## Getting Started

1. **Install Python Dependencies:**
   Make sure you use a virtual environment (`venv`).
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Database:**
   Use the included docker configuration to effortlessly boot a pgvector compatible PostgreSQL wrapper.
   ```bash
   docker-compose up -d
   ```

3. **Start the FastAPI Backend:**
   Run the backend locally using `uvicorn`.
   ```bash
   uvicorn main:app --reload
   ```

4. **Access the Frontend:**
   Open `index.html` in your web browser, or serve it securely via your preferred web server tool (e.g. VS Code's Live Server extension).

## Recommended Folder Structure

When the repository grows, consider separating the structure logically to keep it organized:
- `/src` - Core backend logic like `main.py`, `ingest.py`, etc.
- `/frontend` - Contains UI files such as `index.html` and static assets.
- `/tests` - Scratchpad validation scripts such as `test_dim.py`.

*Note: User-supplied `pdfs` and vector-mapped `images` are excluded by default via `.gitignore`.*

## Evaluation

**On 30 held-out test questions, the unchanged app answered 27/30 correctly (90.0%), found a gold page in the top 5 for 24/25 answerable questions (96.0%), and refused all 5/5 unanswerable ones.**
**None of the four changes beat it on dev: 512-token chunks tied on correctness, and hybrid BM25 search and reranking cut correctness from 49/50 to 46/50.**
**Every answer on test was faithful to its retrieved context (30/30). 4 of 5 dev failures were retrieval misses, not generation errors.**

### Setup

- 80 questions over the 6 course PDFs: 50 dev (for every choice and tuning) and 30 test (run once per config, at the end). Each question has hand-checked gold pages and a gold answer, and is tagged with one of five types: single fact, paraphrased, multi-chunk, numeric/table, unanswerable. The questions were drafted with LLM assistance and every gold page was checked against the PDFs; `questions.jsonl` records this as `"source": "llm_assisted"`.
- Retrieval metrics are page-level: hit@5, recall@5 and MRR against the gold pages.
- Answers are graded by an LLM judge (`gemma-4-31b-it`, temperature 0, fixed seed, JSON schema) with a written rubric for correctness, faithfulness to the retrieved context, and refusal. The answer model is `gemini-3.5-flash-lite`, the same as the app; embeddings are `gemini-embedding-001`.
- One change per config, each against the unchanged baseline. Full per-question results are in `results/`; [results/report.md](results/report.md) is generated from them.

### Ablation (dev, 50 questions)

| config | change | hit@5 | MRR | correct | faithful | refuses unanswerable | false refusals | p95 latency |
|---|---|---|---|---|---|---|---|---|
| **baseline** | the current app, unchanged | 41/42 (97.6%) | 0.885 | 49/50 (98.0%) | 50/50 | 8/8 | 1/42 | 1.98s |
| chunk512_overlap | 512-token chunks, 64-token overlap | 41/42 (97.6%) | 0.854 | 49/50 (98.0%) | 50/50 | 8/8 | 1/42 | 2.21s |
| hybrid_bm25 | BM25 + vector, reciprocal rank fusion | 40/42 (95.2%) | 0.838 | 46/50 (92.0%) | 49/50 | 8/8 | 2/42 | 2.03s |
| hybrid_rerank | cross-encoder rerank of top 20 to top 5 | 39/42 (92.9%) | 0.787 | 46/50 (92.0%) | 50/50 | 8/8 | 3/42 | 4.54s |
| hybrid_rerank_refuse | refuse below a dev-tuned reranker score | 39/42 (92.9%) | 0.787 | 46/50 (92.0%) | 50/50 | 8/8 | 3/42 | 4.86s |

The baseline and chunk512_overlap tie on correctness; the baseline ranks gold pages higher (MRR 0.885 vs 0.854) and is faster, so it is the config carried to test. BM25 hurts because the slides use abbreviations the questions spell out ("BFS" vs "breadth-first search"), so keyword ranks pull correct vector results down; the damage falls on paraphrased and multi-chunk questions. The refusal threshold tuned to 0 on dev: the answer model already refused every unanswerable question, so any higher threshold only refused answerable ones. That config is therefore the same as hybrid_rerank.

### Test (run once, 30 questions)

| config | hit@5 | MRR | correct | faithful | refuses unanswerable | false refusals | p95 latency |
|---|---|---|---|---|---|---|---|
| **baseline** | 24/25 (96.0%) | 0.837 | 27/30 (90.0%) | 30/30 | 5/5 | 3/25 | 1.36s |
| chunk512_overlap | 23/25 (92.0%) | 0.807 | 26/30 (86.7%) | 30/30 | 5/5 | 4/25 | 1.55s |

**Sample size:** with 30 test questions, one question is 3.3 points, so the 1-question gap between these two configs is not meaningful. The result supports "larger chunks do not help here", not "the baseline is better".

### By question type (dev)

![Correct answers by question type](results/accuracy_by_type.png)

Both configs answer every single-fact, paraphrased, multi-chunk and unanswerable question correctly; each misses 1 of 8 numeric/table questions.

### Judge vs human agreement

On 30 dev answers labelled by hand without seeing the judge's labels: **exact agreement 22/30 (73.3%), correct-vs-not 23/30 (76.7%), Cohen's kappa 0.30.** The judge never graded an answer correct that the human graded wrong. All 8 disagreements are about strictness: in 6 the human said partial where the judge said correct. Read the correctness numbers above as upper bounds; the judge is lenient on incomplete answers, equally for every config, so the comparison between configs still holds.

### Error analysis (dev, confirmed by hand)

| config | failures | retrieval miss | generation error | bad question |
|---|---|---|---|---|
| baseline | 1 | 1 | 0 | 0 |
| hybrid_rerank | 4 | 3 | 1 | 0 |

In every retrieval miss the model said it did not know instead of guessing. The one generation error (dev_38, bin means) is an answer the model could have computed from the bins it was given but declined to.

### What I learned

- **The standard upgrades made this system worse, and only the eval showed it.** Hybrid BM25 search and cross-encoder reranking are the usual next steps for RAG. Here they cut dev correctness from 49/50 to 46/50, and reranking more than doubled p95 latency (1.98s to 4.54s). The cause is the corpus: the slides use abbreviations the questions spell out ("BFS" vs "breadth-first search"), so keyword ranks were noise that pushed good vector results out of the top 5. Whether a retrieval technique helps depends on the documents, so I would measure it before shipping it.
- **The bottleneck is retrieval, and hit@5 overstates how good retrieval is.** 4 of 5 dev failures were retrieval misses, and in each one the model said it didn't know instead of guessing. Page-level hit@5 also counts a hit when any gold page is retrieved, even if the slide holding the key fact is missing: on test_14 the GA mutation slide was retrieved but the next slide, which says why mutation is used, was not. My next step would be slide-aware chunking (one chunk per slide, with its title) and gold labels for the fact itself, not only the page.
- **An LLM judge needs checking before its numbers mean anything.** Against my own blind labels the judge agreed 73% of the time (Cohen's kappa 0.30). It never passed an answer I marked wrong, but it gave full marks to 6 answers I marked partial. So I report correctness as an upper bound, and I compare configs rather than trusting absolute scores. The same check-before-trust habit showed up in refusals: the dev-tuned refusal threshold came out at 0, because the answer model already refused every unanswerable question on its own.

### How to reproduce

```bash
pip install -r requirements.txt               # GEMINI_API_KEY in .env (gitignored)
python -m eval.schema                         # checks questions.jsonl against the PDFs
python -m eval.run --config configs/baseline.yaml --split dev   # repeat for each config in configs/
python -m eval.tune_refusal --write           # sets the threshold in hybrid_rerank_refuse.yaml, from dev only
python -m eval.judge_calibration export --config hybrid_bm25    # then label the CSV and run: score
python -m eval.error_analysis export --config baseline          # then confirm the CSV and run: summarize
python -m eval.report                         # rebuilds results/report.md and the chart
python -m eval.run --config configs/baseline.yaml --split test  # once per config; reruns are refused
python -m pytest eval/tests -q                # unit tests, no API calls
python -m eval.ci check                       # offline retrieval gate used in CI
```

All model calls are cached in `eval/.cache/llm.sqlite`, so reruns cost nothing and resume after a quota stop. Everything here fits in the Gemini free tier.
