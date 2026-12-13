# Multimodal RAG

A question-answering app over your own PDFs. It is a FastAPI backend that stores chunks in PostgreSQL with pgvector and uses Google Gemini for embeddings and answers.

## Features

- Ingestion splits each PDF into text chunks and embeds them with `gemini-embedding-001`. It also extracts the images and stores a reference to each one, but images are not embedded or searched yet.
- Search finds the chunks closest to the question with pgvector.
- The `/ask` endpoint answers from the top chunks with `gemini-3.5-flash-lite` and returns the sources it used.
- `index.html` is the chat page, with PDF upload.

## Demo

https://github.com/user-attachments/assets/b9abde3c-690a-4888-b6ee-36525ac3b630

## Prerequisites

- Python 3.12 or newer (the pinned numpy needs 3.12; tested on 3.14, the version CI uses)
- Docker and Docker Compose (to run the PostgreSQL + pgvector instance)
- A `.env` file with your Google Gemini API key:
  ```env
  GEMINI_API_KEY=your_api_key_here
  # Optional; defaults to the database in docker-compose.yml
  DATABASE_URL=postgresql://rag_user:rag_password@localhost:5432/rag_db
  ```

## Getting started

1. Install the Python dependencies, inside a virtual environment (`venv`):
   ```bash
   pip install -r requirements.txt
   ```

2. Start PostgreSQL with pgvector from the included Docker configuration:
   ```bash
   docker-compose up -d
   ```

3. Start the backend:
   ```bash
   uvicorn main:app --reload
   ```

4. Open `index.html` in a browser, or serve it with any local web server (for example VS Code's Live Server extension).

## Folder structure

If the repository grows, the app code could be split into:
- `/src`: backend code such as `main.py` and `ingest.py`
- `/frontend`: `index.html` and static assets
- `/tests`: scratch validation scripts such as `test_dim.py`

`.gitignore` excludes the uploaded `pdfs/` and the extracted `images/`.

## Evaluation

On 30 held-out test questions, the unchanged app answered 27/30 correctly (90.0%), found a gold page in the top 5 for 24/25 answerable questions (96.0%), and refused all 5/5 unanswerable ones.
None of the four changes beat it on dev. 512-token chunks tied on correctness; hybrid BM25 search and reranking cut it from 49/50 to 46/50.
All 30 test answers were faithful to their retrieved context, and 4 of the 5 dev failures came from retrieval.

### Setup

- 80 questions over the 6 course PDFs. All tuning and choices used the 50 dev questions; the 30 test questions were run once per config, at the end. Each question has a gold answer, gold pages, and one of five types: single fact, paraphrased, multi-chunk, numeric/table, unanswerable. The questions were drafted with LLM assistance and every gold page was checked against the PDFs; `questions.jsonl` records this as `"source": "llm_assisted"`.
- Retrieval metrics are page-level: hit@5, recall@5 and MRR against the gold pages.
- An LLM judge (`gemma-4-31b-it`, temperature 0, fixed seed, JSON output) grades each answer with a written rubric for correctness, faithfulness to the retrieved context, and refusal. Answers come from `gemini-3.5-flash-lite`, the same model as the app, and embeddings from `gemini-embedding-001`.
- Each config makes one change to the unchanged baseline. Full per-question results are in `results/`; [results/report.md](results/report.md) is generated from them.

### Ablation (dev, 50 questions)

| config | change | hit@5 | MRR | correct | faithful | refuses unanswerable | false refusals | p95 latency |
|---|---|---|---|---|---|---|---|---|
| **baseline** | the current app, unchanged | 41/42 (97.6%) | 0.885 | 49/50 (98.0%) | 50/50 | 8/8 | 1/42 | 1.98s |
| chunk512_overlap | 512-token chunks, 64-token overlap | 41/42 (97.6%) | 0.854 | 49/50 (98.0%) | 50/50 | 8/8 | 1/42 | 2.21s |
| hybrid_bm25 | BM25 + vector, reciprocal rank fusion | 40/42 (95.2%) | 0.838 | 46/50 (92.0%) | 49/50 | 8/8 | 2/42 | 2.03s |
| hybrid_rerank | cross-encoder rerank of top 20 to top 5 | 39/42 (92.9%) | 0.787 | 46/50 (92.0%) | 50/50 | 8/8 | 3/42 | 4.54s |
| hybrid_rerank_refuse | refuse below a dev-tuned reranker score | 39/42 (92.9%) | 0.787 | 46/50 (92.0%) | 50/50 | 8/8 | 3/42 | 4.86s |

The baseline and chunk512_overlap tie on correctness; the baseline ranks gold pages higher (MRR 0.885 vs 0.854) and is faster, so it is the config carried to test. BM25 hurts because the slides use abbreviations the questions spell out ("BFS" vs "breadth-first search"), so keyword ranks pull correct vector results down; the damage falls on paraphrased and multi-chunk questions. The refusal threshold tuned to 0 on dev, because the answer model already refused every unanswerable question and any higher threshold only refused answerable ones. That config therefore gives the same answers as hybrid_rerank.

### Test (run once, 30 questions)

| config | hit@5 | MRR | correct | faithful | refuses unanswerable | false refusals | p95 latency |
|---|---|---|---|---|---|---|---|
| **baseline** | 24/25 (96.0%) | 0.837 | 27/30 (90.0%) | 30/30 | 5/5 | 3/25 | 1.36s |
| chunk512_overlap | 23/25 (92.0%) | 0.807 | 26/30 (86.7%) | 30/30 | 5/5 | 4/25 | 1.55s |

With 30 test questions, one question is 3.3 points, so the 1-question gap between these two configs is not meaningful. It shows that larger chunks do not help on these slides; it does not show that the baseline is better.

### By question type (dev)

![Correct answers by question type](results/accuracy_by_type.png)

Both configs answer every single-fact, paraphrased, multi-chunk and unanswerable question correctly; each misses 1 of 8 numeric/table questions.

### Judge vs human agreement

I labelled 30 dev answers by hand without seeing the judge's labels. Exact agreement was 22/30 (73.3%), correct-vs-not 23/30 (76.7%), and Cohen's kappa 0.30. The judge never graded an answer correct that I graded wrong. All 8 disagreements were about strictness, and in 6 of them I said partial where the judge said correct. The correctness numbers above are therefore upper bounds. The judge is lenient on incomplete answers for every config alike, so the comparison between configs still holds.

### Error analysis (dev, confirmed by hand)

| config | failures | retrieval miss | generation error | bad question |
|---|---|---|---|---|
| baseline | 1 | 1 | 0 | 0 |
| hybrid_rerank | 4 | 3 | 1 | 0 |

In every retrieval miss the model said it did not know; it never guessed. In the one generation error (dev_38, bin means), the model was given the three bins and could have computed their means, but said the values were missing.

### What I learned

- Hybrid BM25 search and cross-encoder reranking, the usual next steps for RAG, made this system worse. They cut dev correctness from 49/50 to 46/50, and reranking more than doubled p95 latency (1.98s to 4.54s). The slides use abbreviations that the questions spell out ("BFS" vs "breadth-first search"), so keyword ranks pushed good vector results out of the top 5. I would not have caught this without the eval, and I would measure any retrieval change on the real documents before shipping it.
- Retrieval is the bottleneck, and page-level hit@5 makes it look better than it is. 4 of 5 dev failures were retrieval misses. hit@5 also counts a hit when any gold page is retrieved, even if the slide with the key fact is missing: on test_14 the GA mutation slide was retrieved, but the next slide, which says why mutation is used, was not. My next step would be slide-aware chunking (one chunk per slide, with its title) and gold labels that point at the fact as well as the page.
- I checked the LLM judge against my own blind labels before using its numbers. It agreed 73% of the time (Cohen's kappa 0.30), never passed an answer I marked wrong, and gave full marks to 6 answers I marked partial. So I treat its correctness scores as an upper bound and use them to compare configs with each other.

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
