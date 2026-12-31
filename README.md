# RAG Experiment Harness

A test harness that measures a local RAG pipeline and helps find its best configuration. Built during my internship at HAVELSAN (summer 2026).

The harness feeds a fixed set of documents and questions to any RAG pipeline. It scores the answers and the retrieved sources, then saves every run, so configurations can be compared side by side. With it, the answer accuracy of our local RAG went from **11% to 80%** over eight runs.

The RAG under test (`rag-platform/`) later became the retrieval layer of [ai-code-platform](https://github.com/enwsbayar/ai-code-platform).

<p align="center">
  <img src="docs/runs.png" alt="Retrieval and answer accuracy over eight runs. Retrieval jumps from 23% to 86% with bge-m3, answers from 30% to 80% with a 7B model" width="820">
</p>

Two changes did most of the work. Better embeddings found the right file, then a bigger model gave the right answer. The last two runs were more complex and scored lower. (Runs 1 to 4 used an older similarity model for answers, see [Results](#results).)

## How it works

```
documents/ ─────────▶ pipeline.ingest(documents)
test_cases.json ────▶ pipeline.query(question)  for each of 90 questions
                          │
                          ▼
              answer + retrieved chunks + config
                          │
                          ▼
              evaluators.py   (no LLM needed)
              llm_judge.py    (Ollama, optional)
                          │
                          ▼
              results/result.json  (appended, never overwritten)
              export_results.py ──▶ results/result.xlsx
```

Any pipeline can be tested. It only has to implement the `RagPipeline` contract in `rag_interface.py`:

```python
from rag_interface import RagPipeline, QueryResult, RagConfig, RetrievedChunk

class MyRag(RagPipeline):
    def ingest(self, documents: list[Path]) -> None:
        ...  # parse, chunk, embed, index

    def query(self, question: str) -> QueryResult:
        ...  # retrieve, generate
        return QueryResult(answer=..., retrieved_chunks=[...], config=RagConfig(...))
```

`example_rag.py` is a fake pipeline (no LLM, no embeddings) that shows the harness working. `rag_platform_adapter.py` connects the real `rag-platform/`.

## Metrics

| Metric | What it measures |
|---|---|
| Answer accuracy | Semantic similarity between the expected and the generated answer (multilingual sentence-transformers model, token overlap as fallback) |
| Retrieval accuracy | Share of questions where an expected source file was retrieved |
| Precision@k | Share of retrieved chunks that come from an expected source |
| MRR | How high the first correct source ranks |
| LLM judge | An Ollama model decides if the answer is correct |
| Faithfulness | An Ollama model checks if the answer is supported by the retrieved context (hallucination check) |

## Test set

- **33 documents** in many formats: txt, md, rst, org, html, xml, json, ndjson, yaml, csv, tsv, xlsx, docx, Go and Python source.
- **90 questions** (in Turkish), each with an expected answer and the expected source file(s).

## Results

The rule: **change only one variable per run**, so every change in the scores has one cause.

| # | Change | Answer acc. | Retrieval | MRR | LLM judge | Faithful. |
|---|---|---|---|---|---|---|
| 1 | Baseline: `nomic-embed-text`, top-k 8, `qwen2.5-coder:3b` | 11.3% | 0.236 | 0.122 | 0.287 | 0.456 |
| 2 | top-k 8 → 3 | 9.6% | 0.228 | 0.126 | 0.214 | 0.411 |
| 3 | Document embeddings → `bge-m3` (top-k back to 8) | 28.8% | **0.860** | 0.242 | 0.515 | 0.463 |
| 4 | top-k 8 → 5 | 28.4% | 0.856 | 0.241 | 0.514 | 0.553 |
| 5 | Query the code collection only for code-related questions | 29.7%* | 0.856 | **0.793** | 0.535 | **0.588** |
| 6 | LLM → `qwen2.5:7b` | **79.8%** | 0.856 | 0.792 | **0.703** | 0.552 |
| 7 | Semantic chunking instead of recursive (800/100) | 74.1% | 0.804 | 0.715 | 0.598 | 0.564 |
| 8 | `snowflake-arctic-embed2` + hybrid (dense + BM25) + cross-encoder rerank | 72.1% | 0.585 | 0.517 | 0.454 | 0.471 |

\* From run 5 on, answer accuracy uses a multilingual similarity model. The English-only `all-MiniLM-L6-v2` underrated correct Turkish answers, so runs 1–4 are not directly comparable on this column.

**Best configuration: run 6.** What we learned:

- **The embedding model was the bottleneck.** `nomic-embed-text` could not separate relevant from irrelevant chunks in Turkish. Switching to the multilingual `bge-m3` raised retrieval accuracy from 0.24 to 0.86.
- **A smaller top-k does not fix bad embeddings.** Going from 8 to 3 removed noise, but it also removed the right chunk.
- **top-k 5 is the sweet spot.** Same quality as 8, queries 33% faster, and fewer hallucinations.
- **Routing removes noise.** The two code files were filling 4 of 9 context slots on every question. A keyword check that skips the code collection for non-code questions raised MRR 3.3x.
- **After retrieval was fixed, the LLM was the limit.** Moving from a 3B to a 7B model raised answer accuracy from 30% to 80%.
- **More complex is not always better.** Semantic chunking and hybrid search with reranking both scored lower than the simpler run 6 on this test set.

The full per-question results are in `results/result.json` and `results/result.xlsx`.

## Running it

Requirements: Python 3.11+, Docker (for Qdrant), and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
python run_demo.py              # harness with the fake pipeline, no Ollama or Qdrant needed
```

To test the real pipeline:

```bash
cd rag-platform
docker compose up -d            # Qdrant
pip install -r requirements.txt
copy .env.example .env          # pick embedding model, LLM, top-k, chunking here
cd ..
ollama pull bge-m3
ollama pull qwen2.5:7b
python run_platform.py
python export_results.py        # result.json -> result.xlsx
```

When you change the embedding model in `rag-platform/.env`, also change `CODE_COLLECTION` / `DOC_COLLECTION`. Otherwise, the pipeline thinks the files are already indexed and keeps the old embeddings without any error. Set a new `run_name` in `run_platform.py` for each run.

`EXPERIMENT-WORKFLOW.md` and `DENENECEKLER.md` (in Turkish) hold the full experiment log and the list of methods still to try.

## Repository layout

```
rag_interface.py          RagPipeline contract
experiment.py             RagExperiment: runs ingest + all questions, scores, saves
evaluators.py             answer similarity, retrieval hit rate, precision@k, MRR
llm_judge.py              LLM-as-judge: correctness and faithfulness via Ollama
rag_platform_adapter.py   adapter for rag-platform/
run_demo.py / run_platform.py / run_full.py
export_results.py         result.json -> result.xlsx
documents/                test corpus
test_cases/               90 questions with expected answers and sources
results/                  all runs
rag-platform/             the RAG under test: Qdrant, Ollama, tree-sitter, MCP server
```

## Credits

- `rag-platform/` was written by [Zeynep Akçay](https://github.com/zeynepakcayy). The harness and the experiments are mine.
- Most test documents come from the `example-docs` folder of [Unstructured-IO/unstructured](https://github.com/Unstructured-IO/unstructured) (Apache-2.0).
