# Bloom: Research Paper Search (arXiv cs.CL, 400 papers)

Phase 1: BM25 + dense retrieval fused with RRF, optional cross-encoder reranking.
Phase 2: learning-to-rank (gradient boosted regression) compared with the Phase 1 fusion.

## Run
```bash
docker compose up --build
```
Open http://localhost:7860 once the terminal shows the server is running.
The first build downloads the libraries and models, so it takes a while.

## Demo video
https://drive.google.com/file/d/1IWWbJ6ught9DdHmxrIBrJsAQ6V0GyZfA/view?usp=sharing

## Evaluation report
[reports/evaluation_report.pdf](reports/evaluation_report.pdf)

## Structure
| Path | Content |
|---|---|
| `src/app.py` | the whole system used by Docker |
| `src/search_code.ipynb` | step-by-step notebook (Phase 1 and 2) |
| `src/phase2_ranker.py` | feature engineering |
| `src/prepare_judgments.py` | pooling and judgment sheet |
| `src/collect_corpus.ipynb` | corpus collection |
| `evaluation/` | 20 queries and relevance grades |
| `reports/` | evaluation report and per-query results |
| `ai-history/` | AI usage disclosure |

## Notes
- 87 grades were manually checked after running review code(2-3 changed). 
- Queries with no meaningful match return "No papers found". Only English is supported.
- Bonus: "Diversify results" applies diversity-aware re-ranking using (MMR).
