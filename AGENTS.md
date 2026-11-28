# Project: k8s-support-copilot

Goal: a RAG support copilot over the Kubernetes documentation, with a
golden-set evaluation harness. This is a portfolio project for an LLM
engineer role, so code quality and measurable results matter most.

## Rules
- Python 3.12. All logic lives in `src/` as importable modules, not in notebooks.
- Notebooks in `notebooks/` only call code from `src/`.
- Never hardcode API keys. Read them from environment variables (`.env` locally, Colab Secrets on Colab).
- Add type hints and short docstrings. Keep functions small.
- Every retrieval or prompt change must be measurable: results go to `eval/results/` as CSV or JSON.
- Add a pytest test for each new module in `tests/`.
- Keep dependencies minimal and list them in `requirements.txt`.
- Make small, focused commits with clear messages.

## Structure
- `src/ingest.py`: load and clean docs, chunk them
- `src/retrieve.py`: embeddings, vector search, BM25, hybrid, reranking
- `src/generate.py`: prompt and answer generation with citations
- `src/evaluate.py`: metrics, LLM-as-judge, regression checks
- `data/`: raw and processed docs (large raw files are gitignored)
- `eval/`: golden question set and results