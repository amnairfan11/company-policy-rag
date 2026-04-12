# scripts/ — Runnable Scripts

## `ingest.py` — Policy Ingestion

Loads all PDFs from `Policies/`, chunks them, generates embeddings via Ollama, and stores everything in ChromaDB.

```bash
python -m scripts.ingest           # incremental (upserts new/changed docs)
python -m scripts.ingest --reset   # wipe collection and re-ingest everything
```

## `query_cli.py` — CLI Query Tool

Interactive command-line interface for asking questions about policies.

```bash
python -m scripts.query_cli                                  # interactive mode
python -m scripts.query_cli -q "What is the leave policy?"   # single question
python -m scripts.query_cli --retrieve-only                  # skip LLM, show raw chunks
python -m scripts.query_cli --top-k 10                       # retrieve more chunks
python -m scripts.query_cli --source "Codeninja-Leave-Policy-2026---Pakistan---001---ver-1.1.pdf"
```

All scripts should be run from the project root directory.
