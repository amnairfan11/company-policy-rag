# Policy RAG

A modular, fully local Retrieval-Augmented Generation (RAG) system for querying company policy documents. Drop in your PDF policies, run one command to ingest them, then ask natural-language questions from the CLI.

Everything runs locally — no cloud APIs, no data leaves your machine.

---

## Architecture

```
┌─────────────┐     ┌───────────┐     ┌──────────────┐     ┌────────────┐
│  PDF Loader  │────▶│  Chunker  │────▶│   Embedder   │────▶│ ChromaDB   │
│ (PyMuPDF)    │     │ Recursive │     │  (Ollama)    │     │ VectorStore│
└─────────────┘     └───────────┘     └──────────────┘     └─────┬──────┘
                                                                  │
                    ┌───────────┐     ┌──────────────┐            │
                    │ Generator │◀────│  Retriever   │◀───────────┘
                    │ (Ollama)  │     │ (Semantic)   │
                    └───────────┘     └──────────────┘
```

## Tech Stack

| Component    | Technology               |
|--------------|--------------------------|
| PDF Parsing  | PyMuPDF                  |
| Embeddings   | Ollama (nomic-embed-text)|
| Vector Store | ChromaDB                 |
| LLM          | Ollama (llama3.2)        |
| Interface    | CLI                      |

---

## Project Structure

```
policy-rag/
├── Policies/                  # ← PUT YOUR PDF DOCUMENTS HERE (gitignored)
├── processed/                 # Auto-generated Markdown from PDFs (gitignored)
├── data/
│   └── chroma_db/             # Persistent vector store (gitignored)
├── src/                       # Core library
│   ├── config.py              # All configuration (reads from .env)
│   ├── pdf_loader.py          # PDF text extraction
│   ├── chunker.py             # Text chunking
│   ├── embedder.py            # Ollama embedding generation
│   ├── vector_store.py        # ChromaDB storage & search
│   ├── retriever.py           # Semantic retrieval
│   ├── generator.py           # Ollama LLM answer generation
│   └── rag_pipeline.py        # End-to-end orchestrator
├── scripts/
│   ├── ingest.py              # Ingest PDFs into the vector store
│   └── query_cli.py           # Interactive CLI query tool
├── system_prompt.example.txt  # Template — copy to system_prompt.txt and customise
├── .env.example               # Environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up environment

```bash
cp .env.example .env
```

Open `.env` and set at minimum:

- `COMPANY_NAME` — used in the CLI header
- `OLLAMA_LLM_MODEL` — the Ollama model you want to use for answers
- `SYSTEM_PROMPT_FILE` — path to your system prompt file (default: `system_prompt.txt`)

### 3. Create your system prompt

```bash
cp system_prompt.example.txt system_prompt.txt
```

Edit `system_prompt.txt` — replace `[COMPANY NAME]` with your company name and fill in one line per document in the DOCUMENT DIRECTORY section. This helps the model route questions to the right policy. The file is gitignored so it never gets committed.

### 4. Add your policy documents

Place all PDF policy files inside the `Policies/` folder:

```
Policies/
├── Leave-Policy-v1.pdf
├── Code-of-Conduct.pdf
├── Remote-Work-Policy.pdf
└── ...
```

Any PDF dropped into this folder will be picked up automatically during ingestion. The folder is gitignored — your documents never get pushed to git.

### 5. Start Ollama

```bash
ollama serve    # start the Ollama server if it's not already running
```

Models are pulled **automatically** on first run — you do not need to `ollama pull` anything manually.

### 6. Ingest policies

```bash
python -m scripts.ingest         # preprocess PDFs + incremental upsert
python -m scripts.ingest --reset # wipe the vector store and re-ingest from scratch
```

Run `--reset` whenever you add or remove documents.

### 7. Query via CLI

```bash
# Interactive mode
python -m scripts.query_cli

# Single question
python -m scripts.query_cli -q "What is the annual leave entitlement?"

# Retrieve chunks only (no LLM — useful for debugging)
python -m scripts.query_cli --retrieve-only -q "maternity leave"

# Filter results to a specific document
python -m scripts.query_cli --source "Leave-Policy-v1.pdf" -q "sick days"
```

---

## Configuration Reference

All settings are controlled via `.env` (see `.env.example` for the full list):

| Variable                  | Default                   | Description                                      |
|---------------------------|---------------------------|--------------------------------------------------|
| `COMPANY_NAME`            | `Acme Corp`               | Displayed in the CLI header                      |
| `OLLAMA_BASE_URL`         | `http://localhost:11434`  | Ollama server address                            |
| `OLLAMA_EMBED_MODEL`      | `nomic-embed-text`        | Model used for embedding documents and queries   |
| `OLLAMA_LLM_MODEL`        | `llama3.2`                | Model used for answer generation                 |
| `OLLAMA_LLM_MAX_TOKENS`   | `1024`                    | Maximum tokens in the generated answer           |
| `OLLAMA_LLM_TEMPERATURE`  | `0.2`                     | Sampling temperature (lower = more factual)      |
| `CHROMA_COLLECTION_NAME`  | `company_policies`        | ChromaDB collection name                         |
| `CHUNK_SIZE`              | `1000`                    | Characters per text chunk                        |
| `CHUNK_OVERLAP`           | `200`                     | Overlap between consecutive chunks               |
| `TOP_K_RESULTS`           | `5`                       | Number of chunks retrieved per query             |
| `SYSTEM_PROMPT_FILE`      | `system_prompt.txt`       | Path to a plain-text file containing the prompt  |
| `SYSTEM_PROMPT`           | *(generic default)*       | Inline prompt (alternative to `SYSTEM_PROMPT_FILE`) |
| `POLICIES_DIR`            | `Policies`                | Folder containing source PDFs                    |
| `PROCESSED_DIR`           | `processed`               | Folder for preprocessed Markdown output          |

### System prompt resolution order

1. `SYSTEM_PROMPT_FILE` — loads the prompt from a `.txt` file (recommended for long, detailed prompts)
2. `SYSTEM_PROMPT` — reads the prompt from the env var directly
3. Built-in generic fallback if neither is set

---

## What gets gitignored

The following are excluded from version control by design:

| Path                  | Reason                                                 |
|-----------------------|--------------------------------------------------------|
| `.env`                | Contains secrets and environment-specific values       |
| `Policies/`           | Company-specific documents — keep off public repos     |
| `processed/`          | Auto-generated from PDFs — reproducible, not needed    |
| `data/`               | Vector store — large binary files, easily re-generated |
| `system_prompt.txt`   | Contains company-specific prompt content               |
| `venv/`               | Local Python environment                               |

To set the project up on a new machine, clone the repo, copy `.env.example` → `.env` and `system_prompt.example.txt` → `system_prompt.txt`, add your PDFs to `Policies/`, then run `python -m scripts.ingest --reset`.

---

## TAT Logging

Every query writes a timing entry to `data/query_tat.log` (pipe-delimited):

```
timestamp | query | retrieval_ms | generation_ms | total_ms | model | chunks_retrieved
```

This file is gitignored. Use it for local performance monitoring.
