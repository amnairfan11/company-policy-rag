# src/ — Core Modules

Each module handles one responsibility in the RAG pipeline. They are designed to be used independently or composed together via `rag_pipeline.py`.

## Module Overview

### `config.py` — Configuration
Loads all settings from environment variables with sensible defaults. Import any setting directly:
```python
from src.config import CHUNK_SIZE, OLLAMA_EMBED_MODEL
```

### `pdf_loader.py` — PDF Extraction
Scans the `Policies/` folder and extracts text from each PDF using PyMuPDF.
```python
from src.pdf_loader import load_all_policies
documents = load_all_policies()  # list of {"text", "source", "page_count", "file_path"}
```

### `chunker.py` — Text Chunking
Splits documents into overlapping chunks using a recursive character splitter (paragraph → sentence → word boundaries).
```python
from src.chunker import chunk_documents
chunks = chunk_documents(documents)  # list of Chunk objects
```

### `embedder.py` — Embedding Generation
Connects to a local Ollama instance to generate vector embeddings.
```python
from src.embedder import OllamaEmbedder
embedder = OllamaEmbedder()
vector = embedder.embed_text("What is the leave policy?")
vectors = embedder.embed_batch(["chunk1", "chunk2"])
```

### `vector_store.py` — ChromaDB Storage
Manages a persistent ChromaDB collection for upserting and querying embeddings.
```python
from src.vector_store import ChromaStore
store = ChromaStore()
store.add_chunks(chunk_dicts, embeddings)
results = store.query(query_embedding, top_k=5)
```

### `retriever.py` — Semantic Retrieval
Combines the embedder and vector store into a single retrieval interface.
```python
from src.retriever import PolicyRetriever
retriever = PolicyRetriever()
chunks = retriever.retrieve("How many leaves do I get?")
context = retriever.retrieve_with_context("How many leaves do I get?")
```

### `generator.py` — Answer Generation
Calls a local Ollama LLM (e.g. Llama 3.2) with retrieved context to produce grounded answers.
```python
from src.generator import OllamaGenerator
gen = OllamaGenerator()
result = gen.generate(query="...", context="...")
```

### `rag_pipeline.py` — Orchestrator
Ties everything together. Use this for both ingestion and querying.
```python
from src.rag_pipeline import RAGPipeline
pipeline = RAGPipeline()
pipeline.ingest()
result = pipeline.query("What is the probation period?")
```

## Data Flow

```
Ingestion:  PDFs → pdf_loader → chunker → embedder → vector_store
Querying:   Question → embedder → vector_store → retriever → generator → Answer
```
