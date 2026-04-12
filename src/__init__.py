"""
Policy RAG - Source Package
============================
Modular RAG system for querying company policy documents.

Modules:
    - config: Centralized configuration and environment settings
    - pdf_loader: PDF document parsing and text extraction
    - chunker: Text chunking with overlap strategies
    - embedder: Embedding generation via Ollama
    - vector_store: ChromaDB vector storage and management
    - retriever: Semantic search and document retrieval
    - generator: Answer generation via Ollama LLM
    - rag_pipeline: End-to-end RAG orchestration
"""

__version__ = "1.0.0"
