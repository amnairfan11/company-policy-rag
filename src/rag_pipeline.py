"""
RAG Pipeline Orchestrator
=========================
End-to-end orchestration: ties together ingestion (load → chunk → embed
→ store) and querying (embed query → retrieve → generate answer).

Includes:
    - Source deduplication (shows each document once, with best score)
    - TAT (turnaround time) logging for every query

This module is the main entry point for both the CLI and Web UI.

Usage:
    from src.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline()

    # Ingest all policies
    pipeline.ingest()

    # Ask a question
    result = pipeline.query("What is the leave policy?")
    print(result["answer"])
    print(f"Responded in {result['tat']} seconds")
"""

import logging
from datetime import datetime, timezone
from time import perf_counter
from typing import Optional, TypedDict

from src.pdf_loader import load_all_policies
from src.chunker import chunk_documents
from src.config import QUERY_TAT_LOG_PATH
from src.embedder import OllamaEmbedder
from src.vector_store import ChromaStore
from src.retriever import PolicyRetriever, RetrievedChunk
from src.generator import OllamaGenerator

logger = logging.getLogger(__name__)


class QueryResult(TypedDict):
    """Full result from a RAG query."""
    query: str
    answer: str
    sources: list[dict]
    model: str
    usage: dict
    tat: dict           # turnaround time breakdown


# ── TAT File Logger ──────────────────────────────────────────────────────────

def _get_tat_logger() -> logging.Logger:
    """Create a dedicated file logger for per-query TAT metrics."""
    tat_logger = logging.getLogger("query_tat")
    if tat_logger.handlers:
        return tat_logger

    QUERY_TAT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(QUERY_TAT_LOG_PATH, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    tat_logger.addHandler(handler)
    tat_logger.setLevel(logging.INFO)
    tat_logger.propagate = False

    # Write header if file is new/empty
    try:
        if QUERY_TAT_LOG_PATH.stat().st_size == 0:
            tat_logger.info("timestamp|query|retrieval_ms|generation_ms|total_ms|model|chunks_retrieved")
    except FileNotFoundError:
        tat_logger.info("timestamp|query|retrieval_ms|generation_ms|total_ms|model|chunks_retrieved")

    return tat_logger


# ── Source Deduplication ─────────────────────────────────────────────────────

def _deduplicate_sources(chunks: list[RetrievedChunk]) -> list[dict]:
    """
    Collapse multiple chunks from the same source document into a single
    entry, keeping the best relevance score.
    """
    seen: dict[str, dict] = {}
    for chunk in chunks:
        source = chunk.source
        if source not in seen or chunk.score > seen[source]["score"]:
            seen[source] = {
                "source": source,
                "score": chunk.score,
                "excerpt": chunk.text[:200],
            }
    # Return sorted by score (best first)
    return sorted(seen.values(), key=lambda x: x["score"], reverse=True)


class RAGPipeline:
    """
    Orchestrates the complete RAG pipeline.

    Manages the lifecycle of ingestion and querying, keeping all
    components loosely coupled and individually replaceable.
    """

    def __init__(
        self,
        embedder: Optional[OllamaEmbedder] = None,
        store: Optional[ChromaStore] = None,
        retriever: Optional[PolicyRetriever] = None,
        generator: Optional[OllamaGenerator] = None,
    ):
        self.embedder = embedder or OllamaEmbedder()
        self.store = store or ChromaStore()
        self.retriever = retriever or PolicyRetriever(
            embedder=self.embedder, store=self.store
        )
        # Generator is lazy-loaded (avoids connection at import time)
        self._generator = generator
        self._tat_logger = _get_tat_logger()

    @property
    def generator(self) -> OllamaGenerator:
        """Lazy-load the generator."""
        if self._generator is None:
            self._generator = OllamaGenerator()
        return self._generator

    # ── Ingestion ─────────────────────────────────────────────────────────

    def ingest(self, reset: bool = False) -> dict:
        """
        Run the full ingestion pipeline:
        1. Load PDFs from the Policies folder
        2. Chunk documents
        3. Generate embeddings via Ollama
        4. Store in ChromaDB

        Args:
            reset: If True, clear the existing collection first.

        Returns:
            Summary dict with counts.
        """
        if reset:
            logger.info("Resetting vector store collection...")
            self.store.reset_collection()

        # Step 1: Load
        logger.info("Step 1/4: Loading PDF documents...")
        documents = load_all_policies()
        if not documents:
            raise RuntimeError("No documents loaded. Check the Policies folder.")

        # Step 2: Chunk
        logger.info("Step 2/4: Chunking documents...")
        chunks = chunk_documents(documents)

        # Step 3: Embed
        logger.info("Step 3/4: Generating embeddings via Ollama...")
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_batch(texts)

        # Step 4: Store
        logger.info("Step 4/4: Storing in ChromaDB...")
        chunk_dicts = [c.to_dict() for c in chunks]
        self.store.add_chunks(chunk_dicts, embeddings)

        summary = {
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "embeddings_generated": len(embeddings),
            "total_stored": self.store.count,
        }
        logger.info(f"Ingestion complete: {summary}")
        return summary

    # ── Querying ──────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        top_k: int = 5,
        source_filter: Optional[str] = None,
    ) -> QueryResult:
        """
        Answer a question using the RAG pipeline:
        1. Retrieve relevant chunks
        2. Build context
        3. Generate answer via Ollama LLM

        Args:
            question:      The user's question.
            top_k:         Number of context chunks to retrieve.
            source_filter: Optional source document filter.

        Returns:
            QueryResult with answer, sources, model, usage, and TAT.
        """
        # ── Retrieval (timed) ─────────────────────────────────────────────
        t0 = perf_counter()
        retrieved_chunks = self.retriever.retrieve(
            query=question, top_k=top_k, source_filter=source_filter
        )
        context = self.retriever.format_context(retrieved_chunks)
        retrieval_ms = round((perf_counter() - t0) * 1000, 1)

        # ── Generation (timed) ────────────────────────────────────────────
        t1 = perf_counter()
        response = self.generator.generate(query=question, context=context)
        generation_ms = round((perf_counter() - t1) * 1000, 1)

        total_ms = round(retrieval_ms + generation_ms, 1)

        tat = {
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
        }

        # ── Log TAT to file ───────────────────────────────────────────────
        now = datetime.now(timezone.utc).isoformat()
        safe_query = question.replace("|", " ").replace("\n", " ")[:200]
        self._tat_logger.info(
            f"{now}|{safe_query}|{retrieval_ms}|{generation_ms}|{total_ms}"
            f"|{response['model']}|{len(retrieved_chunks)}"
        )

        return QueryResult(
            query=question,
            answer=response["answer"],
            sources=_deduplicate_sources(retrieved_chunks),
            model=response["model"],
            usage=response["usage"],
            tat=tat,
        )

    def retrieve_only(
        self,
        question: str,
        top_k: int = 5,
        source_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Retrieve relevant chunks without generating an answer.
        Useful for debugging or when no LLM is available.

        Args:
            question:      The user's question.
            top_k:         Number of chunks to return.
            source_filter: Optional source filter.

        Returns:
            List of chunk dicts with text, source, and score.
        """
        chunks = self.retriever.retrieve(
            query=question, top_k=top_k, source_filter=source_filter
        )
        return [c.to_dict() for c in chunks]

    # ── Info ──────────────────────────────────────────────────────────────

    def status(self) -> dict:
        """Return current pipeline status."""
        return {
            "ollama_available": self.embedder.is_available(),
            "embed_model": self.embedder.model,
            "collection": self.store.collection_name,
            "documents_in_store": self.store.count,
            "indexed_sources": self.store.list_sources(),
        }
