"""
Vector Store Module
===================
Manages ChromaDB for persistent vector storage and similarity search.

Responsibilities:
    - Initialize / connect to a persistent ChromaDB instance
    - Add document chunks with their embeddings and metadata
    - Query for similar chunks by embedding vector
    - Reset / delete collections

Usage:
    from src.vector_store import ChromaStore

    store = ChromaStore()
    store.add_chunks(chunks, embeddings)
    results = store.query(query_embedding, top_k=5)
"""

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings

from src.config import CHROMA_DB_DIR, CHROMA_COLLECTION_NAME

logger = logging.getLogger(__name__)


class ChromaStore:
    """
    Wrapper around ChromaDB for storing and querying policy embeddings.

    Attributes:
        persist_dir:     Path to the ChromaDB storage directory.
        collection_name: Name of the ChromaDB collection.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.persist_dir = persist_dir or str(CHROMA_DB_DIR)
        self.collection_name = collection_name or CHROMA_COLLECTION_NAME

        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB collection '{self.collection_name}' ready "
            f"({self._collection.count()} existing documents)"
        )

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def count(self) -> int:
        """Number of documents currently in the collection."""
        return self._collection.count()

    # ── Add Documents ─────────────────────────────────────────────────────

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """
        Add chunked documents with their embeddings to ChromaDB.

        Args:
            chunks:     List of chunk dicts (must have 'text', 'source',
                        'chunk_index', 'start_char', 'end_char').
            embeddings: Corresponding embedding vectors.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"
            )

        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{chunk['source']}::chunk_{chunk['chunk_index']}"
            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append({
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
                "doc_type": chunk.get("doc_type", ""),
                "description": chunk.get("description", ""),
            })

        # ChromaDB supports batched upserts
        batch_size = 500
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        logger.info(f"Upserted {len(ids)} chunks into ChromaDB")

    # ── Query ─────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> dict:
        """
        Find the most similar chunks to a query embedding.

        Args:
            query_embedding: The query vector.
            top_k:           Number of results to return.
            where:           Optional metadata filter (ChromaDB where clause).

        Returns:
            ChromaDB query result dict with keys:
                ids, documents, metadatas, distances
        """
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        return results

    def keyword_query(
        self,
        query_embedding: list[float],
        keyword: str,
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> dict:
        """
        Find chunks that contain a specific keyword, ranked by similarity.

        Uses ChromaDB's where_document $contains filter to only return
        chunks whose text includes the keyword, then ranks them by
        embedding similarity.

        Args:
            query_embedding: The query vector for ranking.
            keyword:         Keyword that must appear in the chunk text.
            top_k:           Number of results to return.
            where:           Optional metadata filter (e.g., doc_type).

        Returns:
            ChromaDB query result dict (same format as query()).
        """
        try:
            kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "where_document": {"$contains": keyword},
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                kwargs["where"] = where
            results = self._collection.query(**kwargs)
            return results
        except Exception as e:
            logger.warning(f"Keyword query failed for '{keyword}': {e}")
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

    # ── Management ────────────────────────────────────────────────────────

    def reset_collection(self) -> None:
        """Delete and recreate the collection (destructive)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Collection '{self.collection_name}' has been reset")

    def list_sources(self) -> list[str]:
        """Return a list of unique source filenames in the collection."""
        results = self._collection.get(include=["metadatas"])
        sources = set()
        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
        return sorted(sources)
