"""
Retriever Module
================
Handles the retrieval step of the RAG pipeline: takes a user query,
embeds it, and fetches the most relevant document chunks from the
vector store.

Uses **hybrid retrieval** in two stages:
    Stage 1 — Keyword search: extract key terms from the query and use
              ChromaDB's where_document filter to find chunks that literally
              contain those terms. This guarantees city names, policy terms,
              etc. are not missed by pure semantic search.
    Stage 2 — Semantic search: standard cosine-similarity search over
              all chunks for broader context.
    Merge  — De-duplicate, re-score with keyword boost, return top-k.

This solves the "all hospital chunks look the same to embeddings" problem.

Usage:
    from src.retriever import PolicyRetriever

    retriever = PolicyRetriever()
    results = retriever.retrieve("List panel hospitals in Sialkot")
"""

import logging
import re
from dataclasses import dataclass, asdict
from typing import Optional

from src.config import TOP_K_RESULTS
from src.embedder import OllamaEmbedder
from src.vector_store import ChromaStore

logger = logging.getLogger(__name__)

# Boost added to semantic score for each keyword match (fraction-based).
KEYWORD_BOOST = 0.15

# ── Query Intent Detection ───────────────────────────────────────────────────
# Maps keyword patterns to doc_types so the retriever can pre-filter.


# ── Override rules (checked FIRST) ───────────────────────────────────────
# These handle ambiguous queries where an entity keyword (like "hospital")
# co-occurs with an action/process keyword (like "bills", "claim").
# Override rules require ALL "requires" keywords to be present.
_OVERRIDE_RULES: list[dict] = [
    {
        # "bills from non-panel hospital", "non-panel hospital claim"
        "requires_any": ["bill", "bills", "claim", "claims", "reimburse", "reimbursement",
                         "process", "procedure", "how to", "what to do", "what can i",
                         "non-panel", "non panel", "not covered", "out of network"],
        "also_contains": ["hospital", "hospitals"],
        "doc_type": "reference",
        "label": "hospital billing/process → reference",
    },
    {
        # "how to get admitted", "hospitalization process"
        "requires_any": ["admitted", "admission", "pre-authorization", "pre-auth",
                         "authorization", "ipd", "inpatient", "hospitalization",
                         "hospitalize", "sop", "process", "procedure", "steps"],
        "also_contains": ["hospital", "hospitals"],
        "doc_type": "reference",
        "label": "hospital process/IPD → reference",
    },
    {
        # "is XYZ hospital non-reimbursable"
        "requires_any": ["non-reimbursable", "non reimbursable", "not eligible",
                         "blacklist", "blacklisted", "not covered"],
        "also_contains": ["hospital", "hospitals"],
        "doc_type": "non_reimbursable_list",
        "label": "non-reimbursable hospital check → non_reimbursable_list",
    },
    {
        # "insurance coverage for hospital" — about the policy, not hospital list
        "requires_any": ["coverage", "covered", "eligible", "entitlement", "benefit",
                         "insurance policy", "life insurance"],
        "also_contains": ["insurance"],
        "doc_type": "policy",
        "label": "insurance coverage → policy",
    },
]

# ── Standard rules (checked if no override matched) ─────────────────────
_INTENT_RULES: list[dict] = [
    {
        "keywords": ["hospital", "hospitals", "panel", "ppn", "clinic", "dispensary"],
        "doc_type": "hospital_list",
    },
    {
        "keywords": ["non-reimbursable", "non reimbursable", "not eligible", "blacklist"],
        "doc_type": "non_reimbursable_list",
    },
    {
        "keywords": ["ipd", "hospitalization", "pre-authorization", "inpatient", "admission"],
        "doc_type": "reference",
    },
    {
        "keywords": ["reimbursement", "reimburse", "claim", "claims", "bill", "bills"],
        "doc_type": "reference",
    },
    {
        "keywords": ["leave", "annual leave", "sick leave", "casual leave", "maternity", "paternity"],
        "doc_type": "policy",
    },
    {
        "keywords": ["harassment", "discrimination", "anti-harassment"],
        "doc_type": "policy",
    },
    {
        "keywords": ["code of conduct", "conduct", "ethics"],
        "doc_type": "policy",
    },
    {
        "keywords": ["recognition", "award", "employee of the month"],
        "doc_type": "policy",
    },
    {
        "keywords": ["insurance", "life insurance", "coverage"],
        "doc_type": "policy",
    },
    {
        "keywords": ["loan", "salary advance", "advance"],
        "doc_type": "policy",
    },
    {
        "keywords": ["provident fund", "provident", "pf"],
        "doc_type": "policy",
    },
    {
        "keywords": ["resignation", "termination", "notice period", "separation", "exit"],
        "doc_type": "policy",
    },
    {
        "keywords": ["performance", "kpi", "appraisal", "review", "pip"],
        "doc_type": "policy",
    },
    {
        "keywords": ["remote work", "work from home", "wfh", "flexible", "hybrid"],
        "doc_type": "policy",
    },
    {
        "keywords": ["gym", "fitness", "gym passport"],
        "doc_type": "policy",
    },
    {
        "keywords": ["data protection", "privacy", "gdpr"],
        "doc_type": "policy",
    },
    {
        "keywords": ["workplace", "dress code", "office"],
        "doc_type": "policy",
    },
]


def detect_query_intent(query: str) -> Optional[str]:
    """
    Detect the doc_type intent of a query based on keyword rules.

    Uses a two-tier approach:
        1. Override rules: catch ambiguous queries where entity keywords
           (like "hospital") co-occur with action/process keywords
           (like "bills", "claim"). These take priority.
        2. Standard rules: simple keyword-count matching for
           straightforward queries.

    Returns the doc_type string if a clear match is found, else None.
    """
    query_lower = query.lower()

    # ── Tier 1: Override rules (handle ambiguity) ────────────────────
    for rule in _OVERRIDE_RULES:
        has_action = any(kw in query_lower for kw in rule["requires_any"])
        has_entity = any(kw in query_lower for kw in rule.get("also_contains", []))

        if has_action and (has_entity or not rule.get("also_contains")):
            logger.info(
                f"Query intent (override): doc_type={rule['doc_type']} "
                f"[{rule['label']}]"
            )
            return rule["doc_type"]

    # ── Tier 2: Standard keyword scoring ─────────────────────────────
    best_match: Optional[str] = None
    best_score = 0

    for rule in _INTENT_RULES:
        score = sum(1 for kw in rule["keywords"] if kw in query_lower)
        if score > best_score:
            best_score = score
            best_match = rule["doc_type"]

    if best_score > 0:
        logger.info(f"Query intent detected: doc_type={best_match} (score={best_score})")
        return best_match

    return None


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its relevance score and metadata."""
    text: str
    source: str
    chunk_index: int
    score: float          # final hybrid score

    def to_dict(self) -> dict:
        return asdict(self)


# ── Keyword Extraction ───────────────────────────────────────────────────────

_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
    "they", "them", "their", "this", "that", "these", "those",
    "what", "which", "who", "whom", "how", "when", "where", "why",
    "and", "but", "or", "nor", "not", "no", "so", "if", "then",
    "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "up", "out", "about", "into", "over", "after", "before",
    "all", "any", "some", "many", "much", "more", "most", "each",
    "every", "both", "few", "own", "same", "than", "too", "very",
    "just", "also", "now", "here", "there", "only", "even", "still",
    "list", "down", "tell", "give", "show", "get", "find", "please",
}


def _extract_keywords(query: str) -> list[str]:
    """
    Extract meaningful keywords from a query for keyword matching.
    Returns words sorted by length (longest first) so multi-word
    terms like city names get priority.
    """
    words = re.findall(r"[a-zA-Z]+", query.lower())
    keywords = [w for w in words if w not in _STOP_WORDS and len(w) >= 3]
    return sorted(set(keywords), key=len, reverse=True)


def _keyword_score(text: str, keywords: list[str]) -> float:
    """
    Calculate keyword match fraction: how many query keywords appear
    in the chunk text. Returns 0.0 to 1.0.
    """
    if not keywords:
        return 0.0
    text_lower = text.lower()
    matches = sum(1 for kw in keywords if kw in text_lower)
    return matches / len(keywords)


# ── Retriever ────────────────────────────────────────────────────────────────

class PolicyRetriever:
    """
    Retrieves relevant policy chunks for a given query using hybrid
    retrieval (keyword filter + semantic search + re-ranking).
    """

    def __init__(
        self,
        embedder: Optional[OllamaEmbedder] = None,
        store: Optional[ChromaStore] = None,
    ):
        self.embedder = embedder or OllamaEmbedder()
        self.store = store or ChromaStore()

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_RESULTS,
        source_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the most relevant chunks using hybrid retrieval.

        Strategy:
            1. Embed the query
            2. Extract keywords from query
            3. Stage 1: For each keyword, run a keyword-filtered search
               in ChromaDB (where_document $contains) — guarantees chunks
               with the keyword are found even if embedding similarity
               is low.
            4. Stage 2: Run a standard semantic search (no filter) to
               catch broader context.
            5. Merge both result sets, de-duplicate by chunk ID,
               re-score with keyword boost, return top-k.

        Args:
            query:         The user's question.
            top_k:         Number of chunks to return.
            source_filter: Optional filename to restrict results.

        Returns:
            List of RetrievedChunk, sorted by hybrid score (best first).
        """
        # 1. Embed the query
        logger.info(f"Embedding query: {query[:80]}...")
        query_embedding = self.embedder.embed_text(query)

        # 2. Extract keywords
        keywords = _extract_keywords(query)
        logger.info(f"Query keywords: {keywords}")

        # 3. Detect intent → doc_type filter
        intent_type = detect_query_intent(query)

        # Build metadata filter: combine source_filter and/or doc_type
        where = None
        if source_filter and intent_type:
            where = {"$and": [{"source": source_filter}, {"doc_type": intent_type}]}
        elif source_filter:
            where = {"source": source_filter}
        elif intent_type:
            where = {"doc_type": intent_type}

        # ── Stage 1: Keyword-filtered searches ───────────────────────────
        # For each keyword, ask ChromaDB for chunks that contain it.
        # This ensures we don't miss e.g. the "Sialkot" chunk just because
        # its embedding is similar to 200 other city chunks.
        #
        # IMPORTANT: ChromaDB $contains is CASE-SENSITIVE, so we search
        # multiple case variants: lowercase, Title Case, UPPER CASE.
        keyword_chunks: dict[str, RetrievedChunk] = {}  # keyed by chunk_id

        for kw in keywords:
            # Generate case variants to handle ChromaDB's case-sensitive $contains
            variants = list(set([
                kw,                # lowercase (from _extract_keywords)
                kw.title(),        # Title Case (city names: "Lahore", "Sialkot")
                kw.upper(),        # UPPER CASE (some addresses: "LAHORE", "ROAD")
            ]))

            for variant in variants:
                results = self.store.keyword_query(
                    query_embedding=query_embedding,
                    keyword=variant,
                    top_k=top_k,
                    where=where,
                )
                self._merge_results(results, keyword_chunks, keywords)

        logger.info(f"Stage 1 (keyword): found {len(keyword_chunks)} unique chunks")

        # ── Stage 2: Pure semantic search ────────────────────────────────
        semantic_results = self.store.query(
            query_embedding=query_embedding,
            top_k=top_k * 2,
            where=where,
        )
        semantic_chunks: dict[str, RetrievedChunk] = {}
        self._merge_results(semantic_results, semantic_chunks, keywords)
        logger.info(f"Stage 2 (semantic): found {len(semantic_chunks)} unique chunks")

        # ── Merge both stages ────────────────────────────────────────────
        # Keyword results take priority; semantic fills the rest.
        merged = dict(keyword_chunks)
        for chunk_id, chunk in semantic_chunks.items():
            if chunk_id not in merged:
                merged[chunk_id] = chunk
            else:
                # Keep the higher score
                if chunk.score > merged[chunk_id].score:
                    merged[chunk_id] = chunk

        # Sort by hybrid score and take top-k
        all_chunks = sorted(merged.values(), key=lambda c: c.score, reverse=True)
        final = all_chunks[:top_k]

        logger.info(
            f"Hybrid retrieval: {len(final)} chunks returned "
            f"(from {len(merged)} candidates)"
        )
        return final

    def _merge_results(
        self,
        results: dict,
        target: dict[str, RetrievedChunk],
        keywords: list[str],
    ) -> None:
        """
        Parse a ChromaDB result dict into RetrievedChunk objects,
        apply keyword boost, and merge into the target dict (de-duped
        by chunk ID).
        """
        if not results or not results.get("ids") or not results["ids"][0]:
            return

        for i, doc_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            semantic_score = 1.0 - distance

            metadata = results["metadatas"][0][i] if results.get("metadatas") else {}
            text = results["documents"][0][i] if results.get("documents") else ""

            # Hybrid score = semantic + keyword boost
            kw_match = _keyword_score(text, keywords)
            final_score = semantic_score + (KEYWORD_BOOST * kw_match)

            chunk = RetrievedChunk(
                text=text,
                source=metadata.get("source", "unknown"),
                chunk_index=metadata.get("chunk_index", -1),
                score=round(final_score, 4),
            )

            # Keep the higher-scoring entry
            if doc_id not in target or final_score > target[doc_id].score:
                target[doc_id] = chunk

    def retrieve_with_context(
        self,
        query: str,
        top_k: int = TOP_K_RESULTS,
        source_filter: Optional[str] = None,
    ) -> str:
        """
        Retrieve chunks and format them as a single context string
        suitable for passing to the LLM.
        """
        chunks = self.retrieve(query, top_k, source_filter)
        return self.format_context(chunks)

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks as a single prompt-ready context string."""
        if not chunks:
            return "No relevant policy information found."

        context_parts: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Source {i}: {chunk.source}]\n{chunk.text}"
            )

        return "\n\n---\n\n".join(context_parts)
