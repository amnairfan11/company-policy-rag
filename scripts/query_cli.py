"""
CLI Query Tool
==============
Interactive command-line interface for querying company policy documents.

Usage:
    python -m scripts.query_cli                        # interactive mode
    python -m scripts.query_cli -q "How many leaves?"  # single question
    python -m scripts.query_cli --retrieve-only        # no LLM, just chunks

Run from project root:
    python -m scripts.query_cli
"""

import argparse
import logging
import os
import sys

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("query_cli")

COMPANY_NAME = os.getenv("COMPANY_NAME", "Company")


def print_header():
    print("\n" + "=" * 60)
    print(f"  {COMPANY_NAME} Policy Assistant (CLI)")
    print("  Type your question, or 'quit' to exit")
    print("=" * 60 + "\n")


def print_result(result: dict):
    """Pretty-print a query result."""
    print("\n" + "-" * 60)
    print("ANSWER:")
    print("-" * 60)
    print(result["answer"])
    print("\n" + "-" * 60)
    print("SOURCES:")
    print("-" * 60)
    for i, src in enumerate(result.get("sources", []), 1):
        score = src.get("score", "N/A")
        name = src.get("source", "unknown")
        print(f"  {i}. {name} (relevance: {score})")
    print("-" * 60)

    # TAT breakdown
    tat = result.get("tat", {})
    if tat:
        print(
            f"TAT: {tat.get('total_ms', 0):.0f}ms total "
            f"(retrieval: {tat.get('retrieval_ms', 0):.0f}ms, "
            f"generation: {tat.get('generation_ms', 0):.0f}ms)"
        )

    usage = result.get("usage", {})
    if usage:
        print(f"Tokens: {usage.get('total_tokens', 'N/A')} | Model: {result.get('model', 'N/A')}")
    print()


def print_chunks(chunks: list[dict]):
    """Pretty-print retrieved chunks (retrieve-only mode)."""
    print("\n" + "-" * 60)
    print(f"RETRIEVED {len(chunks)} CHUNKS:")
    print("-" * 60)
    for i, chunk in enumerate(chunks, 1):
        print(f"\n[{i}] Source: {chunk['source']} | Score: {chunk['score']}")
        print(f"    {chunk['text'][:300]}...")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Query company policy documents via RAG."
    )
    parser.add_argument(
        "-q", "--question",
        type=str,
        default=None,
        help="Ask a single question (non-interactive mode).",
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Only retrieve relevant chunks, skip answer generation.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Filter results to a specific source document filename.",
    )
    args = parser.parse_args()

    # ── Initialize pipeline ───────────────────────────────────────────────
    from src.rag_pipeline import RAGPipeline
    from src.embedder import OllamaEmbedder, pull_model_if_missing
    from src.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL, OLLAMA_LLM_MODEL

    embedder = OllamaEmbedder()
    if not embedder.is_available():
        print("ERROR: Ollama is not running. Start with: ollama serve")
        sys.exit(1)

    # Auto-pull models if not already present
    print("\nChecking required models...")
    try:
        pull_model_if_missing(OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL)
        pull_model_if_missing(OLLAMA_BASE_URL, OLLAMA_LLM_MODEL)
    except RuntimeError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    print()

    pipeline = RAGPipeline(embedder=embedder)

    if pipeline.store.count == 0:
        print("WARNING: Vector store is empty. Run ingestion first:")
        print("  python -m scripts.ingest")
        sys.exit(1)

    # ── Single question mode ──────────────────────────────────────────────
    if args.question:
        if args.retrieve_only:
            chunks = pipeline.retrieve_only(
                args.question, top_k=args.top_k, source_filter=args.source
            )
            print_chunks(chunks)
        else:
            result = pipeline.query(
                args.question, top_k=args.top_k, source_filter=args.source
            )
            print_result(result)
        return

    # ── Interactive mode ──────────────────────────────────────────────────
    print_header()
    status = pipeline.status()
    print(f"  Store: {status['documents_in_store']} chunks indexed")
    print(f"  Sources: {len(status['indexed_sources'])} documents\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if question.lower() == "status":
            status = pipeline.status()
            for k, v in status.items():
                print(f"  {k}: {v}")
            continue

        if args.retrieve_only:
            chunks = pipeline.retrieve_only(
                question, top_k=args.top_k, source_filter=args.source
            )
            print_chunks(chunks)
        else:
            try:
                result = pipeline.query(
                    question, top_k=args.top_k, source_filter=args.source
                )
                print_result(result)
            except Exception as e:
                print(f"\nError: {e}")
                print("Tip: Use --retrieve-only to skip LLM generation.\n")


if __name__ == "__main__":
    main()
