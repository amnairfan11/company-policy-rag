"""
Ingestion Script
================
Preprocesses all policy PDFs into structured Markdown, then ingests
them into the vector store — all in one command.

Usage:
    python -m scripts.ingest              # preprocess + incremental upsert
    python -m scripts.ingest --reset      # preprocess + wipe & re-ingest
    python -m scripts.ingest --skip-preprocess   # skip preprocessing step

Run from project root:
    python -m scripts.ingest --reset
"""

import argparse
import logging
import sys
import time

# ── Setup logging ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess & ingest policy PDFs into the vector store."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing data and re-ingest from scratch.",
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip the preprocessing step (use existing processed files).",
    )
    parser.add_argument(
        "--force-preprocess",
        action="store_true",
        help="Re-preprocess all files even if output already exists.",
    )
    args = parser.parse_args()

    # ── Step 1: Preprocess PDFs → Markdown ────────────────────────────────
    if not args.skip_preprocess:
        from src.preprocessor import preprocess_all, PROCESSED_DIR
        import shutil

        logger.info("=" * 60)
        logger.info("  STEP 1: PREPROCESSING PDFs → Markdown")
        logger.info("=" * 60)

        if args.force_preprocess and PROCESSED_DIR.exists():
            shutil.rmtree(PROCESSED_DIR)
            logger.info(f"Cleared existing processed files in {PROCESSED_DIR}")

        preprocess_start = time.time()
        results = preprocess_all()
        preprocess_elapsed = time.time() - preprocess_start

        # Summary
        type_counts: dict[str, int] = {}
        for r in results:
            dt = r.get("doc_type", "unknown")
            type_counts[dt] = type_counts.get(dt, 0) + 1

        logger.info(f"Preprocessed {len(results)} files in {preprocess_elapsed:.1f}s")
        for dt, count in sorted(type_counts.items()):
            logger.info(f"  {dt}: {count}")
    else:
        logger.info("Skipping preprocessing (--skip-preprocess)")

    # ── Step 2: Preflight checks & model pull ────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("  STEP 2: INGESTING INTO VECTOR STORE")
    logger.info("=" * 60)

    from src.embedder import OllamaEmbedder, pull_model_if_missing
    from src.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL, OLLAMA_LLM_MODEL

    embedder = OllamaEmbedder()
    if not embedder.is_available():
        logger.error(
            "Ollama is not running. Start it with: ollama serve\n"
            f"Expected URL: {embedder.base_url}"
        )
        sys.exit(1)

    logger.info(f"Ollama is available at {embedder.base_url}")

    # Auto-pull models if not already present
    print("\nChecking required models...")
    try:
        pull_model_if_missing(OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL)
        pull_model_if_missing(OLLAMA_BASE_URL, OLLAMA_LLM_MODEL)
    except RuntimeError as e:
        logger.error(str(e))
        sys.exit(1)
    print()

    logger.info(f"Using embedding model: {embedder.model}")

    # ── Step 3: Run ingestion ─────────────────────────────────────────────
    from src.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline(embedder=embedder)

    ingest_start = time.time()
    try:
        summary = pipeline.ingest(reset=args.reset)
    except RuntimeError as e:
        logger.error(f"Ingestion failed: {e}")
        sys.exit(1)

    ingest_elapsed = time.time() - ingest_start

    # ── Report ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  INGESTION COMPLETE")
    print("=" * 60)
    print(f"  Documents loaded:     {summary['documents_loaded']}")
    print(f"  Chunks created:       {summary['chunks_created']}")
    print(f"  Embeddings generated: {summary['embeddings_generated']}")
    print(f"  Total in store:       {summary['total_stored']}")
    print(f"  Time elapsed:         {ingest_elapsed:.1f}s")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
