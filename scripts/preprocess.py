"""
Preprocessing Script
====================
Converts all policy PDFs into clean Markdown/JSON files for better RAG.

Usage:
    python -m scripts.preprocess          # process all PDFs
    python -m scripts.preprocess --force   # re-process even if output exists

Run from project root:
    python -m scripts.preprocess
"""

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("preprocess")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess policy PDFs into structured Markdown/JSON."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process all files even if output already exists.",
    )
    args = parser.parse_args()

    from src.preprocessor import preprocess_all, PROCESSED_DIR

    if args.force and PROCESSED_DIR.exists():
        import shutil
        shutil.rmtree(PROCESSED_DIR)
        logger.info(f"Cleared existing processed files in {PROCESSED_DIR}")

    start = time.time()
    results = preprocess_all()
    elapsed = time.time() - start

    # Report
    print("\n" + "=" * 70)
    print("  PREPROCESSING COMPLETE")
    print("=" * 70)

    type_counts = {}
    for r in results:
        dt = r.get("doc_type", "unknown")
        type_counts[dt] = type_counts.get(dt, 0) + 1

    print(f"  Files processed:  {len(results)}")
    for dt, count in sorted(type_counts.items()):
        print(f"    {dt}: {count}")

    print(f"  Output folder:    {PROCESSED_DIR}")
    print(f"  Time elapsed:     {elapsed:.1f}s")
    print("=" * 70)

    # Show per-file details
    print(f"\n{'Source':<60} {'Type':<20} {'Format':<10}")
    print("-" * 90)
    for r in results:
        source = r.get("source", "?")[:58]
        doc_type = r.get("doc_type", "?")
        fmt = r.get("output_format", "-")
        extra = ""
        if r.get("cities"):
            extra = f" ({r['cities']} cities, {r['hospitals']} hospitals)"
        print(f"  {source:<58} {doc_type:<20} {fmt:<10}{extra}")

    print()


if __name__ == "__main__":
    main()
