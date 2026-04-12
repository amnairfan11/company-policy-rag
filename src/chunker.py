"""
Chunking Module
===============
Splits documents into overlapping text chunks for embedding.

Strategies:
    - Markdown-aware splitting: Uses ## headings as primary split points,
      keeping each section together. Falls back to recursive splitting for
      long sections or raw PDF text.
    - Recursive character splitting: Splits on paragraph → sentence → word
      boundaries when Markdown headings aren't available.
    - Hard cap enforcement: No chunk exceeds MAX_CHUNK_CHARS to stay within
      the embedding model's context window.

Usage:
    from src.chunker import chunk_documents

    chunks = chunk_documents(documents)
    # Each chunk has: text, source, chunk_index, start_char, end_char
"""

import logging
import re
from dataclasses import dataclass, asdict

from src.config import CHUNK_SIZE, CHUNK_OVERLAP

# Hard cap: no chunk may exceed this many characters.
MAX_CHUNK_CHARS = 6000

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""
    text: str
    source: str          # original filename
    chunk_index: int     # position within the document
    start_char: int      # character offset in original text
    end_char: int        # character offset end
    doc_type: str = ""   # document category (hospital_list, policy, reference, etc.)
    description: str = "" # brief description of the source document

    def to_dict(self) -> dict:
        return asdict(self)


# ── Recursive Character Splitting ─────────────────────────────────────────────

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_text_recursive(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
) -> list[str]:
    """Recursively split text using progressively finer separators."""
    separators = separators or _SEPARATORS

    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chosen_sep = ""
    for sep in separators:
        if sep == "":
            chosen_sep = sep
            break
        if sep in text:
            chosen_sep = sep
            break

    if chosen_sep:
        splits = text.split(chosen_sep)
    else:
        splits = list(text)

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_length = 0

    for piece in splits:
        piece_len = len(piece) + (len(chosen_sep) if current_chunk else 0)

        if current_length + piece_len > chunk_size and current_chunk:
            merged = chosen_sep.join(current_chunk)
            if merged.strip():
                chunks.append(merged)

            overlap_chars = 0
            overlap_pieces: list[str] = []
            for p in reversed(current_chunk):
                overlap_chars += len(p) + len(chosen_sep)
                if overlap_chars > chunk_overlap:
                    break
                overlap_pieces.insert(0, p)

            current_chunk = overlap_pieces
            current_length = sum(len(p) for p in current_chunk) + len(chosen_sep) * max(0, len(current_chunk) - 1)

        current_chunk.append(piece)
        current_length += piece_len

    if current_chunk:
        merged = chosen_sep.join(current_chunk)
        if merged.strip():
            chunks.append(merged)

    return chunks


# ── Markdown-Aware Splitting ─────────────────────────────────────────────────

def _split_markdown_by_sections(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    Split Markdown text by ## headings first, keeping each section as a chunk.
    If a section exceeds chunk_size, it gets further split with the recursive
    splitter — but the heading is prepended to each sub-chunk so context is
    preserved.
    """
    # Split on ## headings (keep the heading with its content)
    sections = re.split(r"(?m)^(?=## )", text)

    chunks: list[str] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue

        if len(section) <= chunk_size:
            chunks.append(section)
        else:
            # Section is too big — extract the heading and sub-split the body
            heading_match = re.match(r"^(##[^\n]+)\n", section)
            heading = heading_match.group(1) if heading_match else ""
            body = section[len(heading):].strip() if heading else section

            sub_chunks = _split_text_recursive(body, chunk_size - len(heading) - 2, chunk_overlap)
            for sc in sub_chunks:
                if heading:
                    chunks.append(f"{heading}\n\n{sc}")
                else:
                    chunks.append(sc)

    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    is_markdown: bool = False,
) -> list[str]:
    """
    Split a text string into overlapping chunks.

    Args:
        text:          Raw text to split.
        chunk_size:    Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.
        is_markdown:   If True, use Markdown-aware section splitting.

    Returns:
        List of chunk strings.
    """
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    if is_markdown and "## " in text:
        chunks = _split_markdown_by_sections(text, chunk_size, chunk_overlap)
    else:
        chunks = _split_text_recursive(text, chunk_size, chunk_overlap)

    # Safety net: force-split any chunk that still exceeds the hard cap
    safe_chunks: list[str] = []
    for c in chunks:
        if len(c) <= MAX_CHUNK_CHARS:
            safe_chunks.append(c)
        else:
            logger.warning(
                f"Force-splitting oversized chunk ({len(c)} chars) "
                f"into {MAX_CHUNK_CHARS}-char pieces"
            )
            for i in range(0, len(c), MAX_CHUNK_CHARS - chunk_overlap):
                piece = c[i : i + MAX_CHUNK_CHARS]
                if piece.strip():
                    safe_chunks.append(piece)

    return safe_chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Chunk a list of documents (as returned by pdf_loader).

    Automatically uses Markdown-aware splitting for preprocessed documents.

    Args:
        documents:     List of Document dicts (must have 'text', 'source',
                       and optionally 'format').
        chunk_size:    Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Flat list of Chunk objects across all documents.
    """
    all_chunks: list[Chunk] = []

    for doc in documents:
        text = doc["text"]
        source = doc["source"]
        is_markdown = doc.get("format") == "markdown"
        doc_type = doc.get("doc_type", "")
        description = doc.get("description", "")

        raw_chunks = chunk_text(text, chunk_size, chunk_overlap, is_markdown=is_markdown)

        offset = 0
        for idx, chunk_text_str in enumerate(raw_chunks):
            start = text.find(chunk_text_str[:200], offset)
            if start == -1:
                start = offset
            end = start + len(chunk_text_str)

            all_chunks.append(
                Chunk(
                    text=chunk_text_str,
                    source=source,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    doc_type=doc_type,
                    description=description,
                )
            )
            offset = max(offset, start + 1)

    logger.info(
        f"Chunked {len(documents)} documents into {len(all_chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return all_chunks
