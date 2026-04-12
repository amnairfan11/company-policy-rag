"""
Document Loader Module
======================
Loads documents for the RAG pipeline. Prefers preprocessed Markdown files
from the processed/ folder; falls back to raw PDF extraction if a
preprocessed version is not available.

Usage:
    from src.pdf_loader import load_all_policies

    documents = load_all_policies()
    for doc in documents:
        print(doc["source"], doc["format"], len(doc["text"]))
"""

import logging
from pathlib import Path
from typing import TypedDict

import pymupdf  # PyMuPDF

from src.config import POLICIES_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

PROCESSED_DIR = PROJECT_ROOT / "processed"


# ── Document Registry ────────────────────────────────────────────────────────
# Maps filename substrings to doc_type and a brief description.
# The retriever uses doc_type to pre-filter chunks, and the description
# is injected into the LLM system prompt as a document directory.

_DOC_REGISTRY: list[dict] = [
    {
        "match": "consolidated",
        "doc_type": "hospital_list",
        "description": "City-wise list of panel hospitals (PPN) with names, addresses, and phone numbers for insurance coverage across Pakistan.",
    },
    {
        "match": "non-reimbursable",
        "doc_type": "non_reimbursable_list",
        "description": "List of hospitals that are NOT eligible for insurance reimbursement.",
    },
    {
        "match": "leave-policy",
        "doc_type": "policy",
        "description": "Employee leave policy: annual, sick, casual, maternity, paternity, and other leave types, entitlements, and procedures.",
    },
    {
        "match": "code-of-conduct",
        "doc_type": "policy",
        "description": "Employee code of conduct: expected behavior, ethics, and professional standards.",
    },
    {
        "match": "anti-harrassment",
        "doc_type": "policy",
        "description": "Anti-harassment and anti-discrimination policy: definitions, reporting procedures, and disciplinary actions.",
    },
    {
        "match": "recognition-policy",
        "doc_type": "policy",
        "description": "Employee recognition and awards policy: nomination criteria, evaluation process, and award types.",
    },
    {
        "match": "life-insurance",
        "doc_type": "policy",
        "description": "Employee life insurance policy: coverage details, eligibility, claims process.",
    },
    {
        "match": "loan-and-salary-advance",
        "doc_type": "policy",
        "description": "Employee assistance loan and salary advance policy: eligibility, limits, repayment terms.",
    },
    {
        "match": "data-protection",
        "doc_type": "policy",
        "description": "Employee data protection and privacy policy.",
    },
    {
        "match": "flexible-work",
        "doc_type": "policy",
        "description": "Flexible work arrangements policy: remote work, hybrid, and flexible hours.",
    },
    {
        "match": "performance-management",
        "doc_type": "policy",
        "description": "Performance management policy: reviews, KPIs, ratings, and improvement plans.",
    },
    {
        "match": "provident-fund",
        "doc_type": "policy",
        "description": "Provident fund policy: contribution rates, withdrawal rules, and eligibility.",
    },
    {
        "match": "separation-from-employment",
        "doc_type": "policy",
        "description": "Separation/termination policy: resignation, notice period, final settlement, and exit process.",
    },
    {
        "match": "gym-passport",
        "doc_type": "policy",
        "description": "Gym passport / fitness benefit policy for employees.",
    },
    {
        "match": "workplace-guidlines",
        "doc_type": "policy",
        "description": "Workplace guidelines: office conduct, dress code, facilities usage.",
    },
    {
        "match": "ipd-sop",
        "doc_type": "reference",
        "description": "IPD (In-Patient Department) standard operating procedures: hospitalization process, pre-authorization, claims, and insurance procedures.",
    },
    {
        "match": "reimburse-details",
        "doc_type": "reference",
        "description": "Insurance reimbursement details: how to file claims, required documents, and reimbursement process.",
    },
]


def _lookup_doc_info(filename: str) -> tuple[str, str]:
    """
    Look up doc_type and description for a given filename.
    Returns (doc_type, description).
    """
    fname_lower = filename.lower().replace(" ", "-")
    for entry in _DOC_REGISTRY:
        if entry["match"] in fname_lower:
            return entry["doc_type"], entry["description"]
    return "reference", "General policy or reference document."


def get_document_directory() -> list[dict]:
    """
    Return the document directory for use in the system prompt.
    Groups documents by type with their descriptions.
    """
    return [
        {"match": e["match"], "doc_type": e["doc_type"], "description": e["description"]}
        for e in _DOC_REGISTRY
    ]


class Document(TypedDict):
    """Represents a single loaded document."""
    text: str
    source: str        # original PDF filename
    format: str        # 'markdown' or 'pdf'
    file_path: str
    doc_type: str      # 'hospital_list', 'policy', 'reference', etc.
    description: str   # brief description of document contents


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extract all text from a PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Concatenated text from all pages.
    """
    text_parts: list[str] = []
    try:
        doc = pymupdf.open(str(pdf_path))
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text("text")
            if page_text.strip():
                text_parts.append(page_text)
        doc.close()
    except Exception as e:
        logger.error(f"Failed to extract text from {pdf_path.name}: {e}")
        return ""

    return "\n\n".join(text_parts)


def _find_preprocessed_file(pdf_name: str) -> Path | None:
    """
    Check if a preprocessed Markdown file exists for the given PDF.

    Args:
        pdf_name: Original PDF filename (e.g. "Leave-Policy.pdf")

    Returns:
        Path to the .md file, or None.
    """
    stem = Path(pdf_name).stem
    md_path = PROCESSED_DIR / f"{stem}.md"
    if md_path.exists():
        return md_path
    return None


def load_single_document(pdf_path: Path) -> Document | None:
    """
    Load a single document, preferring preprocessed Markdown if available.

    Args:
        pdf_path: Path to the original PDF file.

    Returns:
        Document dict or None if loading failed.
    """
    # Check for preprocessed version first
    preprocessed = _find_preprocessed_file(pdf_path.name)

    doc_type, description = _lookup_doc_info(pdf_path.name)

    if preprocessed:
        text = preprocessed.read_text(encoding="utf-8", errors="replace")
        if text.strip():
            logger.info(f"Loaded preprocessed: {preprocessed.name} (type={doc_type})")
            return Document(
                text=text,
                source=pdf_path.name,
                format="markdown",
                file_path=str(preprocessed),
                doc_type=doc_type,
                description=description,
            )

    # Fall back to raw PDF extraction
    logger.info(f"Loading raw PDF: {pdf_path.name} (type={doc_type})")
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        logger.warning(f"No text extracted from {pdf_path.name}")
        return None

    return Document(
        text=text,
        source=pdf_path.name,
        format="pdf",
        file_path=str(pdf_path),
        doc_type=doc_type,
        description=description,
    )


def load_all_policies(policies_dir: Path | None = None) -> list[Document]:
    """
    Load all policy documents, preferring preprocessed versions.

    Args:
        policies_dir: Optional override for the policies folder.

    Returns:
        List of Document dicts with text and metadata.
    """
    folder = policies_dir or POLICIES_DIR
    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in {folder}")
        return []

    preprocessed_count = 0
    raw_count = 0
    documents: list[Document] = []

    for pdf_path in pdf_files:
        doc = load_single_document(pdf_path)
        if doc:
            documents.append(doc)
            if doc["format"] == "markdown":
                preprocessed_count += 1
            else:
                raw_count += 1

    logger.info(
        f"Loaded {len(documents)} documents "
        f"({preprocessed_count} preprocessed, {raw_count} raw PDF)"
    )
    return documents
