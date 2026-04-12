"""
Preprocessor Module
===================
Converts raw PDF text into clean, structured Markdown or JSON files
for dramatically better RAG retrieval.

Document strategies:
    - Policy documents  → Markdown with clean headings, sections, metadata
    - Hospital lists    → JSON grouped by city (each city = one chunk)
    - Reference/SOP     → Markdown with numbered steps and clear sections

The preprocessor uses the LLM-free approach: pattern-based extraction
from the raw PDF text. No external AI calls needed.

Usage:
    from src.preprocessor import preprocess_all

    stats = preprocess_all()  # converts Policies/*.pdf → processed/*.md|*.json
"""

import json
import logging
import os
import re
from pathlib import Path

from src.config import POLICIES_DIR, PROCESSED_DIR, PROJECT_ROOT
from src.pdf_loader import extract_text_from_pdf

COMPANY_NAME = os.getenv("COMPANY_NAME", "Company")

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT TYPE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_doc_type(text: str, filename: str) -> str:
    """
    Classify a document into one of: 'hospital_list', 'non_reimbursable_list',
    'policy', or 'reference'.
    """
    fname_lower = filename.lower()

    # Hospital panel list (huge table with city-wise hospitals)
    if "consolidated" in fname_lower and "ppn" in fname_lower:
        return "hospital_list"

    # Non-reimbursable hospitals list
    if "non" in fname_lower and "reimburs" in fname_lower:
        return "non_reimbursable_list"

    # Formal policy documents (have version numbers, document control pages)
    if any(k in text[:2000] for k in ["Document Control Page", "Version:", "Prepared by:"]):
        return "policy"

    # Everything else (SOPs, guides, reimbursement details)
    return "reference"


# ═══════════════════════════════════════════════════════════════════════════════
#  HOSPITAL LIST → JSON (city-grouped)
# ═══════════════════════════════════════════════════════════════════════════════

# Known Pakistani cities for matching
_KNOWN_CITIES = [
    "ABBOTTABAD", "ABDUL HAKEEM", "AHMEDPUR EAST", "ALIPUR", "ALIPUR CHATTHA",
    "ARIFWALA", "ATTOCK",
    "BADIN", "BAGH", "BAHAWALNAGAR", "BAHAWALPUR", "BANNU", "BASIRPUR",
    "BHAKKAR", "BHALWAL", "BHERA", "BUREWALA",
    "CHAKWAL", "CHARSADDA", "CHICHAWATNI", "CHINIOT", "CHISHTIAN", "CHITRAL",
    "CHUNIAN",
    "DADU", "DASKA", "DEEPALPUR", "DERA GHAZI KHAN", "DERA ISMAIL KHAN",
    "DHARKI", "DIGRI", "DIJKOT", "DINA",
    "ELLAHABAD", "EMANABAD",
    "FAISALABAD", "FATEH JHANG", "FATEH PUR", "FORT ABBAS",
    "GHAKKHAR MANDI", "GHARO", "GHOTKI", "GILGIT", "GOHADPUR", "GOJRA",
    "GUJAR KHAN", "GUJRANWALA", "GUJRAT",
    "HAFIZABAD", "HALA", "HARAPPA", "HARIPUR", "HAROONABAD", "HASSANWAL",
    "HYDERABAD",
    "IQBAL NAGAR", "ISLAMABAD",
    "JACOBABAD", "JALALPUR JATTAN", "JARANWALA", "JATOI", "JEHLUM", "JHANG",
    "JHAWARIAN", "JOHARABAD",
    "KABIRWALA", "KALABAGH", "KALLUR KOT", "KAMALIA", "KAMONKI", "KANDHKOT",
    "KARACHI", "KAROR LAL ESON", "KARROR PAKKA", "KASSOWAL", "KASUR",
    "KHAIRPUR", "KHAIRPUR TAMEWALI", "KHANEWAL", "KHANPUR", "KHANQAH SHARIF",
    "KHARIAN", "KHIPRO", "KHUSHAB", "KOT ADDO", "KOT CHUTTA", "KOT MOMIN",
    "KOT RADHA KISHEN", "KOT SAMBHA", "KOT SULTAN", "KOTLI",
    "KUTHIALA SHEIKHAN",
    "LAHORE", "LAKKI MARWAT", "LALIAN", "LARKANA", "LAYYAH", "LIAQUATPUR",
    "LODHRAN", "LORA LAI",
    "MAILSI", "MAKLI", "MAMO KANJAN", "MANDI BAHAUDDIN", "MANDRA", "MARDAN",
    "MIAN CHUNNU", "MIANWALI", "MIRPUR", "MIRPURKHAS", "MOR KHUNDA",
    "MULTAN", "MURIDKE", "MUZAFFARABAD", "MUZAFFARGARH",
    "NANKANA SAHIB", "NARANG MANDI", "NAROWAL", "NAUSHERA KALAN", "NAWABSHAH",
    "NOORPUR THAL", "NOUSHERO FEROZ", "NOWSHERA", "NOWSHERA VIKRAN",
    "OKARA",
    "PAKPATTAN", "PASROR", "PATTOKI", "PEEROWAL", "PEERWALA", "PESHAWAR",
    "PHALIA", "PIPLAN", "PIR MAHAL",
    "QILA DIDAR SINGH", "QUETTA",
    "RAHIM YAR KHAN", "RAJANPUR", "RANIPUR", "RAWALPINDI", "RENALA KHURD",
    "ROHILANWALA",
    "SADIQABAD", "SAHIWAL", "SAMUNDRI", "SANGHAR", "SANGLA HILL", "SARGODHA",
    "SHARAQPUR SHARIF", "SHEIKHUPURA", "SHORKOT", "SHUJABAD", "SIALKOT",
    "SKARDU", "SUKKUR", "SWABI", "SWAT",
    "TALAGANG", "TANDLIYANWALA", "TANDO MUHAMMAD KHAN", "TANDOADAM",
    "TANDOALLAHYAR", "TAUNSA", "TAXILA", "THATTA", "TIBBA SULTAN", "TURBAT",
    "VEHARI",
    "WAH CANTT", "WAZIRABAD",
    "YAZMAN",
    "ZAFARWAL", "ZAHIR PEER",
]


def _detect_city_from_address(address: str) -> str:
    """
    Detect city from a hospital address string.

    Tries multiple strategies:
    1. City after comma:   "JAIL ROAD, LAHORE"
    2. City at end:        "KALAPULL ABBOTTABAD"
    3. City with DIST.:    "DIST. BAHAWALPUR"
    4. City anywhere:      "WAPDA TOWN GUJRANWALA"
    """
    addr_upper = address.upper().strip()

    # Sort cities longest-first so "DERA GHAZI KHAN" matches before "KHAN"
    sorted_cities = sorted(_KNOWN_CITIES, key=len, reverse=True)

    # Strategy 1: ", CITY" pattern (most reliable)
    for city in sorted_cities:
        if re.search(rf",\s*{re.escape(city)}\b", addr_upper):
            return city.title()

    # Strategy 2: "DIST. CITY" or "DISTRICT CITY" pattern
    for city in sorted_cities:
        if re.search(rf"DIST(?:RICT)?\.?\s*{re.escape(city)}\b", addr_upper):
            return city.title()

    # Strategy 3: City at the end of the address
    for city in sorted_cities:
        if addr_upper.endswith(city) or addr_upper.endswith(city + "."):
            return city.title()

    # Strategy 4: City name anywhere in the address (less reliable, skip short names)
    for city in sorted_cities:
        if len(city) >= 4 and re.search(rf"\b{re.escape(city)}\b", addr_upper):
            return city.title()

    return "Unknown"


def _parse_hospital_list(text: str) -> dict[str, list[dict]]:
    """
    Parse the consolidated PPN hospital list into a city-grouped dict.

    The PDF extracts each table cell as its own line. Each hospital entry
    spans 3-4 lines in this pattern:
        Line 1: S.NO (a number like "14")
        Line 2: optional "YES" flag
        Line 3: rank number (like "1", "2")
        Line 4: HOSPITAL NAME (all-caps text)
        Line 5: ADDRESS
        Line 6: PHONE NUMBER (digits, dashes, commas — may be absent)

    City headers appear in a table-of-contents block at the top AND
    sometimes as standalone lines before each city's hospitals on the
    page where that city's table starts. However, in this PDF the city
    headers at the top of each page are interleaved with the data.

    Strategy:
        We detect the city from the address of each hospital entry, since
        the city name is always embedded in or appended to the address.
        The table-of-contents city headers (standalone city name lines)
        are used as a fallback for the current city context.

    Returns:
        {"Lahore": [{"name": ..., "address": ..., "phone": ...}, ...], ...}
    """
    lines = text.split("\n")
    city_hospitals: dict[str, list[dict]] = {}

    # Known city names for detection
    known_cities_upper = {c.upper() for c in _KNOWN_CITIES}

    # Skip junk lines (repeated page headers)
    _SKIP_PATTERNS = {
        "S.NO", "S. NO", "S. NO.", "FOR", "MICRO", "CLIENT", "CITY WISE",
        "NAME", "ADDRESS", "PHONE NO", "PHONE NO.", "PREFERRED PANEL",
        "JUBILEE LIFE", "JUBILEE GENERAL", "TAKAFUL",
    }

    def _is_skip_line(s: str) -> bool:
        su = s.upper().strip()
        return any(su.startswith(p) for p in _SKIP_PATTERNS) or su == ""

    def _is_serial_number(s: str) -> bool:
        """Check if line is just a number (S.NO field)."""
        return bool(re.match(r"^\d{1,4}$", s.strip()))

    def _is_yes_flag(s: str) -> bool:
        return s.strip().upper() == "YES"

    def _is_phone(s: str) -> bool:
        """Check if a line is a phone number (digits, dashes, slashes, commas)."""
        cleaned = re.sub(r"[\s,\-/\(\)]", "", s.strip())
        return len(cleaned) >= 7 and cleaned.isdigit()

    def _is_rank_number(s: str) -> bool:
        """Check if line is a rank number (small int)."""
        return bool(re.match(r"^\d{1,2}$", s.strip()))

    # State machine to parse entries
    current_city = "Unknown"
    i = 0
    total_lines = len(lines)

    while i < total_lines:
        stripped = lines[i].strip()

        # Skip empty and header lines
        if not stripped or _is_skip_line(stripped):
            i += 1
            continue

        # Check if this is a standalone city name (TOC or page header)
        if stripped.upper() in known_cities_upper:
            current_city = stripped.upper().title()
            i += 1
            continue

        # Look for S.NO (start of a hospital entry)
        if _is_serial_number(stripped):
            # Consume: S.NO → optional YES → rank → name → address → optional phone
            i += 1

            # Optional YES flag
            if i < total_lines and _is_yes_flag(lines[i].strip()):
                i += 1

            # Rank number
            if i < total_lines and _is_rank_number(lines[i].strip()):
                i += 1

            # Hospital name — should be a text line (not a number, not a phone)
            if i >= total_lines:
                break
            name = lines[i].strip()
            if not name or _is_serial_number(name) or _is_phone(name) or _is_skip_line(name):
                continue
            i += 1

            # Address — next text line
            address = ""
            if i < total_lines:
                addr_candidate = lines[i].strip()
                if addr_candidate and not _is_serial_number(addr_candidate) and not _is_skip_line(addr_candidate):
                    if not _is_phone(addr_candidate):
                        address = addr_candidate
                        i += 1

            # Phone — next line if it looks like a phone
            phone = ""
            if i < total_lines:
                phone_candidate = lines[i].strip()
                if _is_phone(phone_candidate):
                    phone = phone_candidate
                    i += 1

            # Detect city from address
            city = _detect_city_from_address(address) if address else "Unknown"
            if city == "Unknown":
                city = current_city

            if city not in city_hospitals:
                city_hospitals[city] = []

            city_hospitals[city].append({
                "name": name,
                "address": address,
                "phone": phone,
            })
            continue

        # Unrecognized line — skip
        i += 1

    # Sort cities
    return dict(sorted(city_hospitals.items()))


def _hospital_list_to_markdown(city_hospitals: dict[str, list[dict]], source: str) -> str:
    """Convert city-grouped hospital data into a Markdown document."""
    parts = [
        f"# Panel Hospitals — {COMPANY_NAME}",
        f"",
        f"Source: {source}",
        f"",
        f"Total cities: {len(city_hospitals)}",
        f"Total hospitals: {sum(len(h) for h in city_hospitals.values())}",
        f"",
    ]

    for city, hospitals in city_hospitals.items():
        parts.append(f"## {city} ({len(hospitals)} hospitals)")
        parts.append("")
        for h in hospitals:
            parts.append(f"- **{h['name']}**")
            parts.append(f"  - Address: {h['address']}")
            if h.get("phone"):
                parts.append(f"  - Phone: {h['phone']}")
        parts.append("")

    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
#  NON-REIMBURSABLE LIST → MARKDOWN
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_non_reimbursable_list(text: str, source: str) -> str:
    """Convert non-reimbursable hospital list into structured Markdown."""
    parts = [
        f"# Non-Reimbursable Hospitals List",
        f"",
        f"Source: {source}",
        f"",
        f"These hospitals are NOT eligible for insurance reimbursement under {COMPANY_NAME}'s health policy.",
        f"",
    ]

    # Parse tabular data: S.#, HOSPITAL CODE, HOSPITAL_NAME, ADDRESS, CITY
    lines = text.strip().split("\n")
    current_city = None
    city_hospitals: dict[str, list[dict]] = {}

    i = 0
    # Skip header line
    if lines and "HOSPITAL" in lines[0].upper():
        i = 1

    while i < len(lines):
        line = lines[i].strip()
        # Try to parse: number, code, name, address, city
        # The format varies, so we look for patterns
        parts_line = [p.strip() for p in line.split("\t") if p.strip()]
        if not parts_line:
            parts_line = [p.strip() for p in re.split(r"\s{2,}", line) if p.strip()]

        if len(parts_line) >= 3:
            # Try to extract city (last column)
            city = parts_line[-1] if parts_line[-1].replace(" ", "").isalpha() else "Unknown"
            name = parts_line[2] if len(parts_line) > 2 else parts_line[1]
            address = parts_line[3] if len(parts_line) > 3 else ""

            city = city.title()
            if city not in city_hospitals:
                city_hospitals[city] = []
            city_hospitals[city].append({"name": name, "address": address})
        i += 1

    for city in sorted(city_hospitals.keys()):
        hospitals = city_hospitals[city]
        parts.append(f"## {city} ({len(hospitals)} non-reimbursable hospitals)")
        parts.append("")
        for h in hospitals:
            parts.append(f"- **{h['name']}**")
            if h.get("address"):
                parts.append(f"  - Address: {h['address']}")
        parts.append("")

    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
#  POLICY DOCUMENTS → CLEAN MARKDOWN
# ═══════════════════════════════════════════════════════════════════════════════

def _clean_policy_text(text: str, source: str) -> str:
    """
    Convert a formal policy PDF text into clean, well-structured Markdown.

    Handles:
        - Removes page headers/footers (HR-EP-XXX, Page X of Y)
        - Detects section headings and promotes them to Markdown headings
        - Cleans up table formatting
        - Preserves numbered/bulleted lists
        - Adds document metadata header
    """
    # Remove page headers like "HR-EP-001" and "P a g e  1 | 15"
    text = re.sub(r"(?m)^\s*HR-EP-\d+\s*$", "", text)
    text = re.sub(r"(?m)^\s*P\s*a\s*g\s*e\s*\d+\s*\|\s*\d+\s*$", "", text)
    text = re.sub(r"(?m)^\s*Page\s+\d+\s+of\s+\d+\s*$", "", text)

    # Extract metadata from Document Control Page
    title_match = re.search(r"Document Title\s*\n\s*(.+?)(?:\n|Description)", text, re.DOTALL)
    title = title_match.group(1).strip() if title_match else source.replace(".pdf", "").replace("-", " ")

    version_match = re.search(r"Version\s*\n?\s*(\d+\.\d+)", text)
    version = version_match.group(1) if version_match else "1.0"

    date_match = re.search(r"(?:Dated|Effective Date|Issuance Date)[:\s]*\n?\s*(.+?)(?:\n|$)", text)
    date = date_match.group(1).strip() if date_match else ""

    # Remove Document Control Page section (it's metadata, not content)
    text = re.sub(
        r"Document Control Page.*?(?=\n\s*\d+\.\s|\n\s*[A-Z][a-z]|\n\s*Purpose|\n\s*Introduction|\n\s*Scope|\n\s*Overview)",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove title pages (mostly blank space with just the title)
    text = re.sub(r"^\s*\n{3,}", "\n", text)

    # Detect section headings:
    # Pattern 1: "1. Section Name" or "1.1 Sub-section"
    text = re.sub(r"(?m)^(\d+\.)\s+([A-Z][^\n]{3,80})$", r"## \1 \2", text)
    text = re.sub(r"(?m)^(\d+\.\d+\.?)\s+([A-Z][^\n]{3,80})$", r"### \1 \2", text)

    # Pattern 2: ALL-CAPS lines that look like headings (not too long)
    def heading_replacer(match):
        line = match.group(0).strip()
        # Skip if it's a table row or list item
        if any(c in line for c in ["|", "•", "●", "○"]):
            return line
        return f"## {line.title()}"

    text = re.sub(r"(?m)^([A-Z][A-Z\s]{4,60})$", heading_replacer, text)

    # Clean up multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Build final Markdown
    header = f"# {title.strip()}\n\n"
    header += f"**Source:** {source}  \n"
    if version:
        header += f"**Version:** {version}  \n"
    if date:
        header += f"**Date:** {date}  \n"
    header += "\n---\n\n"

    return header + text.strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  REFERENCE DOCUMENTS → MARKDOWN
# ═══════════════════════════════════════════════════════════════════════════════

def _clean_reference_text(text: str, source: str) -> str:
    """
    Convert reference/SOP documents into clean Markdown.
    Lighter touch than policy docs — mainly cleans whitespace and adds a header.
    """
    title = source.replace(".pdf", "").replace("-", " ").replace("  ", " ").strip()

    # Clean up whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    # Detect headings (lines ending with colon or ALL-CAPS short lines)
    text = re.sub(r"(?m)^([A-Z][A-Za-z\s]{4,50}:)\s*$", r"## \1", text)
    text = re.sub(r"(?m)^([A-Z][A-Z\s]{4,40})$",
                  lambda m: f"## {m.group(0).strip().title()}" if len(m.group(0).strip()) < 50 else m.group(0),
                  text)

    header = f"# {title}\n\n"
    header += f"**Source:** {source}\n\n---\n\n"

    return header + text.strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_single(pdf_path: Path) -> dict:
    """
    Preprocess a single PDF file into a structured Markdown or JSON file.

    Args:
        pdf_path: Path to the PDF.

    Returns:
        Dict with: source, doc_type, output_path, output_format
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        logger.warning(f"No text extracted from {pdf_path.name}")
        return {"source": pdf_path.name, "doc_type": "empty", "output_path": None}

    doc_type = _detect_doc_type(text, pdf_path.name)
    stem = pdf_path.stem  # filename without extension

    if doc_type == "hospital_list":
        city_hospitals = _parse_hospital_list(text)
        # Save JSON for programmatic access
        json_path = PROCESSED_DIR / f"{stem}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(city_hospitals, f, indent=2, ensure_ascii=False)
        # Also save Markdown for the RAG (embeddings work better on natural text)
        md_text = _hospital_list_to_markdown(city_hospitals, pdf_path.name)
        md_path = PROCESSED_DIR / f"{stem}.md"
        md_path.write_text(md_text, encoding="utf-8")
        logger.info(
            f"Hospital list: {len(city_hospitals)} cities, "
            f"{sum(len(h) for h in city_hospitals.values())} hospitals → {md_path.name}"
        )
        return {
            "source": pdf_path.name,
            "doc_type": doc_type,
            "output_path": str(md_path),
            "output_format": "md+json",
            "cities": len(city_hospitals),
            "hospitals": sum(len(h) for h in city_hospitals.values()),
        }

    elif doc_type == "non_reimbursable_list":
        md_text = _parse_non_reimbursable_list(text, pdf_path.name)
        md_path = PROCESSED_DIR / f"{stem}.md"
        md_path.write_text(md_text, encoding="utf-8")
        logger.info(f"Non-reimbursable list → {md_path.name}")
        return {
            "source": pdf_path.name,
            "doc_type": doc_type,
            "output_path": str(md_path),
            "output_format": "md",
        }

    elif doc_type == "policy":
        md_text = _clean_policy_text(text, pdf_path.name)
        md_path = PROCESSED_DIR / f"{stem}.md"
        md_path.write_text(md_text, encoding="utf-8")
        logger.info(f"Policy document → {md_path.name}")
        return {
            "source": pdf_path.name,
            "doc_type": doc_type,
            "output_path": str(md_path),
            "output_format": "md",
        }

    else:  # reference
        md_text = _clean_reference_text(text, pdf_path.name)
        md_path = PROCESSED_DIR / f"{stem}.md"
        md_path.write_text(md_text, encoding="utf-8")
        logger.info(f"Reference document → {md_path.name}")
        return {
            "source": pdf_path.name,
            "doc_type": doc_type,
            "output_path": str(md_path),
            "output_format": "md",
        }


def preprocess_all(policies_dir: Path | None = None) -> list[dict]:
    """
    Preprocess all PDF files in the policies directory.

    Args:
        policies_dir: Override for the policies folder.

    Returns:
        List of result dicts for each processed file.
    """
    folder = policies_dir or POLICIES_DIR
    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in {folder}")
        return []

    logger.info(f"Preprocessing {len(pdf_files)} PDF files...")
    results = []

    for pdf_path in pdf_files:
        try:
            result = preprocess_single(pdf_path)
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to preprocess {pdf_path.name}: {e}")
            results.append({
                "source": pdf_path.name,
                "doc_type": "error",
                "error": str(e),
            })

    logger.info(f"Preprocessing complete: {len(results)} files processed")
    return results
