"""
Configuration Module
====================
Centralizes all configuration for the RAG pipeline.
Loads settings from environment variables with sensible defaults.

System Prompt resolution order:
  1. SYSTEM_PROMPT_FILE env var → path to a .txt file containing the prompt
  2. SYSTEM_PROMPT env var      → prompt text inlined in .env
  3. Built-in generic default
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env file from project root ──────────────────────────────────────────
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ── Path Configuration ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = PROJECT_ROOT / os.getenv("POLICIES_DIR", "Policies")
PROCESSED_DIR = PROJECT_ROOT / os.getenv("PROCESSED_DIR", "processed")

# ChromaDB storage: use a local path to avoid filesystem issues on network mounts.
# Override via CHROMA_DB_DIR env var if needed.
CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR", str(PROJECT_ROOT / "data" / "chroma_db")))

# TAT log file path
QUERY_TAT_LOG_PATH = Path(
    os.getenv("QUERY_TAT_LOG_PATH", str(PROJECT_ROOT / "data" / "query_tat.log"))
)


# ── Ollama Embedding Configuration ────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


# ── ChromaDB Configuration ────────────────────────────────────────────────────
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "company_policies")


# ── Chunking Configuration ────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))          # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))     # overlap between chunks


# ── Retrieval Configuration ───────────────────────────────────────────────────
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))       # number of chunks to retrieve


# ── Ollama LLM Configuration (Generation) ────────────────────────────────────
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
OLLAMA_LLM_MAX_TOKENS = int(os.getenv("OLLAMA_LLM_MAX_TOKENS", "1024"))
OLLAMA_LLM_TEMPERATURE = float(os.getenv("OLLAMA_LLM_TEMPERATURE", "0.2"))
OLLAMA_LLM_TIMEOUT = int(os.getenv("OLLAMA_LLM_TIMEOUT", "120"))   # seconds


# ── System Prompt ─────────────────────────────────────────────────────────────
# Resolution order:
#   1. SYSTEM_PROMPT_FILE → load prompt from a text file (recommended for long prompts)
#   2. SYSTEM_PROMPT      → inline text in .env
#   3. Generic built-in default
_GENERIC_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about company policies. "
    "Answer using ONLY the provided context. "
    "If the context does not contain the answer, say so clearly. "
    "Always cite which policy document your answer comes from."
)

def _load_system_prompt() -> str:
    """Load system prompt from file, env var, or fall back to generic default."""
    prompt_file = os.getenv("SYSTEM_PROMPT_FILE")
    if prompt_file:
        prompt_path = Path(prompt_file)
        if not prompt_path.is_absolute():
            prompt_path = PROJECT_ROOT / prompt_path
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8").strip()
        else:
            raise FileNotFoundError(
                f"SYSTEM_PROMPT_FILE is set but the file was not found: {prompt_path}"
            )

    inline = os.getenv("SYSTEM_PROMPT")
    if inline:
        return inline

    return _GENERIC_SYSTEM_PROMPT


SYSTEM_PROMPT = _load_system_prompt()
