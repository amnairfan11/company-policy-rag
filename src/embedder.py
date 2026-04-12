"""
Embedding Module
================
Generates vector embeddings using Ollama's local models.

Supports both Ollama API versions:
    - /api/embed   (newer, supports batch input)
    - /api/embeddings (older, single input only)

The module auto-detects which endpoint your Ollama version supports.
Models are pulled automatically if not already present — the only
prerequisite is having Ollama installed and running.

Usage:
    from src.embedder import OllamaEmbedder, pull_model_if_missing

    pull_model_if_missing("http://localhost:11434", "nomic-embed-text")
    embedder = OllamaEmbedder()
    vector = embedder.embed_text("What is the leave policy?")
    vectors = embedder.embed_batch(["chunk 1", "chunk 2"])
"""

import json
import logging
import re
from typing import Optional

import requests

from src.config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL

logger = logging.getLogger(__name__)

# Max characters to send to the embedding model.
_MAX_EMBED_CHARS = 6000


# ── Model Auto-Pull ───────────────────────────────────────────────────────────

def _is_model_present(base_url: str, model: str) -> bool:
    """
    Check whether a model is already available in Ollama's local library.

    Matches on the full tag (e.g. 'llama3.2') or the base name when the
    stored model includes a tag suffix (e.g. 'llama3.2:latest').
    """
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=10)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        for m in models:
            name = m.get("name", "")
            # Match exact name or name without tag suffix
            if name == model or name.split(":")[0] == model.split(":")[0]:
                return True
        return False
    except requests.RequestException as e:
        logger.warning(f"Could not check Ollama model list: {e}")
        return False


def pull_model_if_missing(base_url: str, model: str) -> None:
    """
    Pull an Ollama model if it is not already present locally.

    Streams the pull progress and prints a live status line so the user
    can see what is happening. The only prerequisite is that Ollama is
    installed and the server is running.

    Args:
        base_url: Ollama server URL (e.g. 'http://localhost:11434').
        model:    Model name (e.g. 'llama3.2', 'nomic-embed-text').

    Raises:
        RuntimeError: If the pull request fails.
    """
    base_url = base_url.rstrip("/")

    if _is_model_present(base_url, model):
        print(f"  ✓ {model} already available")
        return

    print(f"  ↓ Pulling '{model}' from Ollama (this may take a few minutes)...")

    try:
        with requests.post(
            f"{base_url}/api/pull",
            json={"model": model, "stream": True},
            stream=True,
            timeout=600,  # 10-minute max for large models
        ) as resp:
            resp.raise_for_status()

            last_status = ""
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                try:
                    data = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                status = data.get("status", "")
                completed = data.get("completed")
                total = data.get("total")

                # Build a compact progress string
                if total and completed:
                    pct = completed / total * 100
                    mb_done = completed / 1_048_576
                    mb_total = total / 1_048_576
                    line = f"\r  {status}: {mb_done:.0f} / {mb_total:.0f} MB  ({pct:.1f}%)"
                else:
                    line = f"\r  {status:<60}"

                if line != last_status:
                    print(line, end="", flush=True)
                    last_status = line

                if status == "success":
                    print()  # newline after the progress line
                    break

    except requests.RequestException as e:
        raise RuntimeError(
            f"Failed to pull model '{model}' from Ollama: {e}\n"
            f"Make sure Ollama is running at {base_url}."
        ) from e

    print(f"  ✓ '{model}' ready")


class OllamaEmbedder:
    """
    Generates embeddings via the Ollama REST API.

    Auto-detects whether to use /api/embed (new) or /api/embeddings (old).
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self.model = model or OLLAMA_EMBED_MODEL
        # Will be resolved on first call
        self._api_version: Optional[str] = None  # "new" or "legacy"

    # ── API Version Detection ─────────────────────────────────────────────

    def _detect_api_version(self) -> str:
        """
        Probe which embedding endpoint the Ollama server supports.
        Returns "new" for /api/embed or "legacy" for /api/embeddings.
        """
        # Try the newer /api/embed first
        try:
            resp = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": "test"},
                timeout=30,
            )
            if resp.status_code == 200:
                logger.info("Using Ollama /api/embed (new API)")
                return "new"
        except requests.RequestException:
            pass

        # Fall back to /api/embeddings (legacy)
        try:
            resp = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": "test"},
                timeout=30,
            )
            if resp.status_code == 200:
                logger.info("Using Ollama /api/embeddings (legacy API)")
                return "legacy"
        except requests.RequestException:
            pass

        raise RuntimeError(
            f"Ollama at {self.base_url} does not support embedding with model "
            f"'{self.model}'. Make sure the model is pulled: ollama pull {self.model}"
        )

    @property
    def api_version(self) -> str:
        if self._api_version is None:
            self._api_version = self._detect_api_version()
        return self._api_version

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_text(text: str) -> str:
        """Normalize and truncate text before sending to Ollama."""
        sanitized = text.replace("\x00", " ")
        sanitized = re.sub(r"[\uD800-\uDFFF]", " ", sanitized)
        sanitized = sanitized.strip()
        if not sanitized:
            return "[empty]"
        if len(sanitized) > _MAX_EMBED_CHARS:
            logger.warning(
                f"Truncating oversized text from {len(sanitized)} to "
                f"{_MAX_EMBED_CHARS} chars for embedding"
            )
            sanitized = sanitized[:_MAX_EMBED_CHARS]
        return sanitized

    # ── Health Check ──────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Check if the Ollama server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.ConnectionError:
            return False

    # ── Core Embedding (version-aware) ────────────────────────────────────

    def _embed_single_new(self, text: str) -> list[float]:
        """Embed using /api/embed (new API)."""
        resp = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": text},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"][0]

    def _embed_single_legacy(self, text: str) -> list[float]:
        """Embed using /api/embeddings (legacy API)."""
        resp = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    def _embed_batch_new(self, texts: list[str]) -> list[list[float]]:
        """Batch embed using /api/embed (new API supports list input)."""
        resp = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]

    # ── Single Text ───────────────────────────────────────────────────────

    def embed_text(self, text: str) -> list[float]:
        """
        Generate an embedding for a single text string.

        Args:
            text: The text to embed.

        Returns:
            Embedding vector as a list of floats.

        Raises:
            RuntimeError: If the Ollama API call fails.
        """
        sanitized = self._sanitize_text(text)

        try:
            if self.api_version == "new":
                return self._embed_single_new(sanitized)
            else:
                return self._embed_single_legacy(sanitized)
        except requests.RequestException as e:
            logger.error(f"Embedding failed for text ({len(sanitized)} chars): {e}")
            raise RuntimeError(f"Ollama embedding request failed: {e}") from e

    # ── Batch Embedding ───────────────────────────────────────────────────

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> list[list[float]]:
        """
        Embed a list of texts in batches.

        For the new API, sends batches to /api/embed.
        For the legacy API, embeds one-by-one via /api/embeddings.

        If a batch fails, falls back to per-item embedding.

        Args:
            texts:         List of text strings.
            batch_size:    Number of texts per API call.
            show_progress: Whether to log progress.

        Returns:
            List of embedding vectors (same order as input).
        """
        all_embeddings: list[list[float]] = []
        total = len(texts)

        if self.api_version == "legacy":
            # Legacy API doesn't support batching — embed one by one
            for i, text in enumerate(texts):
                sanitized = self._sanitize_text(text)
                try:
                    emb = self._embed_single_legacy(sanitized)
                    all_embeddings.append(emb)
                except requests.RequestException as e:
                    logger.error(
                        f"Embedding failed for chunk {i} "
                        f"({len(sanitized)} chars). Skipping. Error: {e}"
                    )
                    dim = len(all_embeddings[0]) if all_embeddings else 768
                    all_embeddings.append([0.0] * dim)

                if show_progress and (i + 1) % batch_size == 0:
                    logger.info(f"Embedded {i + 1}/{total} chunks")

            if show_progress:
                logger.info(f"Embedded {total}/{total} chunks")
            return all_embeddings

        # New API — supports batch input
        for i in range(0, total, batch_size):
            batch = [self._sanitize_text(t) for t in texts[i : i + batch_size]]

            try:
                embeddings = self._embed_batch_new(batch)
                all_embeddings.extend(embeddings)
            except requests.RequestException as e:
                # Batch failed — fall back to one-by-one
                logger.warning(
                    f"Batch embedding failed at index {i}. "
                    f"Falling back to per-item embedding. Error: {e}"
                )
                for j, single_text in enumerate(batch):
                    try:
                        emb = self._embed_single_new(single_text)
                        all_embeddings.append(emb)
                    except requests.RequestException as e2:
                        logger.error(
                            f"Embedding failed for chunk {i + j} "
                            f"({len(single_text)} chars). Skipping. Error: {e2}"
                        )
                        dim = len(all_embeddings[0]) if all_embeddings else 768
                        all_embeddings.append([0.0] * dim)

            if show_progress:
                done = min(i + batch_size, total)
                logger.info(f"Embedded {done}/{total} chunks")

        return all_embeddings

    # ── Dimension Info ────────────────────────────────────────────────────

    def get_embedding_dimension(self) -> int:
        """Discover the embedding dimension by embedding a probe string."""
        probe = self.embed_text("dimension probe")
        return len(probe)
