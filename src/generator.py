"""
Generator Module
================
Generates answers using a local Ollama LLM (e.g. Llama 3), grounded
in retrieved context.

Responsibilities:
    - Build prompts combining retrieved context with the user query
    - Call Ollama's chat completion API
    - Return structured responses with source attribution

Usage:
    from src.generator import OllamaGenerator

    generator = OllamaGenerator()
    answer = generator.generate(query="What is the leave policy?", context="...")
    print(answer["answer"])
"""

import logging
from typing import Optional, TypedDict

import requests

from src.config import (
    OLLAMA_BASE_URL,
    OLLAMA_LLM_MODEL,
    OLLAMA_LLM_MAX_TOKENS,
    OLLAMA_LLM_TEMPERATURE,
    OLLAMA_LLM_TIMEOUT,
    SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


class GeneratorResponse(TypedDict):
    """Structured response from the generator."""
    answer: str
    model: str
    usage: dict


class OllamaGenerator:
    """
    Generates answers to policy questions using a local Ollama LLM.

    The generator receives pre-retrieved context and produces a
    grounded answer citing the relevant policy documents.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ):
        self.base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self.model = model or OLLAMA_LLM_MODEL
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self._chat_url = f"{self.base_url}/api/chat"

    def is_available(self) -> bool:
        """Check if the Ollama server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.ConnectionError:
            return False

    def _build_user_prompt(self, query: str, context: str) -> str:
        """
        Build the user message combining context and query.

        Args:
            query:   The user's question.
            context: Retrieved document context.

        Returns:
            Formatted prompt string.
        """
        return (
            f"## Context from Policy Documents\n\n"
            f"{context}\n\n"
            f"---\n\n"
            f"## Question\n\n"
            f"{query}\n\n"
            f"Please answer based on the context above. "
            f"Cite the specific policy document(s) in your answer."
        )

    def generate(
        self,
        query: str,
        context: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> GeneratorResponse:
        """
        Generate an answer to a policy question.

        Args:
            query:       The user's question.
            context:     Retrieved context string (from retriever).
            max_tokens:  Override for max output tokens.
            temperature: Override for sampling temperature.

        Returns:
            GeneratorResponse with answer, model, and token usage.
        """
        user_prompt = self._build_user_prompt(query, context)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "num_predict": max_tokens or OLLAMA_LLM_MAX_TOKENS,
                "temperature": temperature if temperature is not None else OLLAMA_LLM_TEMPERATURE,
            },
        }

        logger.info(f"Generating answer for: {query[:80]}...")

        try:
            resp = requests.post(self._chat_url, json=payload, timeout=OLLAMA_LLM_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("message", {}).get("content", "")
        except requests.Timeout:
            logger.warning(
                f"Ollama LLM timed out after {OLLAMA_LLM_TIMEOUT}s for query: {query[:80]}"
            )
            return GeneratorResponse(
                answer=(
                    f"⚠️  The model took too long to respond (timeout: {OLLAMA_LLM_TIMEOUT}s).\n\n"
                    "This can happen with large models or long contexts. Try:\n"
                    "  • Using a smaller/faster model (set OLLAMA_LLM_MODEL in .env)\n"
                    "  • Reducing TOP_K_RESULTS to pass less context\n"
                    "  • Increasing OLLAMA_LLM_TIMEOUT in .env\n"
                    "  • Running with --retrieve-only to skip LLM generation"
                ),
                model=self.model,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
        except requests.ConnectionError:
            logger.error("Cannot connect to Ollama server")
            return GeneratorResponse(
                answer=(
                    "⚠️  Could not connect to the Ollama server.\n\n"
                    f"Make sure Ollama is running: ollama serve\n"
                    f"Expected at: {self.base_url}"
                ),
                model=self.model,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
        except requests.RequestException as e:
            logger.error(f"Ollama generation failed: {e}")
            return GeneratorResponse(
                answer=(
                    f"⚠️  The model returned an error: {e}\n\n"
                    "Try running with --retrieve-only to skip LLM generation."
                ),
                model=self.model,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )

        # Ollama returns token counts in different fields
        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        }

        logger.info(f"Generated answer ({usage['total_tokens']} tokens)")

        return GeneratorResponse(
            answer=answer,
            model=data.get("model", self.model),
            usage=usage,
        )
