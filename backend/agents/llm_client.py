"""Swappable LLM client wrapper with Google Gemini (google-genai) as default."""

from __future__ import annotations

import logging
import re
import time
from typing import Protocol

from google import genai
from google.genai import types

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)
_RETRY_DELAY_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


class LLMClientProtocol(Protocol):
    """Minimal protocol implemented by both GeminiLLMClient and test doubles."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Generate a text completion given system and user prompts."""
        ...


class MissingAPIKeyError(RuntimeError):
    """Raised when no Gemini API key is configured in .env or request override."""


class GeminiAuthError(RuntimeError):
    """Raised when the Gemini Developer API rejects credentials or permissions."""


class GeminiLLMClient:
    """Google Gemini client using the native Gemini Developer API (generativelanguage.googleapis.com)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        resolved_key = (api_key or cfg.gemini_api_key or "").strip()
        if not resolved_key or resolved_key == "your_gemini_api_key_here":
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not configured. Add it to .env or provide it in the Streamlit sidebar."
            )
        self.model = (model or cfg.gemini_model).strip()
        self.api_key = resolved_key
        # Always use native Gemini Developer API (supports both AIza... and AQ... Google AI Studio keys)
        self._client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=45_000),
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Call Gemini via the native Developer API with polite 429 rate-limit retry."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        )
        max_attempts = 4
        for attempt in range(1, max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                return (response.text or "").strip()
            except Exception as exc:
                msg = str(exc)
                if "API_KEY_INVALID" in msg or "401" in msg or "403" in msg or "PERMISSION_DENIED" in msg:
                    raise GeminiAuthError(f"Gemini API authentication failed: {msg}") from exc
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < max_attempts:
                    m = _RETRY_DELAY_RE.search(msg)
                    wait_s = min(float(m.group(1)) + 2.0, 65.0) if m else 15.0 * attempt
                    logger.warning(
                        "Gemini rate limit (429) on attempt %d/%d; waiting %.1fs before retry.",
                        attempt,
                        max_attempts,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                raise
        raise RuntimeError("Gemini generation failed after retries.")
