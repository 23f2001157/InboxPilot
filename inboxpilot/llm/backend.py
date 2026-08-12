"""Thin Ollama client with availability detection and graceful fallback.

Only ``requests`` is used (no ollama SDK), keeping dependencies light.  The
pipeline treats the backend as *optional*: ``is_available()`` gates whether
the LLM-assisted paths in Triage / Context / Reply run at all.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import requests

from inboxpilot.config import (
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_ENDPOINT,
    OLLAMA_TAGS_ENDPOINT,
    OLLAMA_TIMEOUT_SECONDS,
    PREFERRED_OLLAMA_MODELS,
)


class OllamaBackend:
    """Minimal Ollama client.

    Parameters
    ----------
    model:
        Explicit model name.  When ``None``, a model is auto-selected from the
        running Ollama instance using :attr:`PREFERRED_OLLAMA_MODELS`.
    base_url:
        Ollama server root, default ``http://localhost:11434``.
    """

    def __init__(self, model: Optional[str] = None, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self._model = model
        self._cached_models: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    @property
    def available_models(self) -> List[str]:
        """Models currently loaded/available on the Ollama instance."""
        if self._cached_models is not None:
            return self._cached_models
        try:
            resp = requests.get(
                f"{self.base_url}{OLLAMA_TAGS_ENDPOINT}", timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                models = [
                    m.get("name", "")
                    for m in data.get("models", [])
                    if m.get("name")
                ]
                self._cached_models = models
                return models
        except requests.RequestException:
            pass
        return []

    @property
    def model(self) -> Optional[str]:
        if self._model:
            return self._model
        models = self.available_models
        for preferred in PREFERRED_OLLAMA_MODELS:
            for name in models:
                if name.startswith(preferred):
                    return name
        return models[0] if models else None

    def is_available(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def chat(self, messages: List[Dict[str, str]], *,
             temperature: float = 0.3, max_tokens: int = 512,
             format_json: bool = False) -> Optional[str]:
        """Call the Ollama chat endpoint.

        Returns the assistant text, or ``None`` on any failure so callers can
        fall back to rules.
        """
        if not self.is_available():
            return None
        payload: Dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if format_json:
            payload["format"] = "json"
        try:
            resp = requests.post(
                f"{self.base_url}{OLLAMA_CHAT_ENDPOINT}",
                json=payload,
                timeout=OLLAMA_TIMEOUT_SECONDS,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            return data.get("message", {}).get("content") or data.get("response")
        except (requests.RequestException, ValueError, KeyError):
            return None

    def complete(self, prompt: str, **kwargs) -> Optional[str]:
        """Single-turn completion helper."""
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    # ------------------------------------------------------------------
    def extract_json_object(self, text: Optional[str]) -> Optional[dict]:
        """Best-effort parse of a JSON object from an LLM response."""
        if not text:
            return None
        text = text.strip()
        # Strip markdown code fences.
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except (ValueError, json.JSONDecodeError):
            pass
        # Fall back to the first {...} block.
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except (ValueError, json.JSONDecodeError):
                return None
        return None


_default_backend: Optional[OllamaBackend] = None


def get_backend(model: Optional[str] = None, force_refresh: bool = False) -> OllamaBackend:
    """Process-wide singleton backend (optionally bound to a model)."""
    global _default_backend
    if _default_backend is None or force_refresh:
        _default_backend = OllamaBackend(model=model)
    elif model and model != _default_backend._model:
        _default_backend = OllamaBackend(model=model)
    return _default_backend
