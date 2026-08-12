"""LLM backend (Ollama) and structured prompts.

The pipeline degrades gracefully: if Ollama is unreachable or no model is
available, every agent falls back to its rule-based path and the system still
works end to end (Sections VII and XI).
"""

from inboxpilot.llm.backend import OllamaBackend, get_backend

__all__ = ["OllamaBackend", "get_backend"]
