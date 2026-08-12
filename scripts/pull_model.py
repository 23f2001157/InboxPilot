"""Helper: pull a default Ollama model so the LLM-assisted agents work.

Usage:
    python scripts/pull_model.py                 # pull the preferred default
    python scripts/pull_model.py llama3.2        # pull a specific model
    python scripts/pull_model.py --list          # list currently available models

Requires the Ollama server to be running (start the Ollama app first).
"""

from __future__ import annotations

import sys

from inboxpilot.config import PREFERRED_OLLAMA_MODELS
from inboxpilot.llm.backend import OllamaBackend

DEFAULT_MODEL = PREFERRED_OLLAMA_MODELS[0]


def _list_models() -> None:
    backend = OllamaBackend()
    models = backend.available_models
    if not models:
        print("No models found. Is the Ollama server running? (Start the Ollama app.)")
        print(f"Preferred default: {DEFAULT_MODEL}")
        return
    print("Models available on this Ollama instance:")
    for name in models:
        print(f"  - {name}")


def _pull(model: str) -> None:
    import requests

    print(f"Pulling model '{model}' ... this can take a few minutes on first run.")
    try:
        # Ollama pull uses the tags endpoint with POST {name: model, stream: false}
        resp = requests.post(
            "http://localhost:11434/api/pull",
            json={"name": model, "stream": False},
            timeout=1200,
        )
        resp.raise_for_status()
        print(f"Model '{model}' is ready.")
    except requests.exceptions.RequestException as exc:
        print(f"Pull failed: {exc}")
        print("Make sure the Ollama server is running (start the Ollama app).")
        sys.exit(1)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--list" in args:
        _list_models()
    else:
        model = args[0] if args else DEFAULT_MODEL
        _pull(model)
