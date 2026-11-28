"""API configuration for the retrieval experiments."""

import os
from pathlib import Path
import sys


def require_opt_in():
    if os.environ.get("RAG_RUN_HISTORICAL_EXPERIMENTS") != "1":
        raise SystemExit(
            "Set RAG_RUN_HISTORICAL_EXPERIMENTS=1 to enable API requests for this experiment."
        )


def get_client():
    require_opt_in()
    parent = str(Path(__file__).resolve().parent.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from api_config import get_client as configured_client
    return configured_client()


def embedding_model():
    return os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")


def chat_model():
    return os.environ.get("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")
