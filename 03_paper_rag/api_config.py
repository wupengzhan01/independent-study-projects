"""Environment-based API configuration for single- and multi-PDF retrieval."""

from functools import lru_cache
import os


def embedding_model():
    return os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")


def chat_model():
    return os.environ.get("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")


@lru_cache(maxsize=1)
def get_client():
    """Create a client only when a requested operation needs the API."""
    from openai import OpenAI

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY before indexing or asking a question.")
    options = {"api_key": key}
    base_url = os.environ.get("OPENAI_BASE_URL")
    if base_url:
        options["base_url"] = base_url
    return OpenAI(**options)

