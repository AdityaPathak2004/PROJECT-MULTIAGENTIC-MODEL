"""
Anthropic client factory with automatic API key detection.
"""

import os
import anthropic


def get_client(api_key: str | None = None) -> anthropic.Anthropic:
    """
    Return a synchronous Anthropic client.

    The API key is resolved in this order:
    1. Explicit ``api_key`` argument
    2. ``ANTHROPIC_API_KEY`` environment variable
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Export it before running the system:\n"
            "  export ANTHROPIC_API_KEY=sk-ant-..."
        )
    return anthropic.Anthropic(api_key=key)


def get_async_client(api_key: str | None = None) -> anthropic.AsyncAnthropic:
    """
    Return an asynchronous Anthropic client.
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set."
        )
    return anthropic.AsyncAnthropic(api_key=key)
