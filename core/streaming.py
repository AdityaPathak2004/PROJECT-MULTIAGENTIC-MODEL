"""
Streaming utilities — pretty-print tokens as they arrive and collect
the full response without blocking.
"""

import sys
from typing import Generator
import anthropic


def stream_response(
    client: anthropic.Anthropic,
    *,
    model: str,
    messages: list[dict],
    system: str = "",
    max_tokens: int = 8192,
    thinking: dict | None = None,
    output_config: dict | None = None,
    tools: list[dict] | None = None,
    print_output: bool = True,
    label: str = "",
) -> anthropic.types.Message:
    """
    Stream a response, optionally printing each text delta, and return the
    final ``Message`` object (so callers get usage stats and stop_reason).
    """
    params: dict = dict(
        model=model,
        max_tokens=max_tokens,
        messages=messages,
    )
    if system:
        params["system"] = system
    if thinking:
        params["thinking"] = thinking
    if output_config:
        params["output_config"] = output_config
    if tools:
        params["tools"] = tools

    if label and print_output:
        print(f"\n{'─'*60}")
        print(f"  {label}")
        print(f"{'─'*60}")

    with client.messages.stream(**params) as stream:
        for event in stream:
            if (
                print_output
                and event.type == "content_block_delta"
                and hasattr(event.delta, "text")
            ):
                sys.stdout.write(event.delta.text)
                sys.stdout.flush()

        final = stream.get_final_message()

    if print_output:
        print()  # newline after streamed text
    return final


def print_stream(
    client: anthropic.Anthropic,
    **kwargs,
) -> str:
    """Convenience wrapper: stream and return the text content."""
    msg = stream_response(client, **kwargs)
    return _extract_text(msg)


def _extract_text(message: anthropic.types.Message) -> str:
    """Pull all text blocks from a Message into a single string."""
    parts = []
    for block in message.content:
        if hasattr(block, "text"):
            parts.append(block.text)
    return "\n".join(parts)
