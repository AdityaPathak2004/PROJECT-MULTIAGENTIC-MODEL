"""
Base agent class shared by every specialist.

Every agent:
  - Wraps a single AgentConfig
  - Maintains its own conversation history
  - Uses adaptive thinking (Opus 4.6) for complex reasoning
  - Supports streaming output
  - Exposes a clean ``run(task)`` interface
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional
import anthropic

from core.client import get_client
from core.config import AgentConfig
from core.streaming import _extract_text


@dataclass
class AgentResponse:
    """Structured result returned by every agent."""
    agent_name: str
    role: str
    content: str
    thinking: str = ""          # Internal reasoning (if available)
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_seconds: float = 0.0
    model: str = ""

    def __str__(self) -> str:
        return self.content


class BaseAgent:
    """
    Foundation for every specialist agent.

    Subclasses typically override only ``system_prompt`` and optionally
    ``_build_messages()`` for domain-specific prompt shaping.
    """

    def __init__(
        self,
        config: AgentConfig,
        client: Optional[anthropic.Anthropic] = None,
    ) -> None:
        self.config = config
        self.client = client or get_client()
        self._history: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        task: str,
        context: str = "",
        stream: bool = True,
        print_output: bool = True,
    ) -> AgentResponse:
        """
        Execute the agent on *task*, optionally enriched with *context*.

        Returns a structured ``AgentResponse``.
        """
        t0 = time.perf_counter()
        messages = self._build_messages(task, context)
        params = self._build_params(messages, stream=stream)

        if stream and print_output:
            response = self._stream_and_collect(params, print_output=print_output)
        else:
            response = self.client.messages.create(**params)

        elapsed = time.perf_counter() - t0
        return self._parse_response(response, elapsed)

    def reset_history(self) -> None:
        """Clear conversation history (start a fresh session)."""
        self._history.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_messages(self, task: str, context: str) -> list[dict]:
        """Compose the messages list for this turn."""
        if context:
            user_content = f"<context>\n{context}\n</context>\n\n{task}"
        else:
            user_content = task

        messages = list(self._history)
        messages.append({"role": "user", "content": user_content})
        return messages

    def _build_params(self, messages: list[dict], stream: bool = True) -> dict:
        """Assemble the full messages.create() / stream() parameter dict."""
        params: dict = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": messages,
        }
        if self.config.system_prompt:
            params["system"] = self.config.system_prompt

        # Adaptive thinking — let the model decide how much to reason
        if self.config.enable_thinking:
            params["thinking"] = {"type": "adaptive"}

        # Effort level (low / medium / high / max)
        if self.config.effort:
            params["output_config"] = {"effort": self.config.effort}

        return params

    def _stream_and_collect(
        self,
        params: dict,
        print_output: bool = True,
    ) -> anthropic.types.Message:
        """Stream the response, printing deltas, and return the final Message."""
        import sys

        label = f"[{self.config.name}]"
        if print_output:
            print(f"\n{'─'*60}")
            print(f"  {label}")
            print(f"{'─'*60}")

        with self.client.messages.stream(**params) as stream:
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
            print()
        return final

    def _parse_response(
        self,
        response: anthropic.types.Message,
        elapsed: float,
    ) -> AgentResponse:
        """Convert a raw Message into an AgentResponse."""
        text_parts: list[str] = []
        thinking_parts: list[str] = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                thinking_parts.append(block.thinking)

        return AgentResponse(
            agent_name=self.config.name,
            role=self.config.role,
            content="\n".join(text_parts),
            thinking="\n".join(thinking_parts),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            elapsed_seconds=elapsed,
            model=response.model,
        )
