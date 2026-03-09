"""
Researcher Agent — deep analysis, explanations, and information synthesis.

Uses web_search when available, falls back to pure in-context reasoning
with adaptive thinking enabled for maximum accuracy.
"""

from __future__ import annotations

from typing import Optional
import anthropic

from core.config import AgentConfig, DEFAULT_CONFIG
from .base_agent import BaseAgent, AgentResponse


# Claude's built-in web_search tool (server-side, no client code needed)
WEB_SEARCH_TOOL = {
    "type": "web_search_20260209",
    "name": "web_search",
}

WEB_FETCH_TOOL = {
    "type": "web_fetch_20260209",
    "name": "web_fetch",
}


class ResearcherAgent(BaseAgent):
    """
    Specialist for research, analysis, explanations, science, and math.

    By default uses Claude's built-in web_search tool so it can access
    up-to-date information for any query.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        client: Optional[anthropic.Anthropic] = None,
        use_web_search: bool = True,
    ) -> None:
        super().__init__(config or DEFAULT_CONFIG.researcher, client)
        self.use_web_search = use_web_search

    def run(
        self,
        task: str,
        context: str = "",
        stream: bool = True,
        print_output: bool = True,
    ) -> AgentResponse:
        """Research *task* deeply and return a comprehensive answer."""
        import time

        t0 = time.perf_counter()
        messages = self._build_messages(task, context)
        params = self._build_params(messages, stream=stream)

        # Attach web search tools when enabled
        if self.use_web_search:
            params["tools"] = [WEB_SEARCH_TOOL, WEB_FETCH_TOOL]
            # web_search_20260209 handles its own agentic loop server-side,
            # so we just need a single API call
            params.pop("thinking", None)  # Not compatible with server-side tools
            params.pop("output_config", None)

        if stream and print_output:
            response = self._stream_and_collect(params, print_output=print_output)
        else:
            response = self.client.messages.create(**params)

        # Handle pause_turn (server-side tool loop hit its limit — continue)
        max_continuations = 5
        continuations = 0
        while (
            response.stop_reason == "pause_turn"
            and continuations < max_continuations
        ):
            messages = [
                {"role": "user", "content": task},
                {"role": "assistant", "content": response.content},
            ]
            params["messages"] = messages
            response = self.client.messages.create(**params)
            continuations += 1

        elapsed = time.perf_counter() - t0
        return self._parse_response(response, elapsed)

    def _build_params(self, messages: list[dict], stream: bool = True) -> dict:
        params = super()._build_params(messages, stream=stream)
        return params
