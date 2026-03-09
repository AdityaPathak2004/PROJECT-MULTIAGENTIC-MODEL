"""
Coder Agent — expert software engineer.

Generates clean, well-tested, production-grade code with:
- Type hints and docstrings
- Error handling
- Unit tests
- Code execution for self-verification (when enabled)
"""

from __future__ import annotations

import time
from typing import Optional
import anthropic

from core.config import AgentConfig, DEFAULT_CONFIG
from .base_agent import BaseAgent, AgentResponse


CODE_EXECUTION_TOOL = {
    "type": "code_execution_20260120",
    "name": "code_execution",
}

CODER_SUFFIX = """
When writing code:
1. Include complete, runnable implementations — no placeholders.
2. Add type hints for all function signatures.
3. Include docstrings for all public functions and classes.
4. Add inline comments for non-obvious logic.
5. Write unit tests using pytest conventions.
6. Handle edge cases and invalid inputs gracefully.
7. Prefer standard library when possible; list any third-party deps.
"""


class CoderAgent(BaseAgent):
    """
    Specialist for code generation, debugging, and algorithm design.

    Optionally uses the code_execution tool to run and verify its own code.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        client: Optional[anthropic.Anthropic] = None,
        verify_with_execution: bool = False,
    ) -> None:
        super().__init__(config or DEFAULT_CONFIG.coder, client)
        self.verify_with_execution = verify_with_execution
        # Inject coding conventions into system prompt
        self.config.system_prompt = self.config.system_prompt + "\n" + CODER_SUFFIX

    def run(
        self,
        task: str,
        context: str = "",
        stream: bool = True,
        print_output: bool = True,
    ) -> AgentResponse:
        """Write code for *task*, optionally execute it to verify correctness."""
        t0 = time.perf_counter()
        messages = self._build_messages(task, context)
        params = self._build_params(messages, stream=stream)

        if self.verify_with_execution:
            # When using server-side code execution, remove thinking/effort
            # (not compatible with server-side tool loops)
            params.pop("thinking", None)
            params.pop("output_config", None)
            params["tools"] = [CODE_EXECUTION_TOOL]

        if stream and print_output:
            response = self._stream_and_collect(params, print_output=print_output)
        else:
            response = self.client.messages.create(**params)

        # Continue if server-side loop hit its limit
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

    def debug(self, code: str, error: str, stream: bool = True) -> AgentResponse:
        """Debug *code* given an *error* message."""
        task = (
            f"Debug the following code. The error is:\n```\n{error}\n```\n\n"
            f"Code to fix:\n```python\n{code}\n```\n\n"
            "Explain what caused the bug and provide the corrected code."
        )
        return self.run(task, stream=stream)

    def review(self, code: str, stream: bool = True) -> AgentResponse:
        """Code review — identify issues, suggest improvements."""
        task = (
            f"Review this code thoroughly:\n```\n{code}\n```\n\n"
            "Identify: bugs, security issues, performance problems, style violations, "
            "missing edge cases. Suggest concrete fixes."
        )
        return self.run(task, stream=stream)
