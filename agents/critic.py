"""
Critic Agent — rigorous reviewer and validator.

Finds flaws, logical gaps, missing edge cases, and factual errors in
any piece of work produced by other agents.
"""

from __future__ import annotations

from typing import Optional
import anthropic

from core.config import AgentConfig, DEFAULT_CONFIG
from .base_agent import BaseAgent, AgentResponse


CRITIC_TASK_TEMPLATE = """
Review the following output from another AI agent.

Original task:
{task}

Agent output to review:
{output}

Provide a structured critique:
1. **Correctness** — Is the information/code accurate?
2. **Completeness** — What is missing or under-addressed?
3. **Clarity** — Is the explanation clear and well-structured?
4. **Edge cases** — What scenarios were not handled?
5. **Improvements** — List the top 3 concrete changes that would make this significantly better.

Be specific, direct, and constructive.
"""


class CriticAgent(BaseAgent):
    """
    Validates and critiques outputs from other agents.

    Returns a structured critique that the Synthesizer uses to produce
    the final, improved answer.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        client: Optional[anthropic.Anthropic] = None,
    ) -> None:
        super().__init__(config or DEFAULT_CONFIG.critic, client)

    def critique(
        self,
        original_task: str,
        agent_output: str,
        stream: bool = True,
        print_output: bool = True,
    ) -> AgentResponse:
        """Critique *agent_output* with respect to *original_task*."""
        review_prompt = CRITIC_TASK_TEMPLATE.format(
            task=original_task,
            output=agent_output,
        )
        return self.run(review_prompt, stream=stream, print_output=print_output)

    def fact_check(
        self,
        claim: str,
        stream: bool = True,
    ) -> AgentResponse:
        """Fact-check a specific *claim*."""
        task = (
            f"Fact-check this claim:\n\"{claim}\"\n\n"
            "Assess accuracy (correct / incorrect / uncertain), explain your reasoning, "
            "and provide the correct information if needed."
        )
        return self.run(task, stream=stream)
