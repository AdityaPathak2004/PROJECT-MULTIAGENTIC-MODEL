"""
Synthesizer Agent — final response composer.

Takes all specialist outputs and weaves them into a single, polished,
comprehensive answer that is better than any individual contribution.
"""

from __future__ import annotations

from typing import Optional
import anthropic

from core.config import AgentConfig, DEFAULT_CONFIG
from .base_agent import BaseAgent, AgentResponse


SYNTHESIS_TEMPLATE = """
You have received outputs from multiple specialist agents working on the same task.
Your job is to synthesize them into a single, definitive answer.

Original task:
{task}

Specialist outputs:
{outputs}

Instructions:
- Combine the best insights from every specialist.
- Remove redundancy without losing substance.
- Resolve any contradictions by siding with the most accurate source.
- Structure the response clearly with headings where appropriate.
- Make the final output noticeably better than any single specialist response.
- Do NOT include meta-commentary like "the researcher said…" — just give the answer.
"""


class SynthesizerAgent(BaseAgent):
    """
    Produces the final polished answer by fusing all agent contributions.
    """

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        client: Optional[anthropic.Anthropic] = None,
    ) -> None:
        super().__init__(config or DEFAULT_CONFIG.synthesizer, client)

    def synthesize(
        self,
        original_task: str,
        agent_responses: list,          # list[AgentResponse]
        stream: bool = True,
        print_output: bool = True,
    ) -> AgentResponse:
        """Fuse *agent_responses* into a single, high-quality answer."""
        outputs_text = "\n\n".join(
            f"### {r.agent_name} ({r.role})\n{r.content}"
            for r in agent_responses
            if r.content.strip()
        )
        prompt = SYNTHESIS_TEMPLATE.format(
            task=original_task,
            outputs=outputs_text,
        )
        return self.run(prompt, stream=stream, print_output=print_output)

    def refine(
        self,
        original_task: str,
        previous_answer: str,
        critique: str,
        stream: bool = True,
        print_output: bool = True,
    ) -> AgentResponse:
        """
        Improve *previous_answer* given a *critique*.

        Used during iterative refinement rounds.
        """
        prompt = (
            f"Original task:\n{original_task}\n\n"
            f"Current answer:\n{previous_answer}\n\n"
            f"Critique to address:\n{critique}\n\n"
            "Produce an improved answer that fully addresses the critique "
            "while preserving everything that was already correct."
        )
        return self.run(prompt, stream=stream, print_output=print_output)
