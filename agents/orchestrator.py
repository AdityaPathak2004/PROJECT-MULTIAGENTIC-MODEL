"""
Orchestrator Agent — the "brain" of the multi-agent system.

Responsibilities
----------------
1. Analyse the incoming task and decide which specialists to invoke.
2. Optionally run them in sequence (or signal the engine to run in parallel).
3. Review all sub-results and decide if another refinement round is needed.
4. Produce the routing plan as structured JSON so the engine can act on it.
"""

from __future__ import annotations

import json
import re
from typing import Optional
import anthropic

from core.config import AgentConfig, DEFAULT_CONFIG
from .base_agent import BaseAgent, AgentResponse


ROUTING_SYSTEM = """
You are a master AI orchestrator. Given a user task, produce a JSON routing plan.

Rules:
- Pick one or more agents from: researcher, coder, critic, synthesizer
- "researcher"  → information gathering, analysis, explanations, math, science
- "coder"       → code generation, debugging, algorithms, technical implementations
- "critic"      → review, validation, finding flaws, quality check
- "synthesizer" → combining multiple results, writing final polished output

Output ONLY valid JSON in this exact schema (no markdown fences):
{
  "task_type": "<research|coding|mixed>",
  "agents": ["<agent1>", "<agent2>", ...],
  "parallel": <true|false>,
  "rationale": "<one sentence>"
}

Always end with "synthesizer" if more than one agent is used.
"""


class OrchestratorAgent(BaseAgent):
    """Routes tasks to specialist agents and manages refinement loops."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        client: Optional[anthropic.Anthropic] = None,
    ) -> None:
        super().__init__(config or DEFAULT_CONFIG.orchestrator, client)

    def plan(self, task: str) -> dict:
        """
        Analyse ``task`` and return a routing plan dict:
        ``{"task_type": ..., "agents": [...], "parallel": bool, "rationale": ...}``
        """
        # Use a lightweight call (no streaming needed for JSON output)
        params = {
            "model": self.config.model,
            "max_tokens": 512,
            "system": ROUTING_SYSTEM,
            "messages": [{"role": "user", "content": task}],
            # Thinking helps for ambiguous/complex routing decisions
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "medium"},
        }
        response = self.client.messages.create(**params)

        raw = ""
        for block in response.content:
            if block.type == "text":
                raw += block.text

        return self._parse_plan(raw, task)

    def review_and_decide(
        self,
        original_task: str,
        agent_results: list[AgentResponse],
        round_num: int,
    ) -> dict:
        """
        After seeing all sub-agent results decide whether the answer is
        good enough or needs another refinement pass.

        Returns ``{"verdict": "accept" | "refine", "feedback": "..."}``
        """
        summaries = "\n\n".join(
            f"[{r.agent_name}]\n{r.content[:2000]}" for r in agent_results
        )
        prompt = (
            f"Original task:\n{original_task}\n\n"
            f"Agent outputs (round {round_num}):\n{summaries}\n\n"
            "Is the combined output sufficient, accurate, and complete?\n"
            'Respond with JSON: {"verdict": "accept" or "refine", "feedback": "<why>"}'
        )
        params = {
            "model": self.config.model,
            "max_tokens": 512,
            "system": self.config.system_prompt,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "medium"},
        }
        response = self.client.messages.create(**params)
        raw = "".join(
            b.text for b in response.content if b.type == "text"
        )
        try:
            # Strip possible markdown fences
            clean = re.sub(r"```[a-z]*\n?", "", raw).strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            return {"verdict": "accept", "feedback": raw}

    # ------------------------------------------------------------------

    def _parse_plan(self, raw: str, task: str) -> dict:
        """Best-effort JSON parse with a sensible fallback."""
        try:
            clean = re.sub(r"```[a-z]*\n?", "", raw).strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            # Fallback: infer from keywords
            task_lower = task.lower()
            if any(kw in task_lower for kw in ("code", "implement", "function", "class", "debug")):
                return {
                    "task_type": "coding",
                    "agents": ["coder", "critic", "synthesizer"],
                    "parallel": False,
                    "rationale": "Task looks like a coding problem.",
                }
            return {
                "task_type": "research",
                "agents": ["researcher", "synthesizer"],
                "parallel": False,
                "rationale": "Default to research + synthesis.",
            }
