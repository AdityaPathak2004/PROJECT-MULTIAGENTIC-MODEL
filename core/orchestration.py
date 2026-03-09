"""
Orchestration Engine — wires all agents together into a coherent pipeline.

Flow
----
1.  Orchestrator analyses the task and returns a routing plan.
2.  Specialist agents (researcher / coder / critic) run on the task.
3.  Synthesizer fuses all specialist outputs into one polished answer.
4.  Orchestrator reviews the synthesis; if not satisfied (and rounds remain),
    Critic analyses the synthesis and Synthesizer refines it.
5.  Final answer is returned.

Parallel execution is supported for independent agents via asyncio.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

import anthropic

from core.client import get_client
from core.config import Config, DEFAULT_CONFIG
from tools.memory import SharedMemory
from agents.base_agent import AgentResponse
from agents.orchestrator import OrchestratorAgent
from agents.researcher import ResearcherAgent
from agents.coder import CoderAgent
from agents.critic import CriticAgent
from agents.synthesizer import SynthesizerAgent


@dataclass
class SystemResponse:
    """Top-level result returned by the multi-agent system."""
    task: str
    final_answer: str
    routing_plan: dict = field(default_factory=dict)
    agent_responses: list[AgentResponse] = field(default_factory=list)
    refinement_rounds: int = 0
    total_elapsed: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    def summary(self) -> str:
        lines = [
            f"Task         : {self.task[:80]}{'…' if len(self.task)>80 else ''}",
            f"Agents used  : {self.routing_plan.get('agents', [])}",
            f"Rounds       : {self.refinement_rounds}",
            f"Input tokens : {self.total_input_tokens:,}",
            f"Output tokens: {self.total_output_tokens:,}",
            f"Elapsed      : {self.total_elapsed:.1f}s",
        ]
        return "\n".join(lines)


class MultiAgentSystem:
    """
    The top-level entry point for the multi-agent AI system.

    Example
    -------
        system = MultiAgentSystem()
        result = system.run("Explain quantum entanglement with code examples")
        print(result.final_answer)
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        client: Optional[anthropic.Anthropic] = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.client = client or get_client()
        self.memory = SharedMemory()

        # Instantiate all agents (share the same HTTP client to reuse connections)
        self.orchestrator = OrchestratorAgent(config.orchestrator, self.client)
        self.researcher = ResearcherAgent(config.researcher, self.client)
        self.coder = CoderAgent(config.coder, self.client)
        self.critic = CriticAgent(config.critic, self.client)
        self.synthesizer = SynthesizerAgent(config.synthesizer, self.client)

        self._agent_map = {
            "researcher": self.researcher,
            "coder": self.coder,
            "critic": self.critic,
            "synthesizer": self.synthesizer,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        task: str,
        stream: bool = True,
        verbose: bool = True,
    ) -> SystemResponse:
        """
        Run the full multi-agent pipeline on *task*.

        Parameters
        ----------
        task    : The user's request.
        stream  : Print tokens as they are generated.
        verbose : Print routing decisions and progress banners.

        Returns
        -------
        SystemResponse with `final_answer` and usage stats.
        """
        t0 = time.perf_counter()

        # ── Step 1: Route ───────────────────────────────────────────────
        if verbose:
            print(f"\n{'═'*60}")
            print(f"  Multi-Agent AI System")
            print(f"{'═'*60}")
            print(f"\nTask: {task}\n")
            print("[ Orchestrator ] Analysing task and building routing plan…")

        plan = self.orchestrator.plan(task)

        if verbose:
            agents_str = " → ".join(plan.get("agents", []))
            print(f"[ Routing Plan ] {agents_str}")
            print(f"                 {plan.get('rationale', '')}\n")

        # ── Step 2: Run specialist agents ──────────────────────────────
        agent_names: list[str] = plan.get("agents", ["researcher", "synthesizer"])
        # Always exclude synthesizer from the specialist pass (it runs last)
        specialist_names = [n for n in agent_names if n != "synthesizer"]

        specialist_results: list[AgentResponse] = []

        if plan.get("parallel") and len(specialist_names) > 1:
            specialist_results = asyncio.run(
                self._run_parallel(task, specialist_names, stream=stream)
            )
        else:
            for name in specialist_names:
                agent = self._agent_map.get(name)
                if agent:
                    result = agent.run(task, stream=stream, print_output=stream)
                    specialist_results.append(result)
                    self.memory.store(f"{name}_output", result.content, agent=name)

        # ── Step 3: Synthesize ──────────────────────────────────────────
        if "synthesizer" in agent_names and len(specialist_results) > 0:
            if verbose:
                print("\n[ Synthesizer ] Composing final answer…")
            synthesis = self.synthesizer.synthesize(
                task,
                specialist_results,
                stream=stream,
                print_output=stream,
            )
        elif specialist_results:
            # Single-agent path — just use that agent's output directly
            synthesis = specialist_results[-1]
        else:
            synthesis = AgentResponse(
                agent_name="Fallback",
                role="fallback",
                content="No agents produced output.",
            )

        # ── Step 4: Iterative refinement ───────────────────────────────
        all_responses = specialist_results + [synthesis]
        refinement_rounds = 0

        for round_num in range(1, self.config.max_refinement_rounds + 1):
            verdict = self.orchestrator.review_and_decide(
                task, all_responses, round_num
            )
            if verdict.get("verdict") != "refine":
                break

            if verbose:
                print(f"\n[ Refinement Round {round_num} ] {verdict.get('feedback', '')[:120]}")

            critique = self.critic.critique(
                task,
                synthesis.content,
                stream=False,
                print_output=False,
            )
            synthesis = self.synthesizer.refine(
                task,
                synthesis.content,
                critique.content,
                stream=stream,
                print_output=stream,
            )
            all_responses.append(critique)
            all_responses.append(synthesis)
            refinement_rounds += 1

        # ── Step 5: Collect stats and return ───────────────────────────
        elapsed = time.perf_counter() - t0
        total_in = sum(r.input_tokens for r in all_responses)
        total_out = sum(r.output_tokens for r in all_responses)

        if verbose:
            print(f"\n{'═'*60}")
            print(f"  Done in {elapsed:.1f}s  |  "
                  f"tokens in={total_in:,} out={total_out:,}")
            print(f"{'═'*60}\n")

        return SystemResponse(
            task=task,
            final_answer=synthesis.content,
            routing_plan=plan,
            agent_responses=all_responses,
            refinement_rounds=refinement_rounds,
            total_elapsed=elapsed,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
        )

    # ------------------------------------------------------------------
    # Async parallel runner
    # ------------------------------------------------------------------

    async def _run_parallel(
        self,
        task: str,
        agent_names: list[str],
        stream: bool = False,   # streaming doesn't mix well with parallel
    ) -> list[AgentResponse]:
        """Run multiple agents concurrently using asyncio threads."""
        loop = asyncio.get_event_loop()

        async def run_agent(name: str) -> AgentResponse:
            agent = self._agent_map[name]
            # Run the synchronous agent in a thread pool so the event loop
            # can advance all agents concurrently
            return await loop.run_in_executor(
                None,
                lambda: agent.run(task, stream=False, print_output=False),
            )

        tasks = [run_agent(name) for name in agent_names if name in self._agent_map]
        results = await asyncio.gather(*tasks)
        return list(results)
