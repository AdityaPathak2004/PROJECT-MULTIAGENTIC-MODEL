"""
Orchestrator — coordinates agents in a sequential pipeline.
"""
import time
from typing import Any
import logging

from .base import BaseAgent

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Runs agents sequentially, feeding each agent's output as
    the next agent's input.
    """

    def __init__(self, agents: list, verbose: bool = True):
        self.agents = agents
        self.verbose = verbose
        self._results: dict = {}

    def run(self, initial_data: Any) -> dict:
        """Execute the full pipeline and return per-agent results."""
        data = initial_data
        start = time.time()

        if self.verbose:
            names = [a.name for a in self.agents]
            print(f"\n{'='*60}")
            print(f"  Multi-Agent Pipeline  |  {len(self.agents)} agents")
            print(f"  Flow: {' → '.join(names)}")
            print(f"{'='*60}\n")

        for agent in self.agents:
            if self.verbose:
                print(f"  [{agent.name}] running...")
            try:
                result = agent.run(data)
                self._results[agent.name] = result
                data = result
                if self.verbose:
                    print(f"  [{agent.name}] done ✓\n")
            except Exception as exc:
                logger.error(f"[{agent.name}] failed: {exc}")
                self._results[agent.name] = {"error": str(exc)}
                if self.verbose:
                    print(f"  [{agent.name}] FAILED: {exc}\n")

        elapsed = time.time() - start
        if self.verbose:
            print(f"{'='*60}")
            print(f"  Pipeline complete in {elapsed:.2f}s")
            print(f"{'='*60}\n")

        return self._results

    def get_result(self, agent_name: str) -> Any:
        return self._results.get(agent_name)
