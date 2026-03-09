"""
Example 4 — Parallel agent execution.

Researcher and Coder run concurrently (in separate threads) then
the Synthesizer fuses their outputs.

This is useful for tasks that have both a conceptual side
(explanation) and a practical side (implementation).
"""

from core.orchestration import MultiAgentSystem
from core.config import DEFAULT_CONFIG

config = DEFAULT_CONFIG
config.enable_parallel = True
config.max_refinement_rounds = 0   # skip refinement for speed

system = MultiAgentSystem(config=config)

# Force a mixed task that will exercise both researcher and coder in parallel
result = system.run(
    "Explain how the Raft consensus algorithm works (conceptual overview) "
    "AND implement a minimal Raft leader election in Python.",
    stream=False,   # streaming + parallel don't mix; collect quietly
    verbose=True,
)

print(result.final_answer)
print("\n" + "─" * 60)
print(result.summary())
