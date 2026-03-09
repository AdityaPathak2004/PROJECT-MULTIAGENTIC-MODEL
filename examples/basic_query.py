"""
Example 1 — Basic multi-agent query.

Demonstrates the default pipeline: orchestrator routes to researcher +
synthesizer to answer a research question with deep reasoning.
"""

from core.orchestration import MultiAgentSystem

system = MultiAgentSystem()

result = system.run(
    "Explain the CAP theorem in distributed systems. "
    "When should I choose AP vs CP systems? Give real-world examples.",
    stream=True,
)

print("\n" + "─" * 60)
print(result.summary())
