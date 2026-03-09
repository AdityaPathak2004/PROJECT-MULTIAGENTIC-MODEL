"""
Example 5 — Using individual agents directly (no orchestrator).

Demonstrates direct access to each specialist for targeted tasks.
"""

from core.client import get_client
from agents import ResearcherAgent, CoderAgent, CriticAgent

client = get_client()

# ── Coder: generate then debug ──────────────────────────────────────────────
print("=" * 60)
print("  Coder Agent Demo")
print("=" * 60)

coder = CoderAgent(client=client)

code_result = coder.run(
    "Write a Python function that finds all prime numbers up to N "
    "using the Sieve of Eratosthenes. Include timing benchmarks.",
    stream=True,
)

# ── Critic: review the generated code ──────────────────────────────────────
print("\n" + "=" * 60)
print("  Critic Agent Demo")
print("=" * 60)

critic = CriticAgent(client=client)

critique = critic.critique(
    original_task="Sieve of Eratosthenes with benchmarks",
    agent_output=code_result.content,
    stream=True,
)

# ── Researcher: answer a conceptual question ────────────────────────────────
print("\n" + "=" * 60)
print("  Researcher Agent Demo")
print("=" * 60)

researcher = ResearcherAgent(client=client, use_web_search=False)

research = researcher.run(
    "Why is the Sieve of Eratosthenes O(n log log n) and not O(n²)?",
    stream=True,
)

print(f"\nTokens used: {code_result.input_tokens + critique.input_tokens + research.input_tokens:,} in / "
      f"{code_result.output_tokens + critique.output_tokens + research.output_tokens:,} out")
