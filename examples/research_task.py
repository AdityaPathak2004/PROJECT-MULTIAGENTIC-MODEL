"""
Example 3 — Deep research task with web search.

The researcher agent uses Claude's built-in web_search tool to fetch
up-to-date information before composing the answer.
"""

from agents import ResearcherAgent, SynthesizerAgent
from agents.base_agent import AgentResponse
from core.client import get_client

client = get_client()

# Researcher with live web search enabled
researcher = ResearcherAgent(client=client, use_web_search=True)

print("[ Researcher ] Gathering information with web search…\n")
research = researcher.run(
    "What are the latest breakthroughs in quantum computing in 2024-2025? "
    "Focus on error correction advances and practical qubit counts achieved.",
    stream=True,
)

# Synthesizer polishes the raw research output
synthesizer = SynthesizerAgent(client=client)

print("\n[ Synthesizer ] Composing final answer…\n")
final = synthesizer.synthesize(
    original_task="Quantum computing breakthroughs 2024-2025",
    agent_responses=[research],
    stream=True,
)

print("\n" + "─" * 60)
print(f"Total tokens: in={research.input_tokens + final.input_tokens:,} "
      f"out={research.output_tokens + final.output_tokens:,}")
