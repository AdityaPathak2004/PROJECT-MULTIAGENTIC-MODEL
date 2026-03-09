"""
Example 2 — Code generation with automatic critique & refinement.

The orchestrator routes to coder → critic → synthesizer.
The critic finds any issues and the synthesizer produces the final code.
"""

from core.orchestration import MultiAgentSystem
from core.config import DEFAULT_CONFIG

config = DEFAULT_CONFIG
config.max_refinement_rounds = 1   # one critique → refine cycle

system = MultiAgentSystem(config=config)

result = system.run(
    """
    Implement a thread-safe LRU (Least Recently Used) cache in Python.

    Requirements:
    - Generic type hints (works for any key/value types)
    - O(1) get and put operations
    - Configurable max capacity
    - Thread-safe for concurrent access
    - Pytest unit tests covering all edge cases
    - Clear docstrings
    """,
    stream=True,
)

print("\n" + "─" * 60)
print(result.summary())
