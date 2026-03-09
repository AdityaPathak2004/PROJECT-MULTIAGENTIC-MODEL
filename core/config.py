"""
Configuration for the Multi-Agent AI System.
"""

from dataclasses import dataclass, field
from typing import Optional


# Default flagship model — the most capable Claude available
FLAGSHIP_MODEL = "claude-opus-4-6"
FAST_MODEL = "claude-haiku-4-5"
BALANCED_MODEL = "claude-sonnet-4-6"


@dataclass
class AgentConfig:
    """Per-agent configuration."""
    name: str
    role: str
    model: str = FLAGSHIP_MODEL
    max_tokens: int = 8192
    # Adaptive thinking unlocks deep reasoning without a fixed budget
    enable_thinking: bool = True
    # "max" effort squeezes the most out of Opus 4.6's reasoning
    effort: str = "max"
    temperature: Optional[float] = None
    system_prompt: str = ""


@dataclass
class Config:
    """Global system configuration."""
    # Orchestrator uses Opus 4.6 with max effort + adaptive thinking
    orchestrator: AgentConfig = field(default_factory=lambda: AgentConfig(
        name="Orchestrator",
        role="orchestrator",
        model=FLAGSHIP_MODEL,
        max_tokens=8192,
        enable_thinking=True,
        effort="max",
        system_prompt=(
            "You are a master orchestrator that routes complex tasks to the right "
            "specialist agents and synthesizes their outputs into the best possible answer. "
            "Always decompose hard problems, delegate to specialists, and verify results."
        ),
    ))

    researcher: AgentConfig = field(default_factory=lambda: AgentConfig(
        name="Researcher",
        role="researcher",
        model=FLAGSHIP_MODEL,
        max_tokens=8192,
        enable_thinking=True,
        effort="high",
        system_prompt=(
            "You are a world-class researcher. You gather, analyze, and synthesize "
            "information with precision and depth. Cite your reasoning clearly, identify "
            "uncertainties, and provide comprehensive answers backed by strong analysis."
        ),
    ))

    coder: AgentConfig = field(default_factory=lambda: AgentConfig(
        name="Coder",
        role="coder",
        model=FLAGSHIP_MODEL,
        max_tokens=16384,
        enable_thinking=True,
        effort="high",
        system_prompt=(
            "You are an elite software engineer. You write clean, efficient, well-tested "
            "code. You deeply understand algorithms, system design, and best practices. "
            "Always include error handling, type hints, docstrings, and tests."
        ),
    ))

    critic: AgentConfig = field(default_factory=lambda: AgentConfig(
        name="Critic",
        role="critic",
        model=FLAGSHIP_MODEL,
        max_tokens=4096,
        enable_thinking=True,
        effort="high",
        system_prompt=(
            "You are a rigorous critic and validator. You find flaws, edge cases, "
            "logical errors, and missing considerations in any piece of work. "
            "Be direct about weaknesses and suggest concrete improvements."
        ),
    ))

    synthesizer: AgentConfig = field(default_factory=lambda: AgentConfig(
        name="Synthesizer",
        role="synthesizer",
        model=FLAGSHIP_MODEL,
        max_tokens=8192,
        enable_thinking=True,
        effort="high",
        system_prompt=(
            "You are a master synthesizer. You take multiple expert perspectives and "
            "combine them into a single, cohesive, high-quality response that is better "
            "than any individual contribution. Remove redundancy, resolve conflicts, "
            "and produce the clearest, most complete answer possible."
        ),
    ))

    # Maximum rounds of refinement for iterative improvement
    max_refinement_rounds: int = 2
    # Whether to run independent agents in parallel (requires async)
    enable_parallel: bool = True
    # Stream output token by token
    enable_streaming: bool = True


# Singleton config instance
DEFAULT_CONFIG = Config()
