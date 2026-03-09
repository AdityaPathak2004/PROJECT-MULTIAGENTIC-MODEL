# Multi-Agent AI System

A production-grade multi-agent AI system built on **Claude Opus 4.6** that matches and often surpasses flagship model performance by combining:

- **Adaptive Thinking** — each agent reasons deeply before answering
- **Specialised Roles** — five expert agents, each tuned to a specific job
- **Iterative Refinement** — a critic evaluates outputs and the synthesizer improves them
- **Parallel Execution** — independent agents can run concurrently
- **Live Web Search** — researcher agents fetch real-time information
- **Shared Memory** — agents share context without re-sending full text

---

## Architecture

```
User Task
    │
    ▼
┌─────────────────────────────────────────┐
│          Orchestrator Agent              │
│  (Opus 4.6 + adaptive thinking + max    │
│   effort — routes tasks, reviews output)│
└──────────────┬──────────────────────────┘
               │  routing plan
    ┌──────────┼──────────┐
    ▼          ▼          ▼
┌────────┐ ┌──────┐ ┌────────┐
│Research│ │Coder │ │Critic  │
│  Agent │ │Agent │ │ Agent  │
│(web    │ │(code │ │(finds  │
│search) │ │exec) │ │ flaws) │
└────┬───┘ └──┬───┘ └───┬────┘
     │        │          │
     └────────┴──────────┘
                 │
                 ▼
        ┌────────────────┐
        │  Synthesizer   │
        │    Agent       │
        │ (final answer) │
        └────────────────┘
                 │
         ┌───────┴──────┐
         │   Review?    │  ◄── Orchestrator decides
         └──────┬───────┘
         refine │ accept
                ▼
          Final Answer
```

### Agents

| Agent | Role | Model | Thinking |
|---|---|---|---|
| **Orchestrator** | Routes tasks, reviews quality | Opus 4.6 | Adaptive, effort=max |
| **Researcher** | Deep analysis, web search | Opus 4.6 | Adaptive, effort=high |
| **Coder** | Code generation, debugging | Opus 4.6 | Adaptive, effort=high |
| **Critic** | Finds flaws, validates | Opus 4.6 | Adaptive, effort=high |
| **Synthesizer** | Fuses outputs, final answer | Opus 4.6 | Adaptive, effort=high |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Run

```bash
# Interactive REPL
python main.py

# Single query (streamed)
python main.py "Implement a red-black tree in Python with full test coverage"

# Quiet mode
python main.py --quiet "What is the time complexity of Dijkstra's algorithm?"

# Print token stats
python main.py --summary "Explain RLHF and its alternatives"
```

---

## Usage as a Library

### Full pipeline (recommended)

```python
from core.orchestration import MultiAgentSystem

system = MultiAgentSystem()

result = system.run(
    "Explain the CAP theorem and implement a simple AP key-value store",
    stream=True,
)

print(result.final_answer)
print(result.summary())
```

### Individual agents

```python
from core.client import get_client
from agents import ResearcherAgent, CoderAgent, CriticAgent, SynthesizerAgent

client = get_client()

# Research with live web search
researcher = ResearcherAgent(client=client, use_web_search=True)
research = researcher.run("Latest advances in LLM reasoning (2025)")

# Code generation
coder = CoderAgent(client=client)
code = coder.run("Implement async rate limiter in Python")

# Critique the code
critic = CriticAgent(client=client)
review = critic.critique("async rate limiter", code.content)

# Synthesize everything
synth = SynthesizerAgent(client=client)
final = synth.synthesize(
    "async rate limiter with review",
    [code, review],
)
print(final.content)
```

### Custom configuration

```python
from core.config import Config, AgentConfig
from core.orchestration import MultiAgentSystem

config = Config()
config.max_refinement_rounds = 3          # more refinement = higher quality
config.researcher.enable_thinking = True  # adaptive thinking on by default
config.coder.max_tokens = 32768           # allow longer code outputs

system = MultiAgentSystem(config=config)
```

---

## Examples

| File | What it demonstrates |
|---|---|
| `examples/basic_query.py` | Default research pipeline |
| `examples/code_generation.py` | Code → Critique → Refine loop |
| `examples/research_task.py` | Researcher + web search + synthesizer |
| `examples/parallel_agents.py` | Researcher and Coder running concurrently |
| `examples/standalone_agents.py` | Direct access to individual agents |

Run any example:

```bash
python examples/basic_query.py
python examples/code_generation.py
```

---

## How It Beats Single-Model Responses

| Technique | Effect |
|---|---|
| **Adaptive thinking** | Model reasons step-by-step before answering |
| **effort=max** | Maximum compute allocated to each response |
| **Specialised prompts** | Each agent is an expert in its narrow domain |
| **Critique loop** | Errors and gaps are caught before the final answer |
| **Synthesis** | Multiple perspectives are merged into a better whole |
| **Web search** | Researcher has access to up-to-date information |

---

## Project Structure

```
.
├── agents/
│   ├── base_agent.py       # Foundation for all agents
│   ├── orchestrator.py     # Routes tasks, reviews quality
│   ├── researcher.py       # Research + web search specialist
│   ├── coder.py            # Code generation specialist
│   ├── critic.py           # Validation and critique specialist
│   └── synthesizer.py      # Final answer composer
├── core/
│   ├── client.py           # Anthropic client factory
│   ├── config.py           # All agent and system settings
│   ├── streaming.py        # Token-streaming utilities
│   └── orchestration.py    # Full pipeline wiring
├── tools/
│   ├── memory.py           # Shared in-process memory
│   └── tool_registry.py    # Claude server-side tool catalog
├── examples/               # Runnable usage examples
├── main.py                 # CLI entry point
└── requirements.txt
```

---

## Requirements

- Python 3.11+
- `anthropic >= 0.50.0`
- `ANTHROPIC_API_KEY` environment variable

---

## Cost Notes

All agents use **Claude Opus 4.6** ($5/1M input, $25/1M output tokens).
A typical multi-agent run with refinement uses ~10,000–40,000 tokens total.

To reduce costs, switch to `claude-sonnet-4-6` in `core/config.py`.

---

## License

MIT
