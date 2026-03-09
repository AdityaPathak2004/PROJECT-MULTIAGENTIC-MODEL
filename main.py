#!/usr/bin/env python3
"""
Multi-Agent AI System — entry point.

Usage
-----
    # Interactive REPL
    python main.py

    # Single query
    python main.py "Explain how transformers work and show a minimal PyTorch implementation"

    # Quiet mode (no streaming, just print final answer)
    python main.py --quiet "What are the key differences between TCP and UDP?"
"""

import argparse
import sys

from core.orchestration import MultiAgentSystem
from core.config import DEFAULT_CONFIG


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Agent AI System powered by Claude Opus 4.6"
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="Task to execute (omit for interactive REPL)",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Disable streaming; print only the final answer",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Disable iterative refinement (faster, lower quality)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print usage stats after the answer",
    )
    args = parser.parse_args()

    config = DEFAULT_CONFIG
    if args.no_refine:
        config.max_refinement_rounds = 0

    system = MultiAgentSystem(config=config)
    stream = not args.quiet

    if args.task:
        # Single-shot mode
        result = system.run(args.task, stream=stream, verbose=True)
        if args.quiet:
            print(result.final_answer)
        if args.summary:
            print("\n" + result.summary())
    else:
        # Interactive REPL
        print("Multi-Agent AI System (Claude Opus 4.6)")
        print("Type your question, then press Enter. Type 'quit' to exit.\n")

        while True:
            try:
                task = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if not task:
                continue
            if task.lower() in ("quit", "exit", "q"):
                print("Goodbye.")
                break

            result = system.run(task, stream=stream, verbose=True)

            if not stream:
                print(f"\n{result.final_answer}\n")
            if args.summary:
                print(result.summary())


if __name__ == "__main__":
    main()
