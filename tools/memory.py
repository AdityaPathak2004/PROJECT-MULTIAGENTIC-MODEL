"""
Shared in-process memory store.

Agents can read/write named facts so that context flows between them
without re-sending long text in every prompt.

Usage
-----
    memory = SharedMemory()
    memory.store("researcher_findings", "...")
    facts = memory.get("researcher_findings")
    summary = memory.context_string()   # inject into any prompt
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


class SharedMemory:
    """
    Simple key-value memory shared across all agents in a session.

    All entries are timestamped so agents can reason about recency.
    """

    def __init__(self) -> None:
        self._store: dict[str, dict] = {}

    def store(self, key: str, value: Any, agent: str = "") -> None:
        """Store *value* under *key*, tagging the writing *agent*."""
        self._store[key] = {
            "value": value,
            "agent": agent,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a stored value by *key*."""
        entry = self._store.get(key)
        return entry["value"] if entry else default

    def keys(self) -> list[str]:
        return list(self._store.keys())

    def clear(self) -> None:
        self._store.clear()

    def context_string(self, max_chars: int = 4000) -> str:
        """
        Return all stored facts as a compact string suitable for
        injection into an agent's context window.
        """
        if not self._store:
            return ""

        lines = ["[Shared Memory]"]
        total = 0
        for key, entry in self._store.items():
            snippet = str(entry["value"])[:500]
            line = f"• {key} [{entry['agent']}]: {snippet}"
            if total + len(line) > max_chars:
                lines.append("  ... (truncated)")
                break
            lines.append(line)
            total += len(line)

        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"SharedMemory(keys={self.keys()})"
