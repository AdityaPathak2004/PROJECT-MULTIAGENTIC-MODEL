"""
Tool Registry — centralised catalog of all Claude server-side tools.

Agents pull the tool definitions they need from here rather than
hard-coding them inline.
"""

from __future__ import annotations

from typing import Optional


# ── Server-side tool definitions ─────────────────────────────────────────────

WEB_SEARCH = {
    "type": "web_search_20260209",
    "name": "web_search",
}

WEB_FETCH = {
    "type": "web_fetch_20260209",
    "name": "web_fetch",
}

CODE_EXECUTION = {
    "type": "code_execution_20260120",
    "name": "code_execution",
}

MEMORY = {
    "type": "memory_20250818",
    "name": "memory",
}


class ToolRegistry:
    """
    Lookup helper so agents can request tools by name.

    Example
    -------
        registry = ToolRegistry()
        tools = registry.get_tools(["web_search", "web_fetch"])
    """

    _CATALOG: dict[str, dict] = {
        "web_search": WEB_SEARCH,
        "web_fetch": WEB_FETCH,
        "code_execution": CODE_EXECUTION,
        "memory": MEMORY,
    }

    def get_tool(self, name: str) -> Optional[dict]:
        return self._CATALOG.get(name)

    def get_tools(self, names: list[str]) -> list[dict]:
        tools = []
        for name in names:
            tool = self.get_tool(name)
            if tool:
                tools.append(tool)
        return tools

    def all_tools(self) -> list[dict]:
        return list(self._CATALOG.values())

    def available_names(self) -> list[str]:
        return list(self._CATALOG.keys())
