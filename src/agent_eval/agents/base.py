"""Agent protocol: the runner asks for one action at a time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from agent_eval.env import ToolResult, ToolSpec


@dataclass(frozen=True)
class CallTool:
    tool: str
    args: dict[str, Any]
    text: str | None = None  # raw model output that produced this action, if any


@dataclass(frozen=True)
class Finish:
    report: str
    text: str | None = None


@dataclass(frozen=True)
class Invalid:
    """The agent produced output the harness could not parse into an action."""

    text: str
    error: str


Action = CallTool | Finish | Invalid


@dataclass(frozen=True)
class Observation:
    tool: str | None
    result: ToolResult
    note: str | None = None  # harness feedback (e.g. a parse error)
    extra: dict[str, Any] = field(default_factory=dict)


class Agent(Protocol):
    name: str

    def reset(self, instruction: str, tools: list[ToolSpec], seed: int) -> None: ...

    def act(self, observation: Observation | None) -> Action: ...

    def config(self) -> dict[str, Any]: ...
