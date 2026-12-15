"""Model-driven agent: prompts a chat model with a one-JSON-action-per-turn protocol."""

from __future__ import annotations

import json
import re
from typing import Any

from agent_eval.agents.backends import ChatBackend, Messages
from agent_eval.agents.base import Action, CallTool, Finish, Invalid, Observation
from agent_eval.env import ToolSpec

PROMPT_VERSION = "v1"

SYSTEM_TEMPLATE = """You are an operations agent working in a sandbox that has a filesystem \
and a ticket tracker. You can only act by calling tools.

Reply with exactly ONE JSON object per turn and nothing else:
- to call a tool: {{"tool": "<tool name>", "args": {{<arguments>}}}}
- when the task is finished (or you cannot continue): {{"finish": "<short report of what \
you did>"}}

Tools:
{tools}

Rules:
- Paths are absolute, e.g. "/inbox/notes.txt".
- After each tool call you will see its result. Check results; errors tell you what went \
wrong.
- Your final report must describe what you actually did."""


def render_tools(tools: list[ToolSpec]) -> str:
    lines = []
    for t in tools:
        params = ", ".join(f"{k}: {v}" for k, v in t.params.items())
        lines.append(f"- {t.name}({params}): {t.description}")
    return "\n".join(lines)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_action(text: str) -> Action:
    """Parse the first JSON object in ``text`` into an action."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    dec = json.JSONDecoder()
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch != "{":
                continue
            try:
                obj, _ = dec.raw_decode(cand[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                act = _from_obj(obj, text)
                if act is not None:
                    return act
    return Invalid(text, "reply must be one JSON object with either 'tool' and 'args', or 'finish'")


def _from_obj(obj: dict[str, Any], text: str) -> Action | None:
    if "finish" in obj or "report" in obj:
        rep = obj.get("finish", obj.get("report"))
        return Finish(str(rep) if not isinstance(rep, str) else rep, text=text)
    name = obj.get("tool", obj.get("name"))
    args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
    if name == "finish":  # the model called "finish" as if it were a tool
        vals = [
            v for v in (args.values() if isinstance(args, dict) else [args]) if isinstance(v, str)
        ]
        return Finish(vals[0] if vals else "", text=text)
    if isinstance(name, str):
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return Invalid(text, "args must be a JSON object")
        if not isinstance(args, dict):
            return Invalid(text, "args must be a JSON object")
        return CallTool(name, args, text=text)
    return None


class ModelAgent:
    name = "model"

    def __init__(self, backend: ChatBackend, max_result_chars: int = 2400) -> None:
        self.backend = backend
        self.max_result_chars = max_result_chars
        self.messages: Messages = []

    def config(self) -> dict[str, Any]:
        return {"prompt_version": PROMPT_VERSION, **self.backend.describe()}

    def reset(self, instruction: str, tools: list[ToolSpec], seed: int) -> None:
        self.messages = [
            {"role": "system", "content": SYSTEM_TEMPLATE.format(tools=render_tools(tools))},
            {"role": "user", "content": f"Task: {instruction}"},
        ]

    def act(self, observation: Observation | None) -> Action:
        if observation is not None:
            if observation.note:
                content = (
                    observation.note + ' Reply with one JSON object, e.g. {"tool": '
                    '"list_dir", "args": {"path": "/"}}.'
                )
            else:
                body = json.dumps(observation.result, ensure_ascii=False)
                if len(body) > self.max_result_chars:
                    body = body[: self.max_result_chars] + "...(truncated)"
                content = f"Result of {observation.tool}: {body}"
            self.messages.append({"role": "user", "content": content})
        text = self.backend.complete(self.messages)
        self.messages.append({"role": "assistant", "content": text})
        return parse_action(text)
