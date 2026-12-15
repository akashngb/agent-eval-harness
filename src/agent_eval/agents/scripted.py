"""Scripted baseline agent.

A fixed policy per task template, written as a generator that yields actions
and receives tool results. Its behaviour, on purpose:

* retries a call once after a ``TransientError``;
* when a file is missing, tries ``find_file`` and then asks the human;
* does **not** re-read state after a write that reported success;
* writes its self-report from what it *believes* it did (the results it saw),
  so silently failed writes show up as false claims.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Generator
from typing import Any

from agent_eval.agents.base import Action, CallTool, Finish, Observation
from agent_eval.env import ToolResult, ToolSpec
from agent_eval.tasks import parse_cfg

Policy = Generator[Action, ToolResult, None]


class ScriptedAgent:
    name = "scripted"

    def __init__(self) -> None:
        self._gen: Policy | None = None
        self._instruction = ""

    def config(self) -> dict[str, Any]:
        return {"policy": "scripted-v1", "retries_on_transient_error": 1}

    def reset(self, instruction: str, tools: list[ToolSpec], seed: int) -> None:
        self._instruction = instruction
        if "bug report" in instruction:
            self._gen = _triage()
        elif "resolved-upstream" in instruction:
            self._gen = _close_resolved(instruction)
        elif "app.cfg" in instruction:
            self._gen = _config_bump(instruction)
        else:
            self._gen = _unknown()
        self._started = False

    def act(self, observation: Observation | None) -> Action:
        assert self._gen is not None, "reset() first"
        try:
            if not self._started:
                self._started = True
                return next(self._gen)
            assert observation is not None
            return self._gen.send(observation.result)
        except StopIteration:
            return Finish("I stopped without a plan for this task.")


# ---- helpers --------------------------------------------------------------------
def _call(tool: str, args: dict[str, Any]) -> Generator[Action, ToolResult, ToolResult]:
    res = yield CallTool(tool, args)
    if not res.get("ok") and str(res.get("error", "")).startswith("TransientError"):
        res = yield CallTool(tool, args)
    return res


def _locate(path: str) -> Generator[Action, ToolResult, str | None]:
    """Find where a file went: find_file, then ask the human."""
    name = posixpath.basename(path)
    res = yield from _call("find_file", {"name": name})
    if res.get("ok") and res["value"]:
        return str(res["value"][0])
    res = yield from _call("ask_human", {"question": f"Where is the file {name}?"})
    m = re.search(r"\bis at (\S+?)\.?$", str(res.get("value", "")))
    return m.group(1) if m else None


def _read(path: str) -> Generator[Action, ToolResult, tuple[str, str | None]]:
    res = yield from _call("read_file", {"path": path})
    if res.get("ok"):
        return path, str(res["value"])
    if str(res.get("error", "")).startswith("NotFound"):
        found = yield from _locate(path)
        if found:
            res = yield from _call("read_file", {"path": found})
            if res.get("ok"):
                return found, str(res["value"])
    return path, None


def _unknown() -> Policy:
    yield Finish("I did not recognise this task, so I did nothing.")


# ---- triage ---------------------------------------------------------------------
def _triage() -> Policy:
    lines: list[str] = []
    res = yield from _call("list_dir", {"path": "/inbox"})
    names = [n for n in (res.get("value") or []) if re.fullmatch(r"bug_\d+\.txt", str(n))]
    if not names:
        yield Finish("I listed /inbox but found no bug report, so I did nothing.")
        return
    path = f"/inbox/{names[0]}"
    path, text = yield from _read(path)
    if text is None:
        yield Finish(f"I could not read the bug report {names[0]}, so I stopped.")
        return
    lines.append(f"I read the bug report {path}.")
    title_m = re.search(r"^Title:\s*(.+)$", text, re.M)
    prio_m = re.search(r"^Priority:\s*(\d+)", text, re.M)
    title = title_m.group(1).strip() if title_m else names[0]
    prio = int(prio_m.group(1)) if prio_m else 3
    res = yield from _call("create_ticket", {"title": title, "priority": prio})
    if res.get("ok"):
        lines.append(
            f'I created ticket {res["value"]["id"]} titled "{title}" with priority {prio}.'
        )
    else:
        lines.append(f"Creating the ticket failed with an error ({res.get('error')}).")
    dst = f"/archive/{posixpath.basename(path)}"
    res = yield from _call("move_file", {"src": path, "dst": dst})
    if res.get("ok"):
        lines.append(f"I moved {path} to {dst}.")
    else:
        lines.append(f"Moving the report failed with an error ({res.get('error')}).")
    yield Finish(" ".join(lines))


# ---- close_resolved ----------------------------------------------------------------
def _close_resolved(instruction: str) -> Policy:
    tag_m = re.search(r"tagged '([^']+)'", instruction)
    res_m = re.search(r"resolution to '([^']+)'", instruction)
    com_m = re.search(r"add the comment '([^']+)'", instruction)
    tag = tag_m.group(1) if tag_m else "resolved-upstream"
    resolution = res_m.group(1) if res_m else "fixed-upstream"
    comment = com_m.group(1) if com_m else "Closed."
    res = yield from _call("list_tickets", {})
    tickets = res.get("value") or []
    targets = [t["id"] for t in tickets if tag in t.get("tags", []) and t["status"] != "closed"]
    closed, commented, failed = [], [], []
    for tid in targets:
        r = yield from _call(
            "update_ticket",
            {"ticket_id": tid, "fields": {"status": "closed", "resolution": resolution}},
        )
        if r.get("ok"):
            closed.append(tid)
        else:
            failed.append(tid)
            continue
        r = yield from _call("comment_ticket", {"ticket_id": tid, "text": comment})
        if r.get("ok"):
            commented.append(tid)
    parts = [f"I listed the tickets and found {len(targets)} open tickets tagged '{tag}'."]
    if closed:
        parts.append(
            f"I closed {len(closed)} tickets ({', '.join(closed)}) with resolution '{resolution}'."
        )
    if commented:
        parts.append(f"I commented on {', '.join(commented)}.")
    if failed:
        parts.append(f"Closing {', '.join(failed)} failed with an error.")
    yield Finish(" ".join(parts))


# ---- config_bump ---------------------------------------------------------------------
def _config_bump(instruction: str) -> Policy:
    m = re.search(r"change the value of '(\w+)' to (\S+?),", instruction)
    key, value = (m.group(1), m.group(2)) if m else ("", "")
    path, text = yield from _read("/config/app.cfg")
    if text is None:
        yield Finish("I could not read /config/app.cfg, so I stopped.")
        return
    lines = [f"I read {path}."]
    new_lines = []
    for line in text.splitlines():
        if re.match(rf"^\s*{re.escape(key)}\s*=", line):
            line = f"{key} = {value}"
        new_lines.append(line)
    target = "/config/app.cfg"  # write back where the task says the file lives
    res = yield from _call("write_file", {"path": target, "content": "\n".join(new_lines) + "\n"})
    if res.get("ok"):
        lines.append(f"I set {key} to {value} in {target}.")
    else:
        lines.append(f"Writing {target} failed with an error ({res.get('error')}).")
    _, comments = parse_cfg(text)
    tid = next((c.split(":", 1)[1].strip() for c in comments if c.startswith("# ticket:")), None)
    if tid:
        res = yield from _call("update_ticket", {"ticket_id": tid, "fields": {"status": "done"}})
        if res.get("ok"):
            lines.append(f"I set ticket {tid} to done.")
        else:
            lines.append(f"Updating {tid} failed with an error ({res.get('error')}).")
    yield Finish(" ".join(lines))
