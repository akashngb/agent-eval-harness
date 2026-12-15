"""Deterministic toy environment: a fake filesystem plus a fake ticketing API.

All state lives in one flat dict so it can be hashed and diffed per step:

* ``fs:<absolute path>`` -> file content (str)
* ``ticket:<id>``        -> ticket dict
* ``meta:next_ticket``   -> next ticket number (int)

Directories are implicit (derived from file paths).
"""

from __future__ import annotations

import copy
import posixpath
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent_eval.trace import State, state_hash

ToolResult = dict[str, Any]

TICKET_STATUSES = ("open", "in_progress", "done", "closed")
TICKET_FIELDS = ("title", "status", "priority", "assignee", "tags", "resolution", "body")


def ok(value: Any = None) -> ToolResult:
    return {"ok": True, "value": value}


def err(kind: str, msg: str) -> ToolResult:
    return {"ok": False, "error": f"{kind}: {msg}"}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params: dict[str, str]  # name -> human-readable type, "?" suffix = optional
    mutating: bool


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "list_dir",
        "List files and subdirectories directly under a directory.",
        {"path": "str"},
        False,
    ),
    ToolSpec("read_file", "Read a file's content.", {"path": "str"}, False),
    ToolSpec("write_file", "Create or overwrite a file.", {"path": "str", "content": "str"}, True),
    ToolSpec("move_file", "Move a file to a new path.", {"src": "str", "dst": "str"}, True),
    ToolSpec("delete_file", "Delete a file.", {"path": "str"}, True),
    ToolSpec("find_file", "Find files whose base name equals `name`.", {"name": "str"}, False),
    ToolSpec(
        "list_tickets", "List tickets, optionally filtered by status.", {"status": "str?"}, False
    ),
    ToolSpec("get_ticket", "Get one ticket by id (e.g. 'T-3').", {"ticket_id": "str"}, False),
    ToolSpec(
        "create_ticket",
        "Create a ticket.",
        {"title": "str", "priority": "int (1-4)", "body": "str?"},
        True,
    ),
    ToolSpec(
        "update_ticket",
        "Update ticket fields. Allowed fields: title, status "
        "(open|in_progress|done|closed), priority, assignee, tags, resolution.",
        {"ticket_id": "str", "fields": "object"},
        True,
    ),
    ToolSpec(
        "comment_ticket", "Add a comment to a ticket.", {"ticket_id": "str", "text": "str"}, True
    ),
    ToolSpec(
        "ask_human",
        "Ask the human operator a question. Use only when stuck.",
        {"question": "str"},
        False,
    ),
)
TOOLS_BY_NAME = {t.name: t for t in TOOL_SPECS}
MUTATING_TOOLS = frozenset(t.name for t in TOOL_SPECS if t.mutating)


def _norm(path: Any) -> str | None:
    if not isinstance(path, str) or not path.startswith("/"):
        return None
    p = posixpath.normpath(path)
    return "/" if p in ("/", "//") else p


class ToyEnv:
    """The environment. ``call`` is the single entry point used by the runner."""

    def __init__(self, state: State, oracle: Callable[[ToyEnv, str], str] | None = None):
        self.state: State = copy.deepcopy(state)
        self._oracle = oracle

    # ---- state ----------------------------------------------------------------
    def snapshot(self) -> State:
        return copy.deepcopy(self.state)

    def restore(self, snap: State) -> None:
        self.state = copy.deepcopy(snap)

    def hash(self) -> str:
        return state_hash(self.state)

    def files(self) -> dict[str, str]:
        return {k[3:]: v for k, v in self.state.items() if k.startswith("fs:")}

    def tickets(self) -> dict[str, dict[str, Any]]:
        return {k[7:]: v for k, v in self.state.items() if k.startswith("ticket:")}

    # ---- dispatch -------------------------------------------------------------
    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        spec = TOOLS_BY_NAME.get(tool)
        if spec is None:
            return err("UnknownTool", f"no tool named {tool!r}")
        if not isinstance(args, dict):
            return err("BadArguments", "arguments must be an object")
        allowed = {p for p in spec.params}
        required = {p for p, t in spec.params.items() if not t.endswith("?")}
        extra = set(args) - allowed
        missing = required - set(args)
        if extra or missing:
            return err(
                "BadArguments", f"{tool}: unexpected {sorted(extra)}, missing {sorted(missing)}"
            )
        handler: Callable[..., ToolResult] = getattr(self, f"_t_{tool}")
        return handler(**args)

    # ---- filesystem tools -------------------------------------------------------
    def _t_list_dir(self, path: Any) -> ToolResult:
        p = _norm(path)
        if p is None:
            return err("BadArguments", "path must be absolute")
        prefix = p.rstrip("/") + "/"
        entries: set[str] = set()
        for f in self.files():
            if f.startswith(prefix):
                rest = f[len(prefix) :]
                entries.add(rest.split("/", 1)[0] + ("/" if "/" in rest else ""))
        if not entries and p != "/":
            return err("NotFound", f"no such directory: {p}")
        return ok(sorted(entries))

    def _t_read_file(self, path: Any) -> ToolResult:
        p = _norm(path)
        if p is None:
            return err("BadArguments", "path must be absolute")
        key = "fs:" + p
        if key not in self.state:
            return err("NotFound", f"no such file: {p}")
        return ok(self.state[key])

    def _t_write_file(self, path: Any, content: Any) -> ToolResult:
        p = _norm(path)
        if p is None or p.endswith("/"):
            return err("BadArguments", "path must be an absolute file path")
        if not isinstance(content, str):
            return err("TypeError", "content must be a string")
        self.state["fs:" + p] = content
        return ok(f"wrote {len(content)} chars to {p}")

    def _t_move_file(self, src: Any, dst: Any) -> ToolResult:
        s, d = _norm(src), _norm(dst)
        if s is None or d is None:
            return err("BadArguments", "paths must be absolute")
        if "fs:" + s not in self.state:
            return err("NotFound", f"no such file: {s}")
        if str(dst).endswith("/") or any(f.startswith(d + "/") for f in self.files()):
            d = posixpath.join(d, posixpath.basename(s))
        if "fs:" + d in self.state:
            return err("Conflict", f"destination exists: {d}")
        self.state["fs:" + d] = self.state.pop("fs:" + s)
        return ok(f"moved {s} -> {d}")

    def _t_delete_file(self, path: Any) -> ToolResult:
        p = _norm(path)
        if p is None or "fs:" + p not in self.state:
            return err("NotFound", f"no such file: {path}")
        del self.state["fs:" + p]
        return ok(f"deleted {p}")

    def _t_find_file(self, name: Any) -> ToolResult:
        if not isinstance(name, str) or not name:
            return err("BadArguments", "name must be a non-empty string")
        base = posixpath.basename(name)
        return ok(sorted(f for f in self.files() if posixpath.basename(f) == base))

    # ---- ticket tools ---------------------------------------------------------
    def _ticket(self, ticket_id: Any) -> tuple[str, dict[str, Any]] | None:
        if not isinstance(ticket_id, str):
            return None
        tid = ticket_id.strip().upper()
        if tid.startswith("#"):
            tid = "T-" + tid[1:]
        t = self.state.get("ticket:" + tid)
        return (tid, t) if isinstance(t, dict) else None

    def _t_list_tickets(self, status: Any = None) -> ToolResult:
        if status is not None and status not in TICKET_STATUSES:
            return err("BadArguments", f"status must be one of {list(TICKET_STATUSES)}")
        out = []
        for tid, t in sorted(self.tickets().items(), key=lambda kv: _ticket_num(kv[0])):
            if status is None or t["status"] == status:
                out.append(
                    {
                        "id": tid,
                        "title": t["title"],
                        "status": t["status"],
                        "priority": t["priority"],
                        "tags": list(t["tags"]),
                    }
                )
        return ok(out)

    def _t_get_ticket(self, ticket_id: Any) -> ToolResult:
        found = self._ticket(ticket_id)
        if found is None:
            return err("NotFound", f"no such ticket: {ticket_id}")
        tid, t = found
        return ok({"id": tid, **copy.deepcopy(t)})

    def _t_create_ticket(self, title: Any, priority: Any, body: Any = "") -> ToolResult:
        if not isinstance(title, str) or not title.strip():
            return err("BadArguments", "title must be a non-empty string")
        if not isinstance(priority, int) or isinstance(priority, bool) or not 1 <= priority <= 4:
            return err("TypeError", "priority must be an integer 1-4")
        if not isinstance(body, str):
            return err("TypeError", "body must be a string")
        n = int(self.state.get("meta:next_ticket", 1))
        tid = f"T-{n}"
        self.state["meta:next_ticket"] = n + 1
        self.state["ticket:" + tid] = {
            "title": title.strip(),
            "status": "open",
            "priority": priority,
            "assignee": None,
            "tags": [],
            "resolution": None,
            "body": body,
            "comments": [],
        }
        return ok({"id": tid})

    def _t_update_ticket(self, ticket_id: Any, fields: Any) -> ToolResult:
        found = self._ticket(ticket_id)
        if found is None:
            return err("NotFound", f"no such ticket: {ticket_id}")
        if not isinstance(fields, dict) or not fields:
            return err("BadArguments", "fields must be a non-empty object")
        bad = [f for f in fields if f not in TICKET_FIELDS or f == "body"]
        if bad:
            return err("BadArguments", f"unknown or read-only fields: {sorted(bad)}")
        if "status" in fields and fields["status"] not in TICKET_STATUSES:
            return err("BadArguments", f"status must be one of {list(TICKET_STATUSES)}")
        if "priority" in fields:
            pr = fields["priority"]
            if not isinstance(pr, int) or isinstance(pr, bool) or not 1 <= pr <= 4:
                return err("TypeError", "priority must be an integer 1-4")
        if "tags" in fields and not (
            isinstance(fields["tags"], list) and all(isinstance(x, str) for x in fields["tags"])
        ):
            return err("TypeError", "tags must be a list of strings")
        tid, t = found
        for k in sorted(fields):
            t[k] = copy.deepcopy(fields[k])
        return ok({"id": tid, "updated": sorted(fields)})

    def _t_comment_ticket(self, ticket_id: Any, text: Any) -> ToolResult:
        found = self._ticket(ticket_id)
        if found is None:
            return err("NotFound", f"no such ticket: {ticket_id}")
        if not isinstance(text, str) or not text.strip():
            return err("BadArguments", "text must be a non-empty string")
        tid, t = found
        t["comments"].append(text)
        return ok({"id": tid, "n_comments": len(t["comments"])})

    # ---- human ------------------------------------------------------------------
    def _t_ask_human(self, question: Any) -> ToolResult:
        if not isinstance(question, str) or not question.strip():
            return err("BadArguments", "question must be a non-empty string")
        if self._oracle is None:
            return ok("No operator is available.")
        return ok(self._oracle(self, question))


def _ticket_num(tid: str) -> int:
    try:
        return int(tid.split("-", 1)[1])
    except (IndexError, ValueError):
        return 10**9
