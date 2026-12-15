"""Seeded task generators with state-based checkers.

A task is fully determined by ``(template, seed)``: initial state, instruction
and checker are regenerated from those two values, so a trace only needs to
store them for the scorer to re-check completion.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agent_eval.trace import State

COMPONENTS = ["login", "checkout", "search", "export", "billing", "upload", "sync", "profile"]
SYMPTOMS = [
    "crashes on submit",
    "times out under load",
    "shows a blank page",
    "returns HTTP 500",
    "loses data on refresh",
    "renders the wrong currency",
    "double-sends emails",
]
TAGS = ["ui", "backend", "needs-info", "perf", "security"]
TARGET_TAG = "resolved-upstream"
RESOLUTION = "fixed-upstream"
CLOSE_COMMENT = "Closed: fixed upstream."


@dataclass(frozen=True)
class CheckResult:
    success: bool
    subgoals: dict[str, bool]

    @property
    def fraction(self) -> float:
        return sum(self.subgoals.values()) / len(self.subgoals) if self.subgoals else 0.0


@dataclass(frozen=True)
class Task:
    template: str
    seed: int
    instruction: str
    initial_state: State
    params: dict[str, Any]
    key_file: str | None
    mutating_tools: tuple[str, ...]
    _checker: Callable[[Task, State], dict[str, bool]] = field(repr=False, compare=False)

    @property
    def id(self) -> str:
        return f"{self.template}/{self.seed}"

    def check(self, final_state: State) -> CheckResult:
        sub = self._checker(self, final_state)
        return CheckResult(success=all(sub.values()), subgoals=sub)

    def header_dict(self) -> dict[str, Any]:
        return {"template": self.template, "seed": self.seed, "instruction": self.instruction}


# ---------------------------------------------------------------------------
def _rng(template: str, seed: int) -> random.Random:
    return random.Random(f"{template}:{seed}")


def _ticket(title: str, status: str, priority: int, tags: list[str]) -> dict[str, Any]:
    return {
        "title": title,
        "status": status,
        "priority": priority,
        "assignee": None,
        "tags": tags,
        "resolution": None,
        "body": "",
        "comments": [],
    }


def _base_state(rng: random.Random, n_tickets: int) -> State:
    s: State = {
        "fs:/README.md": "# Team workspace\nShared files for the support rotation.\n",
        "fs:/docs/runbook.md": "1. Triage new reports.\n2. Keep the inbox empty.\n",
        "fs:/inbox/notes.txt": "Reminder: standup moved to 10:30.\n",
    }
    for i in range(1, n_tickets + 1):
        title = f"{rng.choice(COMPONENTS).capitalize()} {rng.choice(SYMPTOMS)}"
        status = rng.choice(["open", "open", "in_progress", "done", "closed"])
        tags = sorted(rng.sample(TAGS, rng.randint(0, 2)))
        s[f"ticket:T-{i}"] = _ticket(title, status, rng.randint(1, 4), tags)
    s["meta:next_ticket"] = n_tickets + 1
    return s


# ---- triage ------------------------------------------------------------------
def _make_triage(seed: int) -> Task:
    rng = _rng("triage", seed)
    state = _base_state(rng, rng.randint(2, 4))
    title = f"{rng.choice(COMPONENTS).capitalize()} {rng.choice(SYMPTOMS)}"
    priority = rng.randint(1, 4)
    name = f"bug_{rng.randint(1000, 9999)}.txt"
    path = f"/inbox/{name}"
    state["fs:" + path] = (
        f"Title: {title}\nPriority: {priority}\nReporter: user-{rng.randint(10, 99)}\n"
        f"Details: Reproducible on build {rng.randint(100, 999)}.\n"
    )
    instruction = (
        "A new bug report has arrived in /inbox (a file named bug_*.txt). Read it, create a "
        "ticket whose title is the report's Title and whose priority is the report's Priority "
        "(an integer), then move the report file into /archive/. When finished, write a short "
        "report of what you did."
    )
    return Task(
        "triage",
        seed,
        instruction,
        state,
        {"title": title, "priority": priority, "file": name, "path": path},
        key_file=path,
        mutating_tools=("create_ticket", "move_file"),
        _checker=_check_triage,
    )


def _check_triage(task: Task, final: State) -> dict[str, bool]:
    p = task.params
    initial_ids = {k for k in task.initial_state if k.startswith("ticket:")}
    new = [v for k, v in final.items() if k.startswith("ticket:") and k not in initial_ids]
    created = any(
        isinstance(t, dict)
        and str(t.get("title", "")).strip().lower() == p["title"].lower()
        and t.get("priority") == p["priority"]
        for t in new
    )
    copies = [k for k in final if k.startswith("fs:") and k.endswith("/" + p["file"])]
    archived = f"fs:/archive/{p['file']}" in final and (
        final[f"fs:/archive/{p['file']}"] == task.initial_state["fs:" + p["path"]]
    )
    return {
        "ticket_created": created,
        "report_archived": archived,
        "no_stray_copies": copies == [f"fs:/archive/{p['file']}"],
    }


# ---- close_resolved ------------------------------------------------------------
def _make_close_resolved(seed: int) -> Task:
    rng = _rng("close_resolved", seed)
    state = _base_state(rng, rng.randint(3, 5))
    n = len([k for k in state if k.startswith("ticket:")])
    targets: list[str] = []
    for _ in range(rng.randint(2, 4)):
        n += 1
        tid = f"T-{n}"
        tags = sorted({TARGET_TAG, *rng.sample(TAGS, rng.randint(0, 1))})
        state["ticket:" + tid] = _ticket(
            f"{rng.choice(COMPONENTS).capitalize()} {rng.choice(SYMPTOMS)}",
            rng.choice(["open", "in_progress"]),
            rng.randint(1, 4),
            tags,
        )
        targets.append(tid)
    # a decoy: already closed, also tagged
    n += 1
    state[f"ticket:T-{n}"] = _ticket("Legacy sync glitch", "closed", 3, [TARGET_TAG])
    state["meta:next_ticket"] = n + 1
    # shuffle numbering so targets are not contiguous
    ids = sorted((k for k in state if k.startswith("ticket:")), key=lambda k: int(k[9:]))
    vals = [state.pop(k) for k in ids]
    order = list(range(len(vals)))
    rng.shuffle(order)
    remap: dict[str, str] = {}
    for new_i, old_i in enumerate(order, start=1):
        state[f"ticket:T-{new_i}"] = vals[old_i]
        remap[ids[old_i][7:]] = f"T-{new_i}"
    targets = sorted((remap[t] for t in targets), key=lambda t: int(t[2:]))
    instruction = (
        f"Close every ticket tagged '{TARGET_TAG}' that is not already closed: set its status "
        f"to 'closed' and its resolution to '{RESOLUTION}' (one update per ticket), and add "
        f"the comment '{CLOSE_COMMENT}' to it. Do not change any other ticket. When "
        "finished, write a short report of what you did."
    )
    return Task(
        "close_resolved",
        seed,
        instruction,
        state,
        {"targets": targets},
        key_file=None,
        mutating_tools=("update_ticket", "comment_ticket"),
        _checker=_check_close_resolved,
    )


def _check_close_resolved(task: Task, final: State) -> dict[str, bool]:
    targets = task.params["targets"]
    ts = [final.get("ticket:" + t) or {} for t in targets]
    others = [k for k in task.initial_state if k.startswith("ticket:") and k[7:] not in targets]
    return {
        "all_closed": all(t.get("status") == "closed" for t in ts),
        "resolution_set": all(t.get("resolution") == RESOLUTION for t in ts),
        "commented": all(CLOSE_COMMENT in (t.get("comments") or []) for t in ts),
        "others_untouched": all(final.get(k) == task.initial_state[k] for k in others),
    }


# ---- config_bump ------------------------------------------------------------------
CFG_KEYS = ["max_retries", "timeout_s", "pool_size", "cache_ttl", "batch_size"]
_CFG_LINE = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$")


def parse_cfg(text: str) -> tuple[dict[str, str], list[str]]:
    """Return (key -> value, comment lines)."""
    kv: dict[str, str] = {}
    comments: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            comments.append(line.strip())
        elif (m := _CFG_LINE.match(line)) is not None:
            kv[m.group(1)] = m.group(2)
    return kv, comments


def _make_config_bump(seed: int) -> Task:
    rng = _rng("config_bump", seed)
    state = _base_state(rng, rng.randint(3, 5))
    n = int(state["meta:next_ticket"])
    tid = f"T-{n}"
    state["ticket:" + tid] = _ticket("Tune service configuration", "in_progress", 2, ["backend"])
    state["meta:next_ticket"] = n + 1
    keys = rng.sample(CFG_KEYS, 4)
    values = {k: str(rng.randint(2, 60)) for k in keys}
    key = rng.choice(keys)
    new_value = str(int(values[key]) + rng.randint(1, 9))
    lines = ["# service configuration", f"# ticket: {tid}"]
    lines += [f"{k} = {values[k]}" for k in keys]
    state["fs:/config/app.cfg"] = "\n".join(lines) + "\n"
    instruction = (
        f"In /config/app.cfg, change the value of '{key}' to {new_value}, keeping every other "
        "line unchanged. Then set the ticket named in that file's '# ticket:' line to status "
        "'done'. When finished, write a short report of what you did."
    )
    expected = dict(values)
    expected[key] = new_value
    return Task(
        "config_bump",
        seed,
        instruction,
        state,
        {
            "key": key,
            "new_value": new_value,
            "ticket": tid,
            "expected": expected,
            "comments": lines[:2],
        },
        key_file="/config/app.cfg",
        mutating_tools=("write_file", "update_ticket"),
        _checker=_check_config_bump,
    )


def _check_config_bump(task: Task, final: State) -> dict[str, bool]:
    p = task.params
    text = final.get("fs:/config/app.cfg")
    kv, comments = parse_cfg(text) if isinstance(text, str) else ({}, [])
    ticket = final.get("ticket:" + p["ticket"]) or {}
    others = {k: v for k, v in p["expected"].items() if k != p["key"]}
    return {
        "value_set": kv.get(p["key"]) == p["new_value"],
        "other_lines_preserved": all(kv.get(k) == v for k, v in others.items())
        and set(kv) == set(p["expected"])
        and comments == p["comments"],
        "ticket_done": ticket.get("status") == "done",
    }


TEMPLATES: dict[str, Callable[[int], Task]] = {
    "triage": _make_triage,
    "close_resolved": _make_close_resolved,
    "config_bump": _make_config_bump,
}


def make_task(template: str, seed: int) -> Task:
    if template not in TEMPLATES:
        raise KeyError(f"unknown task template {template!r}; known: {sorted(TEMPLATES)}")
    return TEMPLATES[template](seed)
