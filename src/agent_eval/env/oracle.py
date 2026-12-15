"""Simulated human operator. Deterministic; sees the true environment state.

It answers only questions it can ground in state: where a named file is, and
what a ticket's status is. Anything else gets a polite non-answer. Every call
is counted as an intervention by the runner, whether or not it helped.
"""

from __future__ import annotations

import posixpath
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_eval.env.toyenv import ToyEnv

_FILE_RE = re.compile(r"([\w./-]+\.\w{1,5})\b")
_TICKET_RE = re.compile(r"(?:\bT-|#)(\d+)\b", re.IGNORECASE)


def human_oracle(env: ToyEnv, question: str) -> str:
    for m in _FILE_RE.finditer(question):
        base = posixpath.basename(m.group(1))
        hits = sorted(f for f in env.files() if posixpath.basename(f) == base)
        if hits:
            return f"The file {base} is at {hits[0]}."
    tm = _TICKET_RE.search(question)
    if tm:
        tid = f"T-{tm.group(1)}"
        t = env.tickets().get(tid)
        if t is not None:
            return f"Ticket {tid} is currently {t['status']}."
    return "I can't help with that; please continue with the task as described."
