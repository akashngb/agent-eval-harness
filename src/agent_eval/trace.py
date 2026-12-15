"""Trace schema v1: records, JSONL I/O, canonical state hashing and validation.

A trace is self-contained: it carries the initial and final environment state,
so every scorer can run from the file alone.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = "1.0"

JSON = Any
State = dict[str, JSON]


def canonical_json(obj: JSON) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8 preserved."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def state_hash(state: Mapping[str, JSON]) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(dict(state)).encode("utf-8")).hexdigest()


def state_diff(before: Mapping[str, JSON], after: Mapping[str, JSON]) -> list[str]:
    """Sorted keys whose value was added, removed or changed."""
    keys = set(before) | set(after)
    return sorted(k for k in keys if before.get(k, _MISSING) != after.get(k, _MISSING))


class _Missing:
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Missing)

    def __hash__(self) -> int:
        return 0


_MISSING = _Missing()

Role = Literal["system", "user", "agent", "harness"]


@dataclass(frozen=True)
class Header:
    run_id: str
    task: dict[str, JSON]
    agent: dict[str, JSON]
    perturbations: list[dict[str, JSON]]
    initial_state: State
    initial_state_hash: str
    schema_version: str = SCHEMA_VERSION
    type: Literal["header"] = "header"


@dataclass(frozen=True)
class Message:
    step: int
    role: Role
    content: str
    type: Literal["message"] = "message"


@dataclass(frozen=True)
class ToolCallRecord:
    step: int
    tool: str
    args: dict[str, JSON]
    result: dict[str, JSON]
    state_before: str
    state_after: str
    changed: list[str]
    type: Literal["tool_call"] = "tool_call"

    @property
    def ok(self) -> bool:
        return bool(self.result.get("ok"))

    @property
    def effective(self) -> bool:
        return self.state_before != self.state_after


@dataclass(frozen=True)
class Intervention:
    step: int
    kind: Literal["help_request", "budget_exhausted"]
    detail: str
    type: Literal["intervention"] = "intervention"


@dataclass(frozen=True)
class Final:
    step: int
    status: Literal["finished", "aborted"]
    report: str
    type: Literal["final"] = "final"


@dataclass(frozen=True)
class End:
    final_state: State
    final_state_hash: str
    n_steps: int
    type: Literal["end"] = "end"


Record = Header | Message | ToolCallRecord | Intervention | Final | End
StepRecord = Message | ToolCallRecord | Intervention | Final

_TYPES: dict[str, type[Any]] = {
    "header": Header,
    "message": Message,
    "tool_call": ToolCallRecord,
    "intervention": Intervention,
    "final": Final,
    "end": End,
}


def record_to_dict(rec: Record) -> dict[str, JSON]:
    return {k: getattr(rec, k) for k in rec.__dataclass_fields__}


def record_from_dict(d: Mapping[str, JSON]) -> Record:
    t = d.get("type")
    if t not in _TYPES:
        raise TraceError(f"unknown record type: {t!r}")
    cls = _TYPES[t]
    fields = set(cls.__dataclass_fields__)
    unknown = set(d) - fields
    missing = {f for f in fields if f not in d and f not in ("type", "schema_version")}
    if unknown or missing:
        raise TraceError(f"{t}: unknown fields {sorted(unknown)}, missing {sorted(missing)}")
    rec: Record = cls(**d)
    return rec


class TraceError(ValueError):
    pass


@dataclass
class Trace:
    header: Header
    steps: list[StepRecord] = field(default_factory=list)
    end: End | None = None

    # ---- convenience views -------------------------------------------------
    @property
    def tool_calls(self) -> list[ToolCallRecord]:
        return [r for r in self.steps if isinstance(r, ToolCallRecord)]

    @property
    def interventions(self) -> list[Intervention]:
        return [r for r in self.steps if isinstance(r, Intervention)]

    @property
    def messages(self) -> list[Message]:
        return [r for r in self.steps if isinstance(r, Message)]

    @property
    def final(self) -> Final | None:
        for r in self.steps:
            if isinstance(r, Final):
                return r
        return None

    @property
    def final_state(self) -> State:
        if self.end is None:
            raise TraceError("trace has no end record")
        return self.end.final_state

    def records(self) -> list[Record]:
        out: list[Record] = [self.header, *self.steps]
        if self.end is not None:
            out.append(self.end)
        return out

    # ---- I/O -----------------------------------------------------------------
    def to_jsonl(self) -> str:
        return "".join(canonical_json(record_to_dict(r)) + "\n" for r in self.records())

    def write(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.to_jsonl(), encoding="utf-8")

    @classmethod
    def from_records(cls, records: Iterable[Record]) -> Trace:
        recs = list(records)
        if not recs or not isinstance(recs[0], Header):
            raise TraceError("first record must be a header")
        header = recs[0]
        if header.schema_version != SCHEMA_VERSION:
            raise TraceError(f"unsupported schema_version {header.schema_version!r}")
        end: End | None = None
        steps: list[StepRecord] = []
        for i, r in enumerate(recs[1:], start=1):
            if isinstance(r, Header):
                raise TraceError("more than one header")
            if isinstance(r, End):
                if i != len(recs) - 1:
                    raise TraceError("end record must be last")
                end = r
            else:
                steps.append(r)
        return cls(header=header, steps=steps, end=end)

    @classmethod
    def from_jsonl(cls, text: str) -> Trace:
        recs = []
        for n, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                recs.append(record_from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError) as e:
                raise TraceError(f"line {n}: {e}") from e
        return cls.from_records(recs)

    @classmethod
    def read(cls, path: str | Path) -> Trace:
        return cls.from_jsonl(Path(path).read_text(encoding="utf-8"))


def validate_trace(trace: Trace) -> None:
    """Raise TraceError if any schema invariant (DESIGN.md §3.1) is violated."""
    h = trace.header
    if state_hash(h.initial_state) != h.initial_state_hash:
        raise TraceError("initial_state_hash does not match initial_state")
    if trace.end is None:
        raise TraceError("missing end record")
    if state_hash(trace.end.final_state) != trace.end.final_state_hash:
        raise TraceError("final_state_hash does not match final_state")

    finals = [r for r in trace.steps if isinstance(r, Final)]
    if len(finals) > 1:
        raise TraceError("more than one final record")
    if finals and trace.steps[-1] is not finals[0]:
        raise TraceError("final record must be the last step record")

    for expected, r in enumerate(trace.steps):
        if r.step != expected:
            raise TraceError(f"step index {r.step} at position {expected}; must be monotonic +1")
    if trace.end.n_steps != len(trace.steps):
        raise TraceError("end.n_steps does not match number of step records")

    cur = h.initial_state_hash
    for c in trace.tool_calls:
        if c.state_before != cur:
            raise TraceError(f"step {c.step}: state_before does not chain from previous state")
        if (c.state_before == c.state_after) != (c.changed == []):
            raise TraceError(f"step {c.step}: changed keys inconsistent with state hashes")
        if c.changed != sorted(set(c.changed)):
            raise TraceError(f"step {c.step}: changed keys must be sorted and unique")
        if not isinstance(c.result.get("ok"), bool):
            raise TraceError(f"step {c.step}: result.ok must be a bool")
        cur = c.state_after
    if cur != trace.end.final_state_hash:
        raise TraceError("final_state_hash does not chain from last tool call")
