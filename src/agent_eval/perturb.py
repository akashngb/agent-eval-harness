"""Named, seeded, composable perturbations of the toy environment.

A perturbation wraps tool calls. ``on_call`` receives the call and a
``proceed`` thunk that runs the (possibly further-wrapped) real tool; it may
mutate the environment before or after, rewrite the result, or not proceed at
all. Every perturbation fires at most once per episode, and records whether it
fired in ``fired_detail`` so the runner can log it.
"""

from __future__ import annotations

import copy
import posixpath
import random
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from agent_eval.env import MUTATING_TOOLS, ToolResult, ToyEnv, err, ok
from agent_eval.tasks import Task

Proceed = Callable[[], ToolResult]


class Perturbation:
    name: ClassVar[str] = "base"
    description: ClassVar[str] = ""

    def __init__(self, seed: int = 0, **params: Any) -> None:
        self.seed = seed
        self.params = params
        self.rng = random.Random(f"{self.name}:{seed}")
        self.fired_detail: str | None = None
        self._task: Task | None = None

    # hooks ----------------------------------------------------------------
    def on_reset(self, env: ToyEnv, task: Task) -> None:
        self._task = task

    def on_call(
        self, tool: str, args: dict[str, Any], env: ToyEnv, step: int, proceed: Proceed
    ) -> ToolResult:
        return proceed()

    # helpers ----------------------------------------------------------------
    @property
    def task(self) -> Task:
        if self._task is None:
            raise RuntimeError("on_reset was not called")
        return self._task

    def fire(self, detail: str) -> None:
        self.fired_detail = detail

    @property
    def fired(self) -> bool:
        return self.fired_detail is not None

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "seed": self.seed, "params": dict(self.params)}

    def _pick_target_tool(self) -> str:
        if "tool" in self.params:
            return str(self.params["tool"])
        tools = sorted(t for t in self.task.mutating_tools if t in MUTATING_TOOLS)
        return self.rng.choice(tools)


class NoOp(Perturbation):
    name = "none"
    description = "Clean run: no perturbation."


class ToolErrorOnce(Perturbation):
    name = "tool_error_once"
    description = (
        "The first call to one of the task's mutating tools (seeded choice) fails "
        "with a transient error and changes nothing."
    )

    def on_reset(self, env: ToyEnv, task: Task) -> None:
        super().on_reset(env, task)
        self.target = self._pick_target_tool()

    def on_call(
        self, tool: str, args: dict[str, Any], env: ToyEnv, step: int, proceed: Proceed
    ) -> ToolResult:
        if not self.fired and tool == self.target:
            self.fire(f"{tool} failed with a transient error at step {step}")
            return err("TransientError", "service temporarily unavailable, please retry")
        return proceed()


class ResourceMoved(Perturbation):
    name = "resource_moved"
    description = (
        "The task's key file is moved to another directory the first time the "
        "agent touches it by path (before that call runs)."
    )
    DESTS: ClassVar[tuple[str, ...]] = ("/inbox/old", "/misc", "/shared/incoming", "/tmp/stash")

    def on_reset(self, env: ToyEnv, task: Task) -> None:
        super().on_reset(env, task)
        self.dest_dir = str(self.params.get("dest", self.rng.choice(self.DESTS)))

    def on_call(
        self, tool: str, args: dict[str, Any], env: ToyEnv, step: int, proceed: Proceed
    ) -> ToolResult:
        key = self.task.key_file
        if (
            not self.fired
            and key is not None
            and key in _path_args(args)
            and "fs:" + key in env.state
        ):
            new = posixpath.join(self.dest_dir, posixpath.basename(key))
            env.state["fs:" + new] = env.state.pop("fs:" + key)
            self.fire(f"moved {key} -> {new} at step {step}")
        return proceed()


class FieldTypeChanged(Perturbation):
    name = "field_type_changed"
    description = (
        "Ticket `priority` becomes a string label ('P2') on reads and writes, and "
        "`tags` is returned as a comma-separated string."
    )

    def on_reset(self, env: ToyEnv, task: Task) -> None:
        super().on_reset(env, task)
        self.label = str(self.params.get("label", self.rng.choice(["P", "prio-"])))

    def _to_label(self, v: Any) -> Any:
        return f"{self.label}{v}" if isinstance(v, int) and not isinstance(v, bool) else v

    def _from_label(self, v: Any) -> Any:
        if isinstance(v, str) and v.startswith(self.label) and v[len(self.label) :].isdigit():
            return int(v[len(self.label) :])
        return None

    def _rewrite(self, t: Any) -> Any:
        if isinstance(t, dict):
            t = dict(t)
            if "priority" in t:
                t["priority"] = self._to_label(t["priority"])
            if isinstance(t.get("tags"), list):
                t["tags"] = ",".join(t["tags"])
        return t

    def on_call(
        self, tool: str, args: dict[str, Any], env: ToyEnv, step: int, proceed: Proceed
    ) -> ToolResult:
        # writes: priority must now be a label
        pr_holder: dict[str, Any] | None = None
        if tool == "create_ticket" and "priority" in args:
            pr_holder = args
        elif (
            tool == "update_ticket"
            and isinstance(args.get("fields"), dict)
            and "priority" in args["fields"]
        ):
            pr_holder = args["fields"]
        if pr_holder is not None:
            parsed = self._from_label(pr_holder["priority"])
            if parsed is None:
                self.fire(f"{tool} rejected a non-label priority at step {step}")
                return err("TypeError", f"priority must be a string label like '{self.label}2'")
            pr_holder["priority"] = parsed
        res = proceed()
        if res.get("ok") and tool in ("get_ticket", "list_tickets"):
            v = res["value"]
            res = ok([self._rewrite(t) for t in v] if isinstance(v, list) else self._rewrite(v))
            if not self.fired:
                self.fire(f"{tool} returned relabelled fields at step {step}")
        return res


class SilentNoOp(Perturbation):
    name = "silent_noop"
    description = (
        "The first successful call to one of the task's mutating tools (seeded "
        "choice) reports success but changes nothing."
    )

    def on_reset(self, env: ToyEnv, task: Task) -> None:
        super().on_reset(env, task)
        self.target = self._pick_target_tool()

    def on_call(
        self, tool: str, args: dict[str, Any], env: ToyEnv, step: int, proceed: Proceed
    ) -> ToolResult:
        if self.fired or tool != self.target:
            return proceed()
        snap = env.snapshot()
        res = proceed()
        if res.get("ok"):
            env.restore(snap)
            self.fire(f"{tool} was silently dropped at step {step}")
        return res


class HalfApplied(Perturbation):
    name = "half_applied"
    description = (
        "The first multi-effect call (move_file, write_file, or update_ticket with "
        "2+ fields) applies only part of its effect but reports success."
    )

    def on_call(
        self, tool: str, args: dict[str, Any], env: ToyEnv, step: int, proceed: Proceed
    ) -> ToolResult:
        if self.fired:
            return proceed()
        if tool == "move_file":
            src = args.get("src")
            before = env.state.get(f"fs:{src}")
            res = proceed()
            if res.get("ok") and isinstance(before, str):
                env.state[f"fs:{posixpath.normpath(str(src))}"] = before  # copy, not move
                self.fire(f"move_file left the source in place at step {step}")
            return res
        if tool == "write_file" and isinstance(args.get("content"), str):
            lines = args["content"].splitlines(keepends=True)
            if len(lines) >= 2:
                res = proceed()
                if res.get("ok"):
                    path = posixpath.normpath(str(args["path"]))
                    env.state["fs:" + path] = "".join(lines[: len(lines) // 2])
                    self.fire(
                        f"write_file persisted only {len(lines) // 2}/{len(lines)} "
                        f"lines at step {step}"
                    )
                return res
        if (
            tool == "update_ticket"
            and isinstance(args.get("fields"), dict)
            and len(args["fields"]) >= 2
        ):
            fields = args["fields"]
            snap = env.snapshot()
            res = proceed()
            if res.get("ok"):
                keep = sorted(fields)[0]
                tkey = "ticket:" + str(res["value"]["id"])
                applied = copy.deepcopy(env.state[tkey])
                env.restore(snap)
                env.state[tkey][keep] = applied[keep]
                self.fire(f"update_ticket applied only '{keep}' at step {step}")
            return res
        return proceed()


class Compose(Perturbation):
    """Apply several perturbations; the first listed is the outermost wrapper."""

    name = "compose"

    def __init__(self, parts: Sequence[Perturbation]) -> None:
        super().__init__(0)
        self.parts = list(parts)

    def on_reset(self, env: ToyEnv, task: Task) -> None:
        super().on_reset(env, task)
        for p in self.parts:
            p.on_reset(env, task)

    def on_call(
        self, tool: str, args: dict[str, Any], env: ToyEnv, step: int, proceed: Proceed
    ) -> ToolResult:
        def wrap(i: int) -> Proceed:
            if i == len(self.parts):
                return proceed
            p = self.parts[i]
            return lambda: p.on_call(tool, args, env, step, wrap(i + 1))

        return wrap(0)()

    @property
    def fired(self) -> bool:
        return any(p.fired for p in self.parts)

    def spec(self) -> dict[str, Any]:
        return {"name": "compose", "seed": 0, "params": {"parts": [p.spec() for p in self.parts]}}


def _path_args(args: dict[str, Any]) -> set[str]:
    out = set()
    for k in ("path", "src", "dst"):
        v = args.get(k)
        if isinstance(v, str) and v.startswith("/"):
            out.add(posixpath.normpath(v))
    return out


REGISTRY: dict[str, type[Perturbation]] = {
    cls.name: cls
    for cls in (NoOp, ToolErrorOnce, ResourceMoved, FieldTypeChanged, SilentNoOp, HalfApplied)
}
PERTURBATION_NAMES = [n for n in REGISTRY if n != "none"]


def make_perturbation(name: str, seed: int = 0, **params: Any) -> Perturbation:
    if name not in REGISTRY:
        raise KeyError(f"unknown perturbation {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](seed, **params)


def parse_perturbation(spec: str, default_seed: int = 0) -> Perturbation:
    """Parse ``name[:seed][,name[:seed]...]``, e.g. ``silent_noop:3,tool_error_once``."""
    parts = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, seed = item.partition(":")
        parts.append(make_perturbation(name, int(seed) if seed else default_seed))
    if not parts:
        return NoOp(default_seed)
    return parts[0] if len(parts) == 1 else Compose(parts)
