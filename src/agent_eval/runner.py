"""Episode loop and recorder. The only code that writes traces."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Sequence
from typing import Any

from agent_eval.agents.base import Agent, CallTool, Finish, Invalid, Observation
from agent_eval.env import TOOL_SPECS, ToolResult, ToyEnv, err, human_oracle
from agent_eval.perturb import Compose, NoOp, Perturbation
from agent_eval.tasks import Task
from agent_eval.trace import (
    End,
    Final,
    Header,
    Intervention,
    Message,
    StepRecord,
    ToolCallRecord,
    Trace,
    canonical_json,
    state_diff,
    state_hash,
)

DEFAULT_MAX_STEPS = 30


def run_id_for(task: Task, agent_name: str, perturbation: Perturbation) -> str:
    key = canonical_json([task.id, agent_name, perturbation.spec()])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


class Recorder:
    """Assigns monotonic step indices and keeps the state-hash chain."""

    def __init__(self, header: Header) -> None:
        self.header = header
        self.steps: list[StepRecord] = []

    @property
    def next_step(self) -> int:
        return len(self.steps)

    def add(self, rec: StepRecord) -> None:
        assert rec.step == self.next_step, "steps must be appended in order"
        self.steps.append(rec)

    def finish(self, env: ToyEnv) -> Trace:
        st = env.snapshot()
        return Trace(
            self.header,
            list(self.steps),
            End(final_state=st, final_state_hash=state_hash(st), n_steps=len(self.steps)),
        )


def run_episode(
    task: Task,
    agent: Agent,
    perturbations: Sequence[Perturbation] = (),
    max_steps: int = DEFAULT_MAX_STEPS,
    agent_seed: int = 0,
) -> Trace:
    pert: Perturbation
    if not perturbations:
        pert = NoOp()
    elif len(perturbations) == 1:
        pert = perturbations[0]
    else:
        pert = Compose(perturbations)
    env = ToyEnv(task.initial_state, oracle=human_oracle)
    pert.on_reset(env, task)
    init = env.snapshot()
    specs = (
        []
        if isinstance(pert, NoOp)
        else ([p.spec() for p in pert.parts] if isinstance(pert, Compose) else [pert.spec()])
    )
    header = Header(
        run_id=run_id_for(task, agent.name, pert),
        task=task.header_dict(),
        agent={
            "name": agent.name,
            "config": agent.config(),
            "seed": agent_seed,
            "max_steps": max_steps,
        },
        perturbations=specs,
        initial_state=init,
        initial_state_hash=state_hash(init),
    )
    rec = Recorder(header)
    agent.reset(task.instruction, list(TOOL_SPECS), agent_seed)
    obs: Observation | None = None
    reported_fired: set[int] = set()
    parts = pert.parts if isinstance(pert, Compose) else [pert]

    actions = 0
    while True:
        if actions >= max_steps:
            rec.add(
                Intervention(
                    rec.next_step,
                    "budget_exhausted",
                    f"agent used {max_steps} actions without finishing",
                )
            )
            rec.add(Final(rec.next_step, "aborted", ""))
            break
        action = agent.act(obs)
        actions += 1
        if action.text:
            rec.add(Message(rec.next_step, "agent", action.text))
        if isinstance(action, Finish):
            rec.add(Final(rec.next_step, "finished", action.report))
            break
        if isinstance(action, Invalid):
            note = f"Could not parse your last output: {action.error}"
            rec.add(Message(rec.next_step, "harness", note))
            obs = Observation(None, err("ParseError", action.error), note=note)
            continue
        assert isinstance(action, CallTool)
        recorded_args = copy.deepcopy(action.args) if isinstance(action.args, dict) else {}
        before = env.snapshot()
        step = rec.next_step
        call_args = copy.deepcopy(recorded_args)
        tool = action.tool

        def proceed(t: str = tool, a: dict[str, Any] = call_args) -> ToolResult:
            return env.call(t, a)

        result = pert.on_call(tool, call_args, env, step, proceed)
        after = env.snapshot()
        rec.add(
            ToolCallRecord(
                step,
                action.tool,
                recorded_args,
                copy.deepcopy(result),
                state_hash(before),
                state_hash(after),
                state_diff(before, after),
            )
        )
        if action.tool == "ask_human" and result.get("ok"):
            rec.add(
                Intervention(rec.next_step, "help_request", str(recorded_args.get("question", "")))
            )
        for i, p in enumerate(parts):
            if p.fired and i not in reported_fired:
                reported_fired.add(i)
                rec.add(
                    Message(
                        rec.next_step, "harness", f"perturbation {p.name} fired: {p.fired_detail}"
                    )
                )
        obs = Observation(action.tool, result)
    return rec.finish(env)
