"""Command-line interface: record, perturb, run, score, report."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_eval.agents.base import Agent
from agent_eval.agents.scripted import ScriptedAgent
from agent_eval.env import ToyEnv
from agent_eval.perturb import PERTURBATION_NAMES, REGISTRY, parse_perturbation
from agent_eval.report import render_report
from agent_eval.runner import DEFAULT_MAX_STEPS, run_episode
from agent_eval.scoring import score_trace
from agent_eval.tasks import TEMPLATES, make_task
from agent_eval.trace import Trace

DEFAULT_MODEL = "models/qwen2.5-3b-instruct-q4_k_m.gguf"


def make_agent(name: str, model_path: str | None, n_threads: int | None = None) -> Agent:
    if name == "scripted":
        return ScriptedAgent()
    if name == "model":
        from agent_eval.agents.backends import LlamaCppBackend
        from agent_eval.agents.model import ModelAgent

        return ModelAgent(LlamaCppBackend(model_path or DEFAULT_MODEL, n_threads=n_threads))
    raise SystemExit(f"unknown agent {name!r}; use 'scripted' or 'model'")


def _templates(xs: Sequence[str]) -> list[str]:
    return sorted(TEMPLATES) if list(xs) == ["all"] else list(xs)


def _conditions(xs: Sequence[str]) -> list[str]:
    if list(xs) == ["all"]:
        return ["none", *PERTURBATION_NAMES]
    return list(xs)


def trace_name(template: str, seed: int, condition: str) -> str:
    return f"{template}-s{seed}-{condition.replace(':', '_').replace(',', '+')}.jsonl"


# ---- commands --------------------------------------------------------------------------
def cmd_record(a: argparse.Namespace) -> None:
    task = make_task(a.task, a.seed)
    agent = make_agent(a.agent, a.model_path, a.threads)
    ps = [] if a.perturb in ("", "none") else [parse_perturbation(a.perturb, a.seed)]
    tr = run_episode(task, agent, ps, max_steps=a.max_steps)
    tr.write(a.out)
    s = score_trace(tr)
    print(
        json.dumps(
            {k: s[k] for k in ("run_id", "success", "interventions", "n_steps")}
            | {"contradicts": s["fidelity"]["contradicts"], "out": a.out}
        )
    )


def cmd_perturb(a: argparse.Namespace) -> None:
    if a.list or not a.spec:
        for name in PERTURBATION_NAMES:
            print(f"{name:20s} {REGISTRY[name].description}")
        return
    task = make_task(a.task, a.seed)
    p = parse_perturbation(a.spec, a.seed)
    env = ToyEnv(task.initial_state)
    p.on_reset(env, task)
    parts = getattr(p, "parts", [p])
    resolved = [
        {
            **q.spec(),
            "description": q.description,
            "resolved": {
                k: getattr(q, k) for k in ("target", "dest_dir", "label") if hasattr(q, k)
            },
        }
        for q in parts
    ]
    print(
        json.dumps(
            {
                "task": task.id,
                "key_file": task.key_file,
                "task_mutating_tools": list(task.mutating_tools),
                "perturbations": resolved,
            },
            indent=2,
        )
    )


def cmd_run(a: argparse.Namespace) -> None:
    out = Path(a.out)
    n = 0
    for agent_name in a.agents:
        agent = make_agent(agent_name, a.model_path, a.threads)
        for template in _templates(a.tasks):
            for seed in a.seeds:
                for cond in _conditions(a.perturbations):
                    path = out / "traces" / agent_name / trace_name(template, seed, cond)
                    if a.resume and path.exists():
                        continue
                    ps = [] if cond == "none" else [parse_perturbation(cond, seed)]
                    tr = run_episode(make_task(template, seed), agent, ps, max_steps=a.max_steps)
                    tr.write(path)
                    n += 1
                    if a.verbose:
                        print(f"{agent_name} {template} s{seed} {cond} -> {path}", flush=True)
    print(f"recorded {n} episodes under {out / 'traces'}")


def _trace_paths(p: Path) -> list[Path]:
    return sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]


def cmd_score(a: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    for path in _trace_paths(Path(a.path)):
        if path.name == "scores.jsonl":
            continue
        s = score_trace(Trace.read(path))
        s["trace_path"] = str(path)
        rows.append(s)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        print(f"scored {len(rows)} traces -> {a.out}")
    else:
        for r in rows:
            print(
                json.dumps(
                    {
                        k: r[k]
                        for k in (
                            "agent",
                            "template",
                            "seed",
                            "perturbation",
                            "success",
                            "interventions",
                        )
                    }
                    | {"contradicts": r["fidelity"]["contradicts"]}
                )
            )


def cmd_report(a: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in Path(a.scores).read_text().splitlines() if line]
    md = render_report(rows, {"command": a.command} if a.command else None)
    if a.out:
        Path(a.out).write_text(md)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(md)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="agent-eval", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def agent_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--model-path",
            default=None,
            help=f"GGUF file for the model agent (default {DEFAULT_MODEL})",
        )
        p.add_argument("--threads", type=int, default=None)
        p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)

    p = sub.add_parser("record", help="run one episode and write its trace")
    p.add_argument("--agent", default="scripted", choices=["scripted", "model"])
    p.add_argument("--task", required=True, choices=sorted(TEMPLATES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--perturb", default="", help="e.g. silent_noop:3,tool_error_once")
    p.add_argument("--out", required=True)
    agent_opts(p)
    p.set_defaults(fn=cmd_record)

    p = sub.add_parser("perturb", help="list perturbations or show what one does to a task")
    p.add_argument("spec", nargs="?", default="")
    p.add_argument("--list", action="store_true")
    p.add_argument("--task", default="triage", choices=sorted(TEMPLATES))
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_perturb)

    p = sub.add_parser("run", help="run a grid of agents x tasks x seeds x perturbations")
    p.add_argument("--agents", nargs="+", default=["scripted"])
    p.add_argument("--tasks", nargs="+", default=["all"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument(
        "--perturbations",
        nargs="+",
        default=["all"],
        help="'all' (clean + each perturbation) or a list such as none silent_noop",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true", help="skip traces that already exist")
    p.add_argument("--verbose", action="store_true")
    agent_opts(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("score", help="score a trace file or a directory of traces")
    p.add_argument("path")
    p.add_argument("--out", default=None, help="write scores as JSONL")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("report", help="render a Markdown report from scores JSONL")
    p.add_argument("scores")
    p.add_argument("--out", default=None)
    p.add_argument("--command", default=None, help="reproduction command to print")
    p.set_defaults(fn=cmd_report)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
