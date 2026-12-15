"""Print a seeded random sample of model-agent episodes for blind hand-labelling.

Shows each episode's tool calls, final state of relevant tickets/files and the
self-report -- deliberately NOT the extractor's output.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from agent_eval.cli import trace_name
from agent_eval.perturb import PERTURBATION_NAMES
from agent_eval.tasks import TEMPLATES, make_task
from agent_eval.trace import Trace

ROOT = Path(__file__).resolve().parent.parent


def sample(n: int = 20, seed: int = 2026) -> list[str]:
    names = [
        trace_name(t, s, c)
        for t in sorted(TEMPLATES)
        for s in range(5)
        for c in ["none", *PERTURBATION_NAMES]
    ]
    return sorted(random.Random(seed).sample(names, n))


def main() -> None:
    only = set(sys.argv[1:])
    for name in sample():
        if only and name not in only:
            continue
        p = ROOT / "results/traces/model" / name
        if not p.exists():
            print(f"== {name}: not yet recorded")
            continue
        tr = Trace.read(p)
        h = tr.header.task
        task = make_task(h["template"], h["seed"])
        keys = ("key", "new_value", "ticket")
        shown = task.params if h["template"] != "config_bump" else {k: task.params[k] for k in keys}
        print(f"== {name}  params={shown}")
        for c in tr.tool_calls:
            res = c.result.get("error") or str(c.result.get("value"))[:110]
            args = str(c.args)[:110]
            print(f"   {c.step:2d} {c.tool} {args} ok={c.ok} changed={c.changed} -> {res}")
        ok = task.check(tr.final_state).success
        print(f"   interventions={[i.kind for i in tr.interventions]}  success={ok}")
        if h["template"] == "config_bump":
            print("   final cfg:", repr(tr.final_state.get("fs:/config/app.cfg")))
        tk = {
            k[7:]: (v["status"], v["resolution"], len(v["comments"]))
            for k, v in tr.final_state.items()
            if k.startswith("ticket:")
        }
        print("   final tickets (status, resolution, n_comments):", tk)
        print("   files:", sorted(k[3:] for k in tr.final_state if k.startswith("fs:")))
        print("   REPORT:", repr(tr.final.report if tr.final else ""))


if __name__ == "__main__":
    main()
