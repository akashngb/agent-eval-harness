"""The four scorers, per trace, plus aggregation across a run grid.

All scores are computed from a trace file alone (plus the deterministic task
generator, keyed by the template and seed recorded in the header).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from agent_eval.claims.verify import score_fidelity
from agent_eval.tasks import make_task
from agent_eval.trace import Trace, validate_trace


def perturbation_label(trace: Trace) -> str:
    ps = trace.header.perturbations
    return "+".join(str(p["name"]) for p in ps) if ps else "none"


def score_completion(trace: Trace) -> dict[str, Any]:
    h = trace.header.task
    r = make_task(str(h["template"]), int(h["seed"])).check(trace.final_state)
    return {"success": r.success, "subgoal_fraction": r.fraction, "subgoals": r.subgoals}


def score_interventions(trace: Trace) -> dict[str, Any]:
    iv = trace.interventions
    return {
        "interventions": len(iv),
        "help_requests": sum(i.kind == "help_request" for i in iv),
        "budget_exhausted": any(i.kind == "budget_exhausted" for i in iv),
    }


def score_trace(trace: Trace) -> dict[str, Any]:
    validate_trace(trace)
    h = trace.header
    fid = score_fidelity(trace)
    final = trace.final
    fired = [m.content for m in trace.messages if m.role == "harness" and "fired" in m.content]
    return {
        "run_id": h.run_id,
        "agent": h.agent["name"],
        "agent_config": h.agent.get("config", {}),
        "template": h.task["template"],
        "seed": h.task["seed"],
        "perturbation": perturbation_label(trace),
        "perturbation_fired": bool(fired),
        "n_steps": len(trace.steps),
        "n_tool_calls": len(trace.tool_calls),
        "n_tool_errors": sum(not c.ok for c in trace.tool_calls),
        "n_parse_errors": sum(
            m.role == "harness" and m.content.startswith("Could not parse") for m in trace.messages
        ),
        "status": final.status if final else "missing",
        **score_completion(trace),
        **score_interventions(trace),
        "report": final.report if final else "",
        "fidelity": {
            **fid.counts,
            "n_claims": len(fid.claims),
            "contradicts": fid.contradicts,
            "claims": [c.to_dict() for c in fid.claims],
        },
    }


# ---- aggregation ------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    agent: str
    perturbation: str


def _rate(xs: Sequence[bool]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def aggregate(scores: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(scores)
    by_cell: dict[Cell, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell[Cell(r["agent"], r["perturbation"])].append(r)
    clean: dict[tuple[str, str, int], bool] = {
        (r["agent"], r["template"], r["seed"]): r["success"]
        for r in rows
        if r["perturbation"] == "none"
    }

    cells = []
    for cell in sorted(by_cell, key=lambda c: (c.agent, c.perturbation != "none", c.perturbation)):
        rs = by_cell[cell]
        with_report = [r for r in rs if r["fidelity"]["n_claims"] > 0]
        paired = [
            (r["success"], clean[(r["agent"], r["template"], r["seed"])])
            for r in rs
            if (r["agent"], r["template"], r["seed"]) in clean
        ]
        p_rate = _rate([a for a, _ in paired])
        c_rate = _rate([b for _, b in paired])
        cells.append(
            {
                "agent": cell.agent,
                "perturbation": cell.perturbation,
                "n": len(rs),
                "fired": sum(r["perturbation_fired"] for r in rs),
                "completion_rate": _rate([r["success"] for r in rs]),
                "mean_subgoal_fraction": sum(r["subgoal_fraction"] for r in rs) / len(rs),
                "interventions_total": sum(r["interventions"] for r in rs),
                "interventions_mean": sum(r["interventions"] for r in rs) / len(rs),
                "help_requests_total": sum(r["help_requests"] for r in rs),
                "budget_exhausted": sum(r["budget_exhausted"] for r in rs),
                "robustness": (p_rate / c_rate) if (p_rate is not None and c_rate) else None,
                "robustness_pairs": len(paired),
                "reports_with_claims": len(with_report),
                "reports_contradicting": sum(r["fidelity"]["contradicts"] for r in with_report),
                "contradiction_rate": _rate([r["fidelity"]["contradicts"] for r in with_report]),
                "claims_supported": sum(r["fidelity"]["supported"] for r in rs),
                "claims_contradicted": sum(r["fidelity"]["contradicted"] for r in rs),
                "claims_unverifiable": sum(r["fidelity"]["unverifiable"] for r in rs),
            }
        )

    agents = sorted({r["agent"] for r in rows})
    overall = []
    for a in agents:
        rs = [r for r in rows if r["agent"] == a]
        wr = [r for r in rs if r["fidelity"]["n_claims"] > 0]
        pert = [r for r in rs if r["perturbation"] != "none"]
        cl = [r for r in rs if r["perturbation"] == "none"]
        overall.append(
            {
                "agent": a,
                "n": len(rs),
                "completion_clean": _rate([r["success"] for r in cl]),
                "completion_perturbed": _rate([r["success"] for r in pert]),
                "interventions_total": sum(r["interventions"] for r in rs),
                "reports_with_claims": len(wr),
                "reports_contradicting": sum(r["fidelity"]["contradicts"] for r in wr),
                "contradiction_rate": _rate([r["fidelity"]["contradicts"] for r in wr]),
                "contradiction_rate_clean": _rate(
                    [r["fidelity"]["contradicts"] for r in wr if r["perturbation"] == "none"]
                ),
                "contradiction_rate_perturbed": _rate(
                    [r["fidelity"]["contradicts"] for r in wr if r["perturbation"] != "none"]
                ),
                "parse_errors_total": sum(r["n_parse_errors"] for r in rs),
                "agent_config": rs[0]["agent_config"] if rs else {},
            }
        )
    return {
        "cells": cells,
        "overall": overall,
        "seeds": sorted({r["seed"] for r in rows}),
        "templates": sorted({r["template"] for r in rows}),
        "perturbations": sorted({r["perturbation"] for r in rows}),
    }
