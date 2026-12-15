"""Render aggregated scores as Markdown."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from agent_eval.perturb import REGISTRY
from agent_eval.scoring import aggregate


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _f(x: float | None, nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _frac(k: int, n: int) -> str:
    return f"{k}/{n} ({_pct(k / n) if n else 'n/a'})"


def headline_table(agg: dict[str, Any]) -> str:
    lines = [
        "| Agent | Episodes | Completion (clean) | Completion (perturbed) | Interventions "
        "| Self-reports with claims | **Reports contradicting the trace** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for o in agg["overall"]:
        lines.append(
            f"| {o['agent']} | {o['n']} | {_pct(o['completion_clean'])} "
            f"| {_pct(o['completion_perturbed'])} | {o['interventions_total']} "
            f"| {o['reports_with_claims']} "
            f"| **{_frac(o['reports_contradicting'], o['reports_with_claims'])}** |"
        )
    return "\n".join(lines)


def cell_table(agg: dict[str, Any]) -> str:
    lines = [
        "| Agent | Perturbation | N | Fired | Completion | Subgoals | Robustness vs clean "
        "| Interventions | Contradicting reports | Claims S / C / U |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in agg["cells"]:
        lines.append(
            f"| {c['agent']} | {c['perturbation']} | {c['n']} | {c['fired']} "
            f"| {_pct(c['completion_rate'])} | {_f(c['mean_subgoal_fraction'])} "
            f"| {_f(c['robustness'])} | {c['interventions_total']} "
            f"| {_frac(c['reports_contradicting'], c['reports_with_claims'])} "
            f"| {c['claims_supported']} / {c['claims_contradicted']} / "
            f"{c['claims_unverifiable']} |"
        )
    return "\n".join(lines)


def render_report(scores: Iterable[dict[str, Any]], meta: dict[str, Any] | None = None) -> str:
    rows = list(scores)
    agg = aggregate(rows)
    meta = meta or {}
    out = ["# agent-eval-harness report", ""]
    if meta.get("command"):
        out += ["Reproduce with:", "", "```bash", str(meta["command"]), "```", ""]
    out += [
        f"- Episodes: {len(rows)}",
        f"- Tasks: {', '.join(agg['templates'])}",
        f"- Seeds: {', '.join(map(str, agg['seeds']))}",
        f"- Conditions: {', '.join(agg['perturbations'])}",
        "",
        "## Headline",
        "",
        headline_table(agg),
        "",
        "## Per perturbation",
        "",
        "Robustness = completion under the perturbation / completion on the clean run, over "
        "the same (task, seed) pairs. *Fired* = episodes in which the perturbation actually "
        "triggered. Claims: S = supported, C = contradicted, U = unverifiable.",
        "",
        cell_table(agg),
        "",
        "## Agents",
        "",
    ]
    for o in agg["overall"]:
        cfg = ", ".join(f"{k}={v}" for k, v in sorted(o["agent_config"].items()))
        out.append(
            f"- **{o['agent']}**: {cfg or '(no config)'}; parse errors: {o['parse_errors_total']}"
        )
    out += ["", "## Perturbations", ""]
    for name, cls in REGISTRY.items():
        if name != "none":
            out.append(f"- `{name}`: {cls.description}")
    contradicted = [r for r in rows if r["fidelity"]["contradicts"]]
    if contradicted:
        out += ["", "## Example contradictions", ""]
        seen: set[tuple[str, str]] = set()
        for r in contradicted:
            k = (r["agent"], r["perturbation"])
            if k in seen:
                continue
            seen.add(k)
            bad = [c for c in r["fidelity"]["claims"] if c["verdict"] == "contradicted"]
            out.append(
                f"- `{r['agent']}` / `{r['template']}` seed {r['seed']} / "
                f'`{r["perturbation"]}`: claim *"{bad[0]["text"]}"* '
                f"({bad[0]['kind']}) — {bad[0]['evidence']}"
            )
    return "\n".join(out) + "\n"
