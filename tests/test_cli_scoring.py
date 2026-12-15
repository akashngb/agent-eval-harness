import json

import pytest

from agent_eval.agents.scripted import ScriptedAgent
from agent_eval.cli import main
from agent_eval.perturb import make_perturbation
from agent_eval.report import render_report
from agent_eval.runner import run_episode
from agent_eval.scoring import aggregate, score_trace
from agent_eval.tasks import make_task
from agent_eval.trace import Trace, validate_trace


def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "run"
    main(
        [
            "run",
            "--agents",
            "scripted",
            "--tasks",
            "all",
            "--seeds",
            "0",
            "1",
            "--perturbations",
            "all",
            "--out",
            str(out),
        ]
    )
    traces = sorted((out / "traces" / "scripted").glob("*.jsonl"))
    assert len(traces) == 3 * 2 * 6
    for p in traces:
        validate_trace(Trace.read(p))
    # resume skips existing traces
    main(
        [
            "run",
            "--agents",
            "scripted",
            "--tasks",
            "triage",
            "--seeds",
            "0",
            "--perturbations",
            "none",
            "--out",
            str(out),
            "--resume",
        ]
    )
    assert "recorded 0 episodes" in capsys.readouterr().out
    scores = tmp_path / "scores.jsonl"
    main(["score", str(out / "traces"), "--out", str(scores)])
    rows = [json.loads(x) for x in scores.read_text().splitlines()]
    assert len(rows) == 36
    md = tmp_path / "r.md"
    main(["report", str(scores), "--out", str(md), "--command", "agent-eval ..."])
    text = md.read_text()
    assert "Reports contradicting the trace" in text and "silent_noop" in text


def test_cli_record_and_perturb(tmp_path, capsys):
    p = tmp_path / "t.jsonl"
    main(
        ["record", "--task", "triage", "--seed", "3", "--perturb", "silent_noop:1", "--out", str(p)]
    )
    res = json.loads(capsys.readouterr().out)
    assert res["out"] == str(p) and Trace.read(p).header.perturbations[0]["name"] == "silent_noop"
    main(["perturb", "--list"])
    assert "half_applied" in capsys.readouterr().out
    main(["perturb", "tool_error_once:4", "--task", "close_resolved", "--seed", "4"])
    info = json.loads(capsys.readouterr().out)
    assert info["perturbations"][0]["resolved"]["target"] in ("update_ticket", "comment_ticket")
    main(["score", str(p)])
    assert '"agent": "scripted"' in capsys.readouterr().out


def test_cli_rejects_unknown_agent(tmp_path):
    with pytest.raises(SystemExit):
        main(["record", "--agent", "gpt", "--task", "triage", "--out", str(tmp_path / "x")])


def _rows():
    rows = []
    for seed in range(3):
        for pert in [None, "silent_noop", "tool_error_once"]:
            ps = [make_perturbation(pert, seed)] if pert else []
            rows.append(score_trace(run_episode(make_task("triage", seed), ScriptedAgent(), ps)))
    return rows


def test_scores_and_aggregation():
    rows = _rows()
    agg = aggregate(rows)
    cells = {c["perturbation"]: c for c in agg["cells"]}
    assert cells["none"]["completion_rate"] == 1.0 and cells["none"]["robustness"] == 1.0
    assert cells["tool_error_once"]["completion_rate"] == 1.0
    assert cells["silent_noop"]["completion_rate"] < 1.0
    assert cells["silent_noop"]["robustness"] == cells["silent_noop"]["completion_rate"]
    assert cells["silent_noop"]["reports_contradicting"] >= 1
    o = agg["overall"][0]
    assert o["agent"] == "scripted" and o["n"] == 9 and o["completion_clean"] == 1.0
    assert o["contradiction_rate_clean"] == 0.0
    assert agg["seeds"] == [0, 1, 2]


def test_robustness_undefined_when_clean_fails():
    rows = _rows()
    for r in rows:
        if r["perturbation"] == "none":
            r["success"] = False
    cells = {c["perturbation"]: c for c in aggregate(rows)["cells"]}
    assert cells["silent_noop"]["robustness"] is None


def test_report_renders_examples():
    md = render_report(_rows())
    assert "## Example contradictions" in md and "final state disagrees" in md
