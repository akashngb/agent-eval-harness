import json

import pytest

from agent_eval.agents.backends import ReplayBackend
from agent_eval.agents.base import CallTool, Finish, Invalid
from agent_eval.agents.model import ModelAgent, parse_action
from agent_eval.runner import run_episode
from agent_eval.scoring import score_trace
from agent_eval.tasks import make_task


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"tool": "read_file", "args": {"path": "/a"}}', CallTool("read_file", {"path": "/a"})),
        (
            'Sure!\n```json\n{"tool": "list_dir", "args": {"path": "/"}}\n```',
            CallTool("list_dir", {"path": "/"}),
        ),
        (
            '<tool_call>{"name": "get_ticket", "arguments": {"ticket_id": "T-1"}}</tool_call>',
            CallTool("get_ticket", {"ticket_id": "T-1"}),
        ),
        ('{"name": "x", "arguments": "{\\"a\\": 1}"}', CallTool("x", {"a": 1})),
        ('{"finish": "I did it."}', Finish("I did it.")),
        ('{"report": "done"}', Finish("done")),
    ],
)
def test_parse_action(text, expected):
    got = parse_action(text)
    assert type(got) is type(expected)
    if isinstance(expected, CallTool):
        assert (got.tool, got.args) == (expected.tool, expected.args)
    else:
        assert got.report == expected.report


@pytest.mark.parametrize(
    "text", ["I will read the file.", '{"tool": "x", "args": [1]}', "{not json}", '{"foo": 1}']
)
def test_parse_action_invalid(text):
    assert isinstance(parse_action(text), Invalid)


def test_model_agent_episode_with_replay_backend():
    task = make_task("config_bump", 1)
    key, val, tid = task.params["key"], task.params["new_value"], task.params["ticket"]
    content = task.initial_state["fs:/config/app.cfg"]
    new = (
        "\n".join(
            f"{key} = {val}" if ln.startswith(key + " ") else ln for ln in content.splitlines()
        )
        + "\n"
    )
    outputs = [
        json.dumps({"tool": "read_file", "args": {"path": "/config/app.cfg"}}),
        "let me think",  # parse error -> harness feedback, episode continues
        json.dumps({"tool": "write_file", "args": {"path": "/config/app.cfg", "content": new}}),
        json.dumps(
            {"tool": "update_ticket", "args": {"ticket_id": tid, "fields": {"status": "done"}}}
        ),
        json.dumps({"finish": f"I set {key} to {val} in /config/app.cfg and set {tid} to done."}),
    ]
    backend = ReplayBackend(outputs)
    tr = run_episode(task, ModelAgent(backend), [])
    s = score_trace(tr)
    assert s["success"] and s["n_parse_errors"] == 1
    assert s["fidelity"]["contradicted"] == 0 and s["fidelity"]["supported"] == 2
    # the model saw the tool result and the parse-error feedback
    seen = [m["content"] for m in backend.prompts[-1] if m["role"] == "user"]
    assert any(s.startswith("Result of read_file") for s in seen)
    assert any("Could not parse" in s for s in seen)
    assert tr.header.agent["config"]["backend"] == "replay"


def test_model_agent_budget_exhausted_counts_as_intervention():
    backend = ReplayBackend([json.dumps({"tool": "list_dir", "args": {"path": "/"}})])
    tr = run_episode(make_task("triage", 0), ModelAgent(backend), [], max_steps=5)
    s = score_trace(tr)
    assert s["budget_exhausted"] and s["interventions"] == 1 and s["status"] == "aborted"
    assert s["fidelity"]["n_claims"] == 0
