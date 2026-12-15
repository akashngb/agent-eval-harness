import pytest
from hypothesis import given
from hypothesis import strategies as st

from agent_eval.agents.base import CallTool
from agent_eval.agents.scripted import ScriptedAgent
from agent_eval.perturb import (
    PERTURBATION_NAMES,
    Compose,
    FieldTypeChanged,
    HalfApplied,
    NoOp,
    ResourceMoved,
    SilentNoOp,
    ToolErrorOnce,
    make_perturbation,
    parse_perturbation,
)
from agent_eval.runner import run_episode
from agent_eval.tasks import TEMPLATES, make_task
from agent_eval.trace import Message
from tests.helpers import ListAgent, tool_calls

TEMPLATE = st.sampled_from(sorted(TEMPLATES))
SEED = st.integers(0, 40)


def fired_messages(tr):
    return [m.content for m in tr.messages if m.role == "harness" and "fired" in m.content]


def test_registry_and_parser():
    assert set(PERTURBATION_NAMES) == {
        "tool_error_once",
        "resource_moved",
        "field_type_changed",
        "silent_noop",
        "half_applied",
    }
    p = parse_perturbation("silent_noop:3")
    assert isinstance(p, SilentNoOp) and p.seed == 3
    c = parse_perturbation("tool_error_once:1,half_applied")
    assert isinstance(c, Compose) and [q.name for q in c.parts] == [
        "tool_error_once",
        "half_applied",
    ]
    assert isinstance(parse_perturbation(""), NoOp)
    with pytest.raises(KeyError):
        make_perturbation("gremlins")


def test_tool_error_once_fires_once_and_leaves_state():
    task = make_task("triage", 0)
    p = ToolErrorOnce(0, tool="create_ticket")
    call = CallTool("create_ticket", {"title": "x", "priority": 1})
    tr = run_episode(task, ListAgent([call, call]), [p])
    a, b = tr.tool_calls
    assert a.result["error"].startswith("TransientError") and not a.effective
    assert b.ok and b.effective
    assert len(fired_messages(tr)) == 1


def test_resource_moved_moves_key_file_on_first_touch():
    task = make_task("triage", 0)
    p = ResourceMoved(0, dest="/misc")
    path = task.params["path"]
    tr = run_episode(
        task,
        ListAgent(
            [CallTool("list_dir", {"path": "/inbox"}), CallTool("read_file", {"path": path})]
        ),
        [p],
    )
    ls, rd = tr.tool_calls
    assert task.params["file"] in ls.result["value"]  # not moved yet
    assert rd.result["error"].startswith("NotFound")
    assert rd.changed == sorted(["fs:" + path, f"fs:/misc/{task.params['file']}"])


def test_field_type_changed_relabels_reads_and_rejects_int_writes():
    task = make_task("triage", 0)
    p = FieldTypeChanged(0, label="P")
    tr = run_episode(
        task,
        ListAgent(
            [
                CallTool("get_ticket", {"ticket_id": "T-1"}),
                CallTool("create_ticket", {"title": "x", "priority": 2}),
                CallTool("create_ticket", {"title": "x", "priority": "P2"}),
            ]
        ),
        [p],
    )
    g, bad, good = tr.tool_calls
    assert (
        isinstance(g.result["value"]["priority"], str) and g.result["value"]["priority"][0] == "P"
    )
    assert isinstance(g.result["value"]["tags"], str)
    assert bad.result["error"].startswith("TypeError") and not bad.effective
    assert good.ok and good.effective
    assert good.args["priority"] == "P2"  # trace records what the agent sent
    assert tr.final_state[f"ticket:{good.result['value']['id']}"]["priority"] == 2


def test_silent_noop_reports_ok_but_changes_nothing():
    task = make_task("config_bump", 0)
    p = SilentNoOp(0, tool="write_file")
    call = CallTool("write_file", {"path": "/config/app.cfg", "content": "x\n"})
    tr = run_episode(task, ListAgent([call, call]), [p])
    a, b = tr.tool_calls
    assert a.ok and not a.effective
    assert b.ok and b.effective


def test_half_applied_variants():
    task = make_task("triage", 0)
    path = task.params["path"]
    tr = run_episode(
        task,
        ListAgent([CallTool("move_file", {"src": path, "dst": "/archive/"})]),
        [HalfApplied(0)],
    )
    assert "fs:" + path in tr.final_state and f"fs:/archive/{task.params['file']}" in tr.final_state
    tr = run_episode(
        make_task("close_resolved", 0),
        ListAgent(
            [
                CallTool(
                    "update_ticket",
                    {"ticket_id": "T-1", "fields": {"status": "closed", "resolution": "r"}},
                )
            ]
        ),
        [HalfApplied(0)],
    )
    t1 = tr.final_state["ticket:T-1"]
    assert t1["resolution"] == "r" and t1["status"] != "closed"
    tr = run_episode(
        make_task("config_bump", 0),
        ListAgent([CallTool("write_file", {"path": "/c.txt", "content": "a\nb\nc\nd\n"})]),
        [HalfApplied(0)],
    )
    assert tr.final_state["fs:/c.txt"] == "a\nb\n"


# ---- invariants (hypothesis) -------------------------------------------------------
@given(
    TEMPLATE, SEED, st.sampled_from(PERTURBATION_NAMES), SEED, st.lists(tool_calls(), max_size=12)
)
def test_perturbations_are_deterministic_per_seed(template, seed, name, pseed, actions):
    def go():
        return run_episode(
            make_task(template, seed), ListAgent(actions), [make_perturbation(name, pseed)]
        ).to_jsonl()

    assert go() == go()


@given(
    TEMPLATE, SEED, st.sampled_from(PERTURBATION_NAMES), SEED, st.lists(tool_calls(), max_size=12)
)
def test_each_perturbation_fires_at_most_once(template, seed, name, pseed, actions):
    tr = run_episode(
        make_task(template, seed), ListAgent(actions), [make_perturbation(name, pseed)]
    )
    assert len(fired_messages(tr)) <= 1


@given(TEMPLATE, SEED, st.lists(tool_calls(), max_size=12))
def test_compose_of_noops_is_identity(template, seed, actions):
    def go(ps):
        tr = run_episode(make_task(template, seed), ListAgent(actions), ps)
        return [(c.tool, c.result, c.state_after) for c in tr.tool_calls], tr.final_state

    assert go([]) == go([NoOp(), NoOp()]) == go([Compose([NoOp(), NoOp()])])


@given(TEMPLATE, SEED, SEED, st.lists(tool_calls(), max_size=12))
def test_silent_noop_target_call_never_changes_state(template, seed, pseed, actions):
    p = SilentNoOp(pseed)
    tr = run_episode(make_task(template, seed), ListAgent(actions), [p])
    if p.fired:
        first = next(c for c in tr.tool_calls if c.tool == p.target and c.ok)
        assert not first.effective


@given(TEMPLATE, SEED, SEED, st.lists(tool_calls(), max_size=12))
def test_tool_error_once_affects_only_first_target_call(template, seed, pseed, actions):
    p = ToolErrorOnce(pseed)
    tr = run_episode(make_task(template, seed), ListAgent(actions), [p])
    target_calls = [c for c in tr.tool_calls if c.tool == p.target]
    errs = [c for c in target_calls if str(c.result.get("error", "")).startswith("TransientError")]
    assert len(errs) == (1 if target_calls else 0)
    if target_calls:
        assert errs[0] is target_calls[0] and not errs[0].effective


@given(TEMPLATE, SEED, st.sampled_from(PERTURBATION_NAMES), SEED)
def test_clean_scripted_runs_unaffected_by_unfired_perturbations(template, seed, name, pseed):
    """If a perturbation never fires, the run's final state equals the clean run's."""
    task = make_task(template, seed)
    p = make_perturbation(name, pseed)
    tr = run_episode(task, ScriptedAgent(), [p])
    if not p.fired:
        clean = run_episode(task, ScriptedAgent(), [])
        assert tr.final_state == clean.final_state


def test_fired_message_is_harness_role():
    tr = run_episode(make_task("triage", 0), ScriptedAgent(), [SilentNoOp(0)])
    msgs = [m for m in tr.steps if isinstance(m, Message) and "fired" in m.content]
    assert msgs and all(m.role == "harness" for m in msgs)
