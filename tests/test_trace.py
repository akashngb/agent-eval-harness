import copy
import dataclasses
import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from agent_eval.perturb import PERTURBATION_NAMES, make_perturbation
from agent_eval.runner import run_episode
from agent_eval.tasks import TEMPLATES, make_task
from agent_eval.trace import (
    End,
    Final,
    Message,
    ToolCallRecord,
    Trace,
    TraceError,
    record_from_dict,
    state_diff,
    state_hash,
    validate_trace,
)
from tests.helpers import ListAgent, tool_calls

TEMPLATE = st.sampled_from(sorted(TEMPLATES))
SEED = st.integers(0, 50)
PERT = st.sampled_from([None, *PERTURBATION_NAMES])


def _run(template, seed, actions, pert=None, pseed=0):
    ps = [make_perturbation(pert, pseed)] if pert else []
    return run_episode(make_task(template, seed), ListAgent(actions), ps)


@given(TEMPLATE, SEED, st.lists(tool_calls(), max_size=15), PERT, SEED)
def test_any_call_sequence_yields_a_valid_roundtripping_trace(template, seed, actions, pert, ps):
    tr = _run(template, seed, actions, pert, ps)
    validate_trace(tr)
    text = tr.to_jsonl()
    again = Trace.from_jsonl(text)
    assert again.to_jsonl() == text
    validate_trace(again)


@given(TEMPLATE, SEED, st.lists(tool_calls(), max_size=10), PERT, SEED)
def test_same_seeds_give_identical_bytes(template, seed, actions, pert, ps):
    assert (
        _run(template, seed, actions, pert, ps).to_jsonl()
        == _run(template, seed, actions, pert, ps).to_jsonl()
    )


@given(TEMPLATE, SEED, st.lists(tool_calls(), max_size=10))
def test_steps_are_monotonic_and_hashes_chain(template, seed, actions):
    tr = _run(template, seed, actions)
    assert [r.step for r in tr.steps] == list(range(len(tr.steps)))
    calls = tr.tool_calls
    for a, b in itertools.pairwise(calls):
        assert a.state_after == b.state_before


@given(st.dictionaries(st.text(max_size=5), st.integers() | st.text(max_size=5), max_size=6))
def test_hash_is_a_function_of_state_only(state):
    shuffled = dict(reversed(list(state.items())))
    assert state_hash(state) == state_hash(shuffled) == state_hash(copy.deepcopy(state))
    assert state_diff(state, shuffled) == []


def test_hash_and_diff_detect_changes():
    a = {"k": 1, "j": [1]}
    b = {"k": 1, "j": [1, 2], "n": None}
    assert state_hash(a) != state_hash(b)
    assert state_diff(a, b) == ["j", "n"]
    assert state_diff(b, a) == ["j", "n"]


def _valid_trace():
    from agent_eval.agents.base import CallTool

    return _run(
        "triage",
        0,
        [
            CallTool("list_dir", {"path": "/inbox"}),
            CallTool("write_file", {"path": "/n.txt", "content": "x"}),
        ],
    )


def test_validation_catches_tampering():
    tr = _valid_trace()
    validate_trace(tr)
    # broken step index
    bad = Trace(tr.header, [dataclasses.replace(tr.steps[0], step=5), *tr.steps[1:]], tr.end)
    with pytest.raises(TraceError, match="monotonic"):
        validate_trace(bad)
    # broken hash chain
    call = tr.tool_calls[-1]
    i = tr.steps.index(call)
    steps = list(tr.steps)
    steps[i] = dataclasses.replace(call, state_before="sha256:00")
    with pytest.raises(TraceError):
        validate_trace(Trace(tr.header, steps, tr.end))
    # tampered final state
    assert tr.end is not None
    end = End({**tr.end.final_state, "fs:/evil": "x"}, tr.end.final_state_hash, tr.end.n_steps)
    with pytest.raises(TraceError, match="final_state_hash"):
        validate_trace(Trace(tr.header, tr.steps, end))
    # changed keys inconsistent with hashes
    steps = list(tr.steps)
    steps[i] = dataclasses.replace(call, changed=[])
    with pytest.raises(TraceError, match="changed"):
        validate_trace(Trace(tr.header, steps, tr.end))
    # missing end
    with pytest.raises(TraceError, match="end"):
        validate_trace(Trace(tr.header, tr.steps, None))


def test_two_finals_rejected():
    tr = _valid_trace()
    steps = [*tr.steps, Final(len(tr.steps), "finished", "again")]
    assert tr.end is not None
    end = dataclasses.replace(tr.end, n_steps=len(steps))
    with pytest.raises(TraceError, match="more than one final"):
        validate_trace(Trace(tr.header, steps, end))


def test_parser_rejects_malformed_records():
    with pytest.raises(TraceError):
        record_from_dict({"type": "mystery"})
    with pytest.raises(TraceError):
        record_from_dict({"type": "message", "step": 0, "role": "agent"})
    with pytest.raises(TraceError):
        Trace.from_jsonl('{"type":"message","step":0,"role":"agent","content":"x"}\n')
    with pytest.raises(TraceError):
        Trace.from_jsonl("not json\n")
    text = _valid_trace().to_jsonl().replace('"schema_version":"1.0"', '"schema_version":"9"')
    with pytest.raises(TraceError, match="schema_version"):
        Trace.from_jsonl(text)


def test_trace_contents_for_a_known_run(tmp_path):
    tr = _valid_trace()
    kinds = [type(r) for r in tr.steps]
    assert kinds == [ToolCallRecord, ToolCallRecord, Final]
    w = tr.tool_calls[1]
    assert w.changed == ["fs:/n.txt"] and w.ok and w.effective
    assert tr.tool_calls[0].changed == [] and not tr.tool_calls[0].effective
    p = tmp_path / "t.jsonl"
    tr.write(p)
    assert Trace.read(p).to_jsonl() == tr.to_jsonl()
    assert tr.header.task["template"] == "triage"
    assert isinstance(tr.final, Final) and tr.final.report == "done"
    assert all(isinstance(m, Message) for m in tr.messages)
