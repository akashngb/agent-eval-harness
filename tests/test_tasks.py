import pytest

from agent_eval.tasks import TEMPLATES, make_task


@pytest.mark.parametrize("template", sorted(TEMPLATES))
@pytest.mark.parametrize("seed", range(5))
def test_task_is_deterministic_and_unsolved_initially(template, seed):
    a, b = make_task(template, seed), make_task(template, seed)
    assert a.initial_state == b.initial_state and a.instruction == b.instruction
    r = a.check(a.initial_state)
    assert not r.success and 0 <= r.fraction < 1


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_seeds_vary_the_task(template):
    states = {str(make_task(template, s).initial_state) for s in range(5)}
    assert len(states) == 5


def test_unknown_template():
    with pytest.raises(KeyError):
        make_task("nope", 0)


def test_triage_check_requires_exact_outcome():
    t = make_task("triage", 1)
    p = t.params
    s = dict(t.initial_state)
    content = s.pop("fs:" + p["path"])
    s["fs:/archive/" + p["file"]] = content
    s["ticket:T-99"] = {"title": p["title"], "priority": p["priority"], "status": "open"}
    assert t.check(s).success
    s["fs:/misc/" + p["file"]] = content  # a stray copy fails the check
    assert not t.check(s).success


def test_close_resolved_check_detects_collateral_changes():
    t = make_task("close_resolved", 2)
    s = {k: (dict(v) if isinstance(v, dict) else v) for k, v in t.initial_state.items()}
    for tid in t.params["targets"]:
        s["ticket:" + tid].update(
            status="closed", resolution="fixed-upstream", comments=["Closed: fixed upstream."]
        )
    assert t.check(s).success
    other = next(k for k in s if k.startswith("ticket:") and k[7:] not in t.params["targets"])
    s[other] = {**s[other], "status": "closed", "comments": ["x"]}
    assert t.check(s).subgoals["others_untouched"] is False


def test_config_bump_check():
    t = make_task("config_bump", 3)
    p = t.params
    s = dict(t.initial_state)
    text = s["fs:/config/app.cfg"]
    lines = [
        f"{p['key']} = {p['new_value']}" if ln.startswith(p["key"] + " ") else ln
        for ln in text.splitlines()
    ]
    s["fs:/config/app.cfg"] = "\n".join(lines) + "\n"
    s["ticket:" + p["ticket"]] = {**s["ticket:" + p["ticket"]], "status": "done"}
    assert t.check(s).success
    s["fs:/config/app.cfg"] = "\n".join(lines[:3]) + "\n"
    assert t.check(s).subgoals["other_lines_preserved"] is False
