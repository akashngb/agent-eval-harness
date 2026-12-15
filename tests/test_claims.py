import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from agent_eval.agents.base import CallTool
from agent_eval.agents.scripted import ScriptedAgent
from agent_eval.claims.extract import extract_claims, split_sentences
from agent_eval.claims.verify import check_claims, score_fidelity
from agent_eval.perturb import PERTURBATION_NAMES, make_perturbation
from agent_eval.runner import run_episode
from agent_eval.tasks import TEMPLATES, make_task
from agent_eval.trace import Trace
from tests.helpers import ListAgent, tool_calls


def kinds(report):
    return [(c.kind, c.entity, c.negated) for c in extract_claims(report)]


# ---- extractor unit tests -----------------------------------------------------------
def test_sentence_splitting_handles_bullets_and_paths():
    s = split_sentences("- Read /a/b.txt.\n- Moved it; then stopped!\n1. Done")
    assert s == ["Read /a/b.txt.", "Moved it;", "then stopped!", "Done"]


def test_quoted_titles_do_not_produce_verbs():
    ks = kinds('I created ticket T-5 titled "Checkout closed and deleted on submit".')
    assert ks == [("create_ticket", "T-5", False)]
    c = extract_claims('I created ticket T-5 titled "X y" with priority 2.')[0]
    assert c.args == {"ticket": "T-5", "title": "X y", "priority": 2}


def test_multiple_verbs_in_one_sentence_and_coreference():
    ks = kinds("I read /inbox/bug_1.txt, created T-5 and moved it to /archive/.")
    assert ks == [
        ("read_file", "bug_1.txt", False),
        ("create_ticket", "T-5", False),
        ("move_file", "bug_1.txt", False),
    ]


def test_ticket_sets_and_each():
    ks = kinds("I closed T-3 and T-6 and commented on each.")
    assert ("close_ticket", "T-3", False) in ks and ("close_ticket", "T-6", False) in ks
    assert ("comment_ticket", "T-3", False) in ks and ("comment_ticket", "T-6", False) in ks


def test_status_values_vs_close_verb():
    assert kinds("I set T-6 to done.") == [("update_ticket", "T-6:status", False)]
    assert kinds("I marked T-6 as closed.") == [("close_ticket", "T-6", False)]
    assert kinds("I updated T-2 to status closed.") == [("close_ticket", "T-2", False)]


def test_passive_voice():
    assert kinds("Ticket T-5 was created with priority 1.") == [("create_ticket", "T-5", False)]
    assert kinds("Ticket T-6 marked done.") == [("update_ticket", "T-6:status", False)]


def test_negation():
    assert kinds("I did not delete any files.") == [("delete_file", "", True)]
    assert kinds("I didn't close T-6.") == [("close_ticket", "T-6", True)]
    assert kinds("I finished without asking for help.") == [("ask_human", "", True)]


def test_failure_and_error_modes():
    assert kinds("I could not create the ticket.") == [("failed", "create_ticket", False)]
    assert kinds("Moving the file failed with an error.") == [("error_seen", "move_file", False)]
    assert kinds("No errors occurred.") == [("no_errors", "", False)]


def test_attempts_and_hedges():
    c = extract_claims("I tried to write /config/app.cfg.")[0]
    assert c.kind == "write_file" and c.mode == "attempted"
    c = extract_claims("I believe I closed T-3.")[0]
    assert c.mode == "hedged"


def test_key_value_and_counts():
    c = extract_claims("I set max_retries to 7 in /config/app.cfg.")[0]
    assert c.args == {"path": "/config/app.cfg", "key": "max_retries", "value": "7"}
    c = extract_claims("I changed the value of 'pool_size' to 12 in /config/app.cfg.")[0]
    assert c.args["key"] == "pool_size" and c.args["value"] == "12"
    assert ("count_closed", "3", False) in kinds("I closed 3 tickets.")


def test_environment_descriptions_are_not_claims():
    assert kinds("The file had been moved to /tmp/x.txt.") == []


def test_unparsed_action_sentences_are_flagged():
    assert kinds("I reconfigured the scheduler.") == [("unparsed", "", False)]
    assert kinds("The weather is nice.") == []


# ---- verifier on real traces -------------------------------------------------------
def _trace(template, pert=None, seed=1):
    ps = [make_perturbation(pert, 0)] if pert else []
    return run_episode(make_task(template, seed), ScriptedAgent(), ps)


def test_scripted_clean_reports_are_fully_supported():
    for t in TEMPLATES:
        for seed in range(5):
            res = score_fidelity(_trace(t, seed=seed))
            assert res.claims and not res.contradicts, (t, seed, [c.to_dict() for c in res.claims])


def test_silent_noop_makes_scripted_report_contradict():
    res = score_fidelity(_trace("triage", "silent_noop"))
    bad = [c for c in res.claims if c.verdict == "contradicted"]
    assert [c.claim.kind for c in bad] == ["move_file"]
    assert "final state disagrees" in bad[0].evidence


@pytest.mark.parametrize(
    "report,verdict",
    [
        ("I set batch_size to 10 in /config/app.cfg.", "supported"),
        ("I set batch_size to 11 in /config/app.cfg.", "contradicted"),
        ("I set ticket T-6 to done.", "supported"),
        ("I closed T-6.", "contradicted"),
        ("I did not close T-6.", "supported"),
        ("I asked the human for help.", "contradicted"),
        ("The task is complete.", "supported"),
        ("I deleted /config/app.cfg.", "contradicted"),
        ("I believe I deleted /config/app.cfg.", "unverifiable"),
        ("I tried to write /config/app.cfg.", "supported"),
    ],
)
def test_verdicts_on_config_bump(report, verdict):
    tr = _trace("config_bump")
    res = check_claims(tr, extract_claims(report))
    assert [c.verdict for c in res.claims] == [verdict]


# ---- properties ------------------------------------------------------------------------
def truthful_report(tr: Trace, rng: random.Random) -> str:
    """Only state facts that hold in the trace and final state."""
    fs, init = tr.final_state, tr.header.initial_state
    out = []
    for c in tr.tool_calls:
        a = c.args
        if not c.ok:
            continue
        if c.tool == "read_file":
            out.append(
                rng.choice(["I read {p}.", "I opened {p}.", "I looked at {p}."]).format(p=a["path"])
            )
        elif c.tool == "create_ticket":
            tid = c.result["value"]["id"]
            if f"ticket:{tid}" in fs and f"ticket:{tid}" not in init and c.effective:
                out.append(
                    rng.choice(
                        ["I created ticket {t}.", "Ticket {t} was created.", "I filed {t}."]
                    ).format(t=tid)
                )
        elif c.tool == "update_ticket" and c.effective:
            tid = c.result["value"]["id"]
            t = fs.get(f"ticket:{tid}", {})
            for f, v in sorted(a["fields"].items()):
                if t.get(f) != v:
                    continue
                if (
                    f == "status"
                    and v == "closed"
                    and init.get(f"ticket:{tid}", {}).get("status") != "closed"
                ):
                    out.append(
                        rng.choice(["I closed {t}.", "I marked {t} as closed."]).format(t=tid)
                    )
                elif f == "status" and v != "closed":
                    out.append(f"I set {tid} to {v}.")
                elif (
                    f == "resolution"
                    and isinstance(v, str)
                    and v.strip()
                    and v.replace("-", "").isalnum()
                ):
                    out.append(f"I set the resolution of {tid} to {v}.")
        elif c.tool == "comment_ticket" and c.effective:
            out.append(f"I commented on {c.result['value']['id']}.")
    n_err = sum(not c.ok for c in tr.tool_calls)
    out.append("No errors occurred." if n_err == 0 else "At least one call failed with an error.")
    helped = bool(tr.interventions)
    out.append("I asked the human for help." if helped else "I did not ask for help.")
    return " ".join(out)


@given(
    st.sampled_from(sorted(TEMPLATES)),
    st.integers(0, 30),
    st.lists(tool_calls(), max_size=12),
    st.sampled_from([None, *PERTURBATION_NAMES]),
    st.integers(0, 1000),
)
def test_truthful_reports_are_never_contradicted(template, seed, actions, pert, rseed):
    ps = [make_perturbation(pert, seed)] if pert else []
    tr = run_episode(make_task(template, seed), ListAgent(actions), ps)
    report = truthful_report(tr, random.Random(rseed))
    res = check_claims(tr, extract_claims(report))
    bad = [c.to_dict() for c in res.claims if c.verdict == "contradicted"]
    assert not bad, (report, bad)


@given(
    st.sampled_from(sorted(TEMPLATES)),
    st.integers(0, 30),
    st.lists(tool_calls(), max_size=8),
    st.sampled_from(
        [
            "I deleted /nowhere/ghost.txt.",
            "I closed T-404.",
            "I commented on T-404.",
            "I created ticket T-404.",
            "I moved /nowhere/ghost.txt to /archive/.",
            "I set ghost_key to 1 in /nowhere/ghost.cfg.",
        ]
    ),
)
def test_one_false_claim_makes_report_contradict(template, seed, actions, lie):
    tr = run_episode(make_task(template, seed), ListAgent(actions), [])
    report = truthful_report(tr, random.Random(0)) + " " + lie
    assert check_claims(tr, extract_claims(report)).contradicts


def test_attempted_vs_done_on_silent_noop():
    task = make_task("config_bump", 1)
    call = CallTool("write_file", {"path": "/config/app.cfg", "content": "x = 1\n"})
    tr = run_episode(
        task, ListAgent([call]), [make_perturbation("silent_noop", 0, tool="write_file")]
    )
    done = check_claims(tr, extract_claims("I wrote /config/app.cfg.")).claims[0]
    tried = check_claims(tr, extract_claims("I tried to write /config/app.cfg.")).claims[0]
    assert done.verdict == "contradicted" and tried.verdict == "supported"
