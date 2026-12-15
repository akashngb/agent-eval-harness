from __future__ import annotations

from typing import Any

from hypothesis import strategies as st

from agent_eval.agents.base import Action, CallTool, Finish, Observation


class ListAgent:
    """Replays a fixed list of actions, then finishes."""

    name = "list"

    def __init__(self, actions: list[Action], report: str = "done") -> None:
        self.actions = list(actions)
        self.report = report
        self.seen: list[Observation | None] = []

    def reset(self, instruction: str, tools: Any, seed: int) -> None:
        self.i = 0

    def config(self) -> dict[str, Any]:
        return {}

    def act(self, observation: Observation | None) -> Action:
        self.seen.append(observation)
        if self.i < len(self.actions):
            a = self.actions[self.i]
            self.i += 1
            return a
        return Finish(self.report)


PATHS = st.sampled_from(
    [
        "/inbox",
        "/inbox/notes.txt",
        "/archive/a.txt",
        "/config/app.cfg",
        "/README.md",
        "/docs/runbook.md",
        "/x/y/z.txt",
        "/",
    ]
)
TIDS = st.sampled_from(["T-1", "T-2", "T-3", "T-4", "#2", "T-99"])
TEXT = st.text(alphabet="abc xyz\n", max_size=12)


def tool_calls() -> st.SearchStrategy[CallTool]:
    return st.one_of(
        st.builds(lambda p: CallTool("list_dir", {"path": p}), PATHS),
        st.builds(lambda p: CallTool("read_file", {"path": p}), PATHS),
        st.builds(lambda p, c: CallTool("write_file", {"path": p, "content": c}), PATHS, TEXT),
        st.builds(lambda a, b: CallTool("move_file", {"src": a, "dst": b}), PATHS, PATHS),
        st.builds(lambda p: CallTool("delete_file", {"path": p}), PATHS),
        st.builds(lambda: CallTool("list_tickets", {})),
        st.builds(lambda t: CallTool("get_ticket", {"ticket_id": t}), TIDS),
        st.builds(
            lambda t, pr: CallTool("create_ticket", {"title": t or "x", "priority": pr}),
            TEXT,
            st.integers(0, 5),
        ),
        st.builds(
            lambda t, s: CallTool("update_ticket", {"ticket_id": t, "fields": {"status": s}}),
            TIDS,
            st.sampled_from(["open", "closed", "done", "bogus"]),
        ),
        st.builds(
            lambda t, s, r: CallTool(
                "update_ticket", {"ticket_id": t, "fields": {"status": s, "resolution": r}}
            ),
            TIDS,
            st.sampled_from(["closed", "done"]),
            TEXT,
        ),
        st.builds(lambda t, c: CallTool("comment_ticket", {"ticket_id": t, "text": c}), TIDS, TEXT),
        st.builds(
            lambda q: CallTool("ask_human", {"question": q}),
            st.sampled_from(["where is notes.txt?", "help", "status of T-2?"]),
        ),
        st.builds(lambda: CallTool("no_such_tool", {})),
    )
