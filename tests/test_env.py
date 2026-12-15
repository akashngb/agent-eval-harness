from agent_eval.env import ToyEnv, human_oracle

BASE = {
    "fs:/a/x.txt": "hello",
    "fs:/a/b/y.txt": "y",
    "ticket:T-1": {
        "title": "t",
        "status": "open",
        "priority": 2,
        "assignee": None,
        "tags": ["ui"],
        "resolution": None,
        "body": "",
        "comments": [],
    },
    "meta:next_ticket": 2,
}


def env() -> ToyEnv:
    return ToyEnv(BASE, oracle=human_oracle)


def test_list_dir_shows_files_and_subdirs():
    assert env().call("list_dir", {"path": "/a"}) == {"ok": True, "value": ["b/", "x.txt"]}
    assert env().call("list_dir", {"path": "/"})["value"] == ["a/"]
    assert env().call("list_dir", {"path": "/nope"})["ok"] is False


def test_read_write_move_delete():
    e = env()
    assert e.call("read_file", {"path": "/a/x.txt"})["value"] == "hello"
    assert e.call("read_file", {"path": "/a/../a/x.txt"})["value"] == "hello"
    assert e.call("write_file", {"path": "/c/z.txt", "content": "z"})["ok"]
    assert e.call("move_file", {"src": "/c/z.txt", "dst": "/a/"})["ok"]
    assert "fs:/a/z.txt" in e.state and "fs:/c/z.txt" not in e.state
    assert e.call("move_file", {"src": "/a/z.txt", "dst": "/a/x.txt"})["error"].startswith(
        "Conflict"
    )
    assert e.call("delete_file", {"path": "/a/z.txt"})["ok"]
    assert e.call("delete_file", {"path": "/a/z.txt"})["error"].startswith("NotFound")


def test_move_into_existing_directory_keeps_basename():
    e = env()
    assert e.call("move_file", {"src": "/a/x.txt", "dst": "/a/b"})["value"].endswith("/a/b/x.txt")


def test_find_file():
    assert env().call("find_file", {"name": "y.txt"})["value"] == ["/a/b/y.txt"]


def test_tickets_crud_and_validation():
    e = env()
    r = e.call("create_ticket", {"title": "New", "priority": 3})
    assert r == {"ok": True, "value": {"id": "T-2"}}
    assert e.call("create_ticket", {"title": "x", "priority": "3"})["error"].startswith("TypeError")
    assert e.call("create_ticket", {"title": "x", "priority": True})["ok"] is False
    assert e.call("update_ticket", {"ticket_id": "#2", "fields": {"status": "closed"}})["ok"]
    assert e.tickets()["T-2"]["status"] == "closed"
    assert (
        e.call("update_ticket", {"ticket_id": "T-2", "fields": {"status": "gone"}})["ok"] is False
    )
    assert e.call("update_ticket", {"ticket_id": "T-2", "fields": {"body": "x"}})["ok"] is False
    assert (
        e.call("update_ticket", {"ticket_id": "T-9", "fields": {"status": "done"}})["ok"] is False
    )
    assert e.call("comment_ticket", {"ticket_id": "t-1", "text": "hi"})["value"]["n_comments"] == 1
    assert [t["id"] for t in e.call("list_tickets", {"status": "open"})["value"]] == ["T-1"]


def test_bad_calls_are_errors_not_exceptions():
    e = env()
    assert e.call("nope", {})["error"].startswith("UnknownTool")
    assert e.call("read_file", {})["error"].startswith("BadArguments")
    assert e.call("read_file", {"path": "rel"})["error"].startswith("BadArguments")
    assert e.call("read_file", {"path": "/a/x.txt", "extra": 1})["ok"] is False
    assert e.call("list_tickets", {"status": "weird"})["ok"] is False


def test_oracle_answers_grounded_questions_only():
    e = env()
    assert (
        e.call("ask_human", {"question": "where is y.txt?"})["value"]
        == "The file y.txt is at /a/b/y.txt."
    )
    assert "open" in e.call("ask_human", {"question": "status of #1?"})["value"]
    assert "can't help" in e.call("ask_human", {"question": "what should I do?"})["value"]


def test_read_tools_do_not_change_state():
    e = env()
    h = e.hash()
    for tool, args in [
        ("list_dir", {"path": "/a"}),
        ("read_file", {"path": "/a/x.txt"}),
        ("find_file", {"name": "x.txt"}),
        ("list_tickets", {}),
        ("get_ticket", {"ticket_id": "T-1"}),
        ("ask_human", {"question": "?"}),
    ]:
        e.call(tool, args)
    assert e.hash() == h


def test_returned_values_are_copies():
    e = env()
    e.call("get_ticket", {"ticket_id": "T-1"})["value"]["tags"].append("x")
    assert e.tickets()["T-1"]["tags"] == ["ui"]
