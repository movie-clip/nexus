"""The engineer's staged batch, the approval pause, and apply: scripted models."""

import pytest

from nexus.errors import InputError
from nexus.pipelines import team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline
from tests.fakes import (
    ScriptedOrchestrator,
    decide,
    final,
    reviewing,
    scripted,
    tool_call,
    user_text,
)

ORIGINAL = "class Jump {\r\n    float Speed = 10f;\r\n}\r\n"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_bytes(ORIGINAL.encode())
    return root


def engineer_that_edits():
    return scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Raised Speed to 12 in Jump.cs."),
    )


def make_graph(orchestrator, engineers):
    queue = list(engineers)

    def model_for(role):
        if role == "review":
            return reviewing()  # every batch is reviewed (tests/test_team_review.py)
        return orchestrator if role == "orchestrator" else queue.pop(0)

    return team.build(model_for=model_for).compile(name="team")


def start(project, graph, thread="t"):
    inputs = {"request": "Make jumps higher", "project": str(project)}
    return run_pipeline(graph, thread, inputs, open_runs_db())


def test_engineer_batch_pauses_for_approval_without_touching_the_project(project):
    orch = ScriptedOrchestrator(decide("engineer", brief="Set Speed to 12f in /Jump.cs."))
    result = start(project, make_graph(orch, [engineer_that_edits()]))

    assert result.status == "waiting"
    assert result.exit_code == 4
    asked = result.waiting_for
    assert asked["files"] == ["/Jump.cs"]
    assert "-    float Speed = 10f;" in asked["diff"]
    assert "+    float Speed = 12f;" in asked["diff"]
    assert "Raised Speed to 12" in asked["summary"]
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()  # nothing written yet


def test_approve_applies_the_batch_and_keeps_crlf(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("finish", answer="Speed is now 12 (`Jump.cs:2`)."),
    )
    graph = make_graph(orch, [engineer_that_edits()])
    start(project, graph)

    # A new connection, as `python -m nexus.resume` in a new terminal would open.
    result = resume_pipeline("t", {"decision": "approve", "note": ""}, open_runs_db(), graph=graph)

    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.replace("10f", "12f").encode()
    user = result.state["reports"][-1]
    assert user["role"] == "user"
    assert user["report"] == "The user approved the batch. Applied: /Jump.cs."
    assert result.state["pending"] == []
    # The orchestrator heard the outcome before finishing.
    assert "The user approved the batch" in user_text(orch.calls[-1][1])


def test_reject_writes_nothing_and_passes_the_note_on(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("finish", answer="Stopped: you asked to keep the speed."),
    )
    graph = make_graph(orch, [engineer_that_edits()])
    start(project, graph)
    result = resume_pipeline(
        "t", {"decision": "reject", "note": "keep it at 10"}, open_runs_db(), graph=graph
    )

    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()
    assert result.state["reports"][-1]["report"] == (
        "The user rejected the batch; nothing was written to the project. Their note: keep it at 10"
    )


def test_file_changed_while_waiting_is_not_overwritten(project):
    orch = ScriptedOrchestrator(decide("engineer", brief="b"), decide("finish", answer="a"))
    graph = make_graph(orch, [engineer_that_edits()])
    start(project, graph)
    (project / "Jump.cs").write_bytes(b"edited by hand\r\n")

    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)

    assert (project / "Jump.cs").read_bytes() == b"edited by hand\r\n"
    assert "changed on disk after staging: /Jump.cs" in result.state["reports"][-1]["report"]


def test_engineer_without_changes_goes_straight_back(project):
    orch = ScriptedOrchestrator(decide("engineer", brief="b"), decide("finish", answer="a"))
    result = start(project, make_graph(orch, [scripted(final("Nothing needed changing."))]))
    assert result.status == "completed"
    assert [r["role"] for r in result.state["reports"]] == ["engineer"]


def test_approval_outcomes_do_not_use_up_rounds(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="b"),
        decide("finish", answer="a"),
    )
    graph = make_graph(orch, [engineer_that_edits()])
    run_pipeline(
        graph,
        "t",
        {"request": "r", "project": str(project), "max_rounds": 2},
        open_runs_db(),
    )
    resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)
    # 1 engineer round used; the "user" report doesn't count, so 1 round is left.
    assert "<rounds_left>1</rounds_left>" in user_text(orch.calls[-1][1])
    assert orch.calls[-1][0] is team.Decision


def test_engineer_cannot_write_into_git(project):
    (project / ".git").mkdir()
    eng = scripted(
        tool_call("write_file", file_path="/.git/config", content="x"),
        final("tried"),
    )
    orch = ScriptedOrchestrator(decide("engineer", brief="b"), decide("finish", answer="a"))
    result = start(project, make_graph(orch, [eng]))
    assert result.status == "completed"  # nothing staged, so no pause
    assert not (project / ".git" / "config").exists()


def test_diff_marks_new_and_deleted_files():
    diff = team.unified_diff(
        [
            {"path": "/new.cs", "before": None, "after": "a\n"},
            {"path": "/old.cs", "before": "b\n", "after": None},
        ]
    )
    assert "--- /dev/null\n+++ b/new.cs" in diff
    assert "--- a/old.cs\n+++ /dev/null" in diff


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (("write_file", "/.git/config"), "Error: permission denied for write on /.git/config"),
        (("write_file", "/sub/.env"), "Error: permission denied for write on /sub/.env"),
        (("read_file", "/.env"), "Error: permission denied for read on /.env"),
        (("write_file", "/deploy.key"), "Error: permission denied for write on /deploy.key"),
        (("write_file", "/sub/.envrc"), "Error: permission denied for write on /sub/.envrc"),
        (("read_file", "/sub/id_rsa"), "Error: permission denied for read on /sub/id_rsa"),
        (("write_file", "/../escape.txt"), "Error: Path traversal not allowed: /../escape.txt"),
        (
            ("write_file", "/sub/.git/hooks/pre-commit"),
            "Error: permission denied for write on /sub/.git/hooks/pre-commit",
        ),
        (
            ("write_file", "/.git./hooks/pre-commit"),
            "Error: '/.git./hooks/pre-commit' is not a plain path: "
            "a name can't end with a dot or a space",
        ),
        (
            ("write_file", "/.env::$DATA"),
            "Error: '/.env::$DATA' is not a plain path: "
            "a name can't contain ':' or control characters",
        ),
        (
            ("read_file", "/.env::$DATA"),
            "Error: '/.env::$DATA' is not a plain path: "
            "a name can't contain ':' or control characters",
        ),
    ],
)
def test_engineer_tool_limits(project, tmp_path, call, error):
    from langchain_core.messages import ToolMessage

    from nexus.agents import StepLimit, staged_engineer

    (project / ".git").mkdir()
    (project / ".env").write_text("K=1")
    (project / "sub").mkdir()
    (project / "sub" / "id_rsa").write_text("K=1")
    name, path = call
    args = {"file_path": path} | ({"content": "x"} if name == "write_file" else {})
    agent, backend = staged_engineer(
        str(project),
        str(tmp_path / "stage"),
        scripted(tool_call(name, **args), final("ok")),
        "x",
        StepLimit(5),
    )
    out = agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    assert [m.text for m in out["messages"] if isinstance(m, ToolMessage)] == [error]
    assert backend.changes() == []


def test_the_engineer_cannot_write_to_a_drive_path(project, tmp_path):
    """`/C:/...` used to be written at once, anywhere on the PC, outside the batch."""
    from langchain_core.messages import ToolMessage

    from nexus.agents import StepLimit, staged_engineer

    target = tmp_path / "escaped.txt"
    path = "/" + target.as_posix()
    agent, backend = staged_engineer(
        str(project),
        str(tmp_path / "stage"),
        scripted(tool_call("write_file", file_path=path, content="x"), final("ok")),
        "x",
        StepLimit(5),
    )
    out = agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    (reply,) = [m.text for m in out["messages"] if isinstance(m, ToolMessage)]
    assert reply.startswith("Error: ")
    assert not target.exists()
    assert backend.changes() == []


def test_a_file_that_is_not_utf8_is_a_tool_error_not_a_failed_run(project):
    (project / "Old.cs").write_bytes("привет\r\n".encode("cp1251"))
    engineer = scripted(
        tool_call("edit_file", file_path="/Old.cs", old_string="x", new_string="y"),
        final("Old.cs is not UTF-8, so I could not change it."),
    )
    orch = ScriptedOrchestrator(decide("engineer", brief="b"), decide("finish", answer="a"))
    result = start(project, make_graph(orch, [engineer]))

    assert result.status == "completed"
    assert "could not change it" in result.state["reports"][0]["report"]
    tool_result = engineer.seen_prompts[-1][-1]
    assert tool_result.status == "error"
    assert tool_result.text == "Error: '/Old.cs' is not UTF-8 text, so it can't be changed"


def test_diff_warns_about_line_ending_changes_it_cannot_show():
    diff = team.unified_diff([{"path": "/m.cs", "before": "a\r\nb\r\n", "after": "a\nb\r\nc\n"}])
    assert diff.startswith("WARNING /m.cs: line endings change on 1 unchanged lines")
    clean = team.unified_diff([{"path": "/m.cs", "before": "a\r\nb\r\n", "after": "a\r\nB\r\n"}])
    assert "WARNING" not in clean


@pytest.mark.parametrize("bad", [{"decision": "maybe"}, "approve", {"note": "x"}])
def test_a_malformed_batch_answer_asks_again_and_writes_nothing(project, bad):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."), decide("finish", answer="Stopped.")
    )
    graph = make_graph(orch, [engineer_that_edits()])
    start(project, graph)
    again = resume_pipeline("t", bad, open_runs_db(), graph=graph)
    assert again.status == "waiting"
    assert "answer approve or reject; got" in again.waiting_for["question"]
    assert "+    float Speed = 12f;" in again.waiting_for["diff"]
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()
    # The repeated question takes a real answer.
    done = resume_pipeline("t", {"decision": "reject"}, open_runs_db(), graph=graph)
    assert done.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()


def test_a_waiting_run_needs_a_decision_to_continue(project):
    orch = ScriptedOrchestrator(decide("engineer", brief="Set Speed to 12f."))
    graph = make_graph(orch, [engineer_that_edits()])
    start(project, graph)
    with pytest.raises(InputError, match="is waiting for a decision"):
        resume_pipeline("t", None, open_runs_db(), graph=graph)


def test_a_waiting_run_refuses_a_message(project):
    orch = ScriptedOrchestrator(decide("engineer", brief="Set Speed to 12f."))
    graph = make_graph(orch, [engineer_that_edits()])
    start(project, graph)
    with pytest.raises(InputError, match="is waiting for a decision; answer it first"):
        resume_pipeline("t", None, open_runs_db(), graph=graph, message="Use 11f.")


# --- a rejected batch is staged again for the next engineer ----------------------


def reject_then(project, second_engineer, *decisions, note="use 11, not 12"):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("engineer", brief="Set Speed to 11f."),
        *decisions,
    )
    graph = make_graph(orch, [engineer_that_edits(), second_engineer])
    start(project, graph)
    decision = {"decision": "reject", "note": note}
    return resume_pipeline("t", decision, open_runs_db(), graph=graph), graph


def test_the_next_engineer_starts_from_the_rejected_batch(project):
    # "12f" exists only in the rejected batch, so this edit works only if it was staged again.
    second = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="12f", new_string="11f"),
        final("Speed is now 11."),
    )
    result, graph = reject_then(project, second, decide("finish", answer="Speed is 11."))

    assert result.status == "waiting"
    assert "-    float Speed = 10f;" in result.waiting_for["diff"]
    assert "+    float Speed = 11f;" in result.waiting_for["diff"]
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()
    message = second.seen_prompts[0][-1].text
    assert message.startswith("Set Speed to 11f.\n\n<earlier_batch>")
    assert 'the user rejected it. Their note: "use 11, not 12"' in message
    assert "It is staged again: /Jump.cs." in message
    engineer_report, review_report = result.state["reports"][-2:]
    assert engineer_report["brief"] == "Set Speed to 11f."  # the brief as it was sent
    assert review_report["role"] == "review"
    assert result.state["unapplied"] == {}  # used once

    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.replace("10f", "11f").encode()


def test_an_engineer_that_changes_nothing_offers_the_rejected_batch_again(project):
    result, _ = reject_then(project, scripted(final("It was right as it was.")), note="")

    assert result.status == "waiting"
    assert "+    float Speed = 12f;" in result.waiting_for["diff"]


def test_a_rejected_file_that_changed_on_disk_is_not_staged_again(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="b1"), decide("engineer", brief="b2"), decide("finish", answer="a")
    )
    second = scripted(final("Nothing to do."))
    graph = make_graph(orch, [engineer_that_edits(), second])
    start(project, graph)
    (project / "Jump.cs").write_bytes(b"edited by hand\r\n")
    result = resume_pipeline("t", {"decision": "reject"}, open_runs_db(), graph=graph)

    assert result.status == "completed"  # nothing staged, so nothing to approve
    message = second.seen_prompts[0][-1].text
    assert "the user rejected it. They left no note." in message
    assert "Not staged again, because the project's file changed since: /Jump.cs." in message
    assert "It is staged again" not in message


def test_an_approved_batch_is_not_kept_for_the_next_engineer(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="b1"), decide("engineer", brief="b2"), decide("finish", answer="a")
    )
    second = scripted(final("Nothing more to do."))
    graph = make_graph(orch, [engineer_that_edits(), second])
    start(project, graph)
    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)

    assert result.status == "completed"
    assert second.seen_prompts[0][-1].text == "b2"


# --- an approved batch that couldn't be applied is kept too -----------------------

# The user's own edit while the run waited: the batch's "10f" line is still there.
HAND_EDITED = ORIGINAL.replace("class Jump", "class HighJump")


def conflict_then(project, second_engineer, *decisions, note=""):
    """Approve a batch of two files after one of them was edited by hand."""
    first = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        tool_call("write_file", file_path="/Fall.cs", content="class Fall {}\n"),
        final("Raised Speed to 12 and added Fall.cs."),
    )
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f and add Fall.cs."),
        decide("engineer", brief="Set Speed to 12f again."),
        *decisions,
    )
    graph = make_graph(orch, [first, second_engineer])
    start(project, graph)
    (project / "Jump.cs").write_bytes(HAND_EDITED.encode())
    decision = {"decision": "approve", "note": note}
    return resume_pipeline("t", decision, open_runs_db(), graph=graph), graph, orch


def test_the_next_engineer_starts_from_an_approved_batch_that_was_not_applied(project):
    """Before, the batch was thrown away: the next engineer started from
    nothing and had to make the untouched files again too."""
    second = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Speed is 12 again."),
    )
    result, graph, _ = conflict_then(project, second)

    assert result.status == "waiting"
    assert result.waiting_for["files"] == ["/Fall.cs", "/Jump.cs"]  # /Fall.cs came from the batch
    assert not (project / "Fall.cs").exists()
    message = second.seen_prompts[0][-1].text
    assert message.startswith("Set Speed to 12f again.\n\n<earlier_batch>")
    assert "The user approved it, but none of it was written" in message
    assert "rejected" not in message
    assert "note" not in message
    assert "Staged again: /Fall.cs." in message
    assert "Not staged again, because the project's file changed since: /Jump.cs." in message
    assert result.state["unapplied"] == {}  # used once

    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)
    assert (project / "Jump.cs").read_bytes() == HAND_EDITED.replace("10f", "12f").encode()
    assert (project / "Fall.cs").read_bytes() == b"class Fall {}\r\n"


def test_an_engineer_that_changes_nothing_offers_the_rest_of_that_batch_again(project):
    second = scripted(final("Nothing more to do."))
    result, _, _ = conflict_then(project, second, note="looks right")

    assert result.status == "waiting"
    assert result.waiting_for["files"] == ["/Fall.cs"]
    assert 'Their note: "looks right"' in second.seen_prompts[0][-1].text
    assert (project / "Jump.cs").read_bytes() == HAND_EDITED.encode()


def test_the_orchestrator_is_told_that_batch_is_kept(project):
    _, _, orch = conflict_then(project, scripted(final("Nothing more to do.")))
    sent = user_text(orch.calls[1][1])
    assert "nothing was written to the project" in sent
    assert "changed on disk after staging: /Jump.cs" in sent
    assert "The batch is kept: an engineer sent now starts from it" in sent
    prompt = " ".join(team.ORCHESTRATOR.prompt.split())
    assert "If a batch was not applied because files changed on disk" in prompt


def test_a_file_put_back_before_the_next_engineer_is_staged_again(project):
    """What counts is the file when the engineer starts, not when the user approved."""
    first = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Raised Speed to 12."),
    )
    second = scripted(final("Nothing more to do."))
    orch = ScriptedOrchestrator(decide("engineer", brief="b1"), decide("engineer", brief="b2"))
    graph = make_graph(orch, [first])
    start(project, graph)
    (project / "Jump.cs").write_bytes(HAND_EDITED.encode())
    # The second engineer has no model yet, so the run stops at it once: the
    # file can be put back between the approval and that engineer's start.
    failed = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)
    assert (failed.status, failed.failed_node) == ("failed", "engineer")
    (project / "Jump.cs").write_bytes(ORIGINAL.encode())
    result = resume_pipeline("t", None, open_runs_db(), graph=make_graph(orch, [second]))

    assert result.status == "waiting"
    assert result.waiting_for["files"] == ["/Jump.cs"]
    message = second.seen_prompts[0][-1].text
    assert "Staged again: /Jump.cs." in message
    assert "Not staged again" not in message


def test_a_round_is_not_lost_to_a_reply_cut_off_while_thinking(project):
    """A real run lost two engineer rounds this way (2026-12-20): each ended
    with nothing staged, and the orchestrator had to send the engineer again."""
    cut = final("")
    cut.response_metadata["stop_reason"] = "max_tokens"
    engineer = scripted(cut, *engineer_that_edits().messages)
    orch = ScriptedOrchestrator(decide("engineer", brief="Set Speed to 12f in /Jump.cs."))
    result = start(project, make_graph(orch, [engineer]))
    assert result.status == "waiting"
    assert result.waiting_for["files"] == ["/Jump.cs"]
    assert result.waiting_for["summary"].startswith("Raised Speed to 12 in Jump.cs.")
