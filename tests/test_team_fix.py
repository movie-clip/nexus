"""One fix round when the review of a staged batch finds problems.

Before, the pause showed a batch with the review's findings and the user had
to reject it to get them fixed: one more decision for something nobody needed
to decide. Now a "fix" verdict sends the engineer back to its batch once, with
the findings, and the fixed batch is reviewed again; then the user is asked,
whatever that second review says. There is never a second fix round for the
same batch, and none at all once the request's budget is spent.
Scripted models: no API calls.
"""

import json

import pytest
from langchain_core.messages import HumanMessage

from nexus import __main__ as nexus_cli
from nexus.pipelines import team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline
from tests.fakes import (
    ScriptedOrchestrator,
    decide,
    failing,
    final,
    review_reply,
    reviewing,
    scripted,
    tool_call,
    user_text,
)
from tests.test_team_review import (
    APPROVE,
    BRIEF,
    ORIGINAL,
    PROBLEM,
    REQUEST,
    engineer_that_edits,
    make_graph,
)

FIXED_FINE = "Speed is 14f, as the brief asks."
STILL_WRONG = "`/Jump.cs`: `float Speed = 13f;` is still not the 14f the brief asks for."
FIX_REPORT = "Speed is now 14 in Jump.cs, as the review asked."


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_bytes(ORIGINAL.encode())
    return root


def fixer(new="14f", report=FIX_REPORT, **usage):
    """An engineer's model for the fix round: "12f" exists only in the first
    batch, so its edit works only if that batch was staged again."""
    return scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="12f", new_string=new),
        final(report, **usage),
    )


def start(project, graph, **extra):
    inputs = {"request": REQUEST, "project": str(project), **extra}
    return run_pipeline(graph, "t", inputs, open_runs_db())


def fix_run(project, engineers, reviews, *decisions, **extra):
    orch = ScriptedOrchestrator(decide("engineer", brief=BRIEF), *decisions)
    graph = make_graph(orch, engineers, reviews)
    return orch, graph, start(project, graph, **extra)


def roles(result) -> list[str]:
    return [r["role"] for r in result.state["reports"]]


# --- the fix round --------------------------------------------------------------


def test_a_fix_verdict_sends_the_engineer_back_to_its_batch_before_the_user_is_asked(project):
    second = fixer()
    _, _, result = fix_run(
        project,
        [engineer_that_edits(), second],
        [reviewing("fix", PROBLEM), reviewing("ok", FIXED_FINE)],
    )

    assert result.status == "waiting"  # asked once, about the fixed batch
    assert roles(result) == ["engineer", "review", "fix", "review"]
    asked = result.waiting_for
    assert "+    float Speed = 14f;" in asked["diff"]
    assert "12f" not in asked["diff"]
    assert asked["summary"] == f"{FIX_REPORT}\n\nStaged files: /Jump.cs"
    assert asked["review"] == (
        "The first review found problems and the engineer fixed its batch; "
        f"the second review found no problems.\n\n{FIXED_FINE}"
    )
    assert result.state["review"] == {
        "verdict": "ok",
        "findings": FIXED_FINE,
        "fixed": True,
        "fix": False,
        "unasked": False,
        "why_asked": "",
        "mixed": None,
    }
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()  # nothing written yet


def test_the_engineer_is_given_the_findings_and_its_batch_staged_again(project):
    second = fixer()
    _, _, result = fix_run(
        project,
        [engineer_that_edits(), second],
        [reviewing("fix", PROBLEM), reviewing("ok", FIXED_FINE)],
    )

    (message,) = [m.text for m in second.seen_prompts[0] if isinstance(m, HumanMessage)]
    assert message == (
        f"{BRIEF}\n\n"
        "<review>\n"
        "You staged a batch for this brief. Before it is applied, a reviewer who has not "
        "seen your reasoning checked it against the brief, and found problems:\n\n"
        f"{PROBLEM}\n\n"
        "Your batch is staged again: /Jump.cs. `read_file` shows your versions. Check each "
        "finding in the code first. Fix what is wrong and leave the rest of your batch as "
        "it is; if a finding is mistaken, change nothing for it and say why in your report. "
        "Then report on the whole batch as it now stands, as you would for a new one, and "
        "say what you changed for the review.\n"
        "</review>"
    )
    fix_report = result.state["reports"][2]
    assert fix_report == {
        "role": "fix",
        "brief": PROBLEM,
        "report": f"{FIX_REPORT}\n\nStaged files: /Jump.cs",
    }
    first_review = result.state["reports"][1]["report"]
    assert first_review == (
        f"The review found problems; the engineer is sent to fix its batch first.\n\n{PROBLEM}"
    )


def test_the_second_reviewer_starts_fresh_on_the_fixed_batch(project):
    second_review = reviewing("ok", FIXED_FINE)
    fix_run(
        project,
        [engineer_that_edits(), fixer()],
        [reviewing("fix", PROBLEM), second_review],
    )

    (message,) = [m.text for m in second_review.seen_prompts[0] if isinstance(m, HumanMessage)]
    assert message.startswith(f"<request>\n{REQUEST}\n</request>\n\n<brief>\n{BRIEF}\n</brief>")
    assert "+    float Speed = 14f;" in message
    assert PROBLEM not in message and FIX_REPORT not in message


def test_approving_writes_the_fixed_batch(project):
    orch, graph, _ = fix_run(
        project,
        [engineer_that_edits(), fixer()],
        [reviewing("fix", PROBLEM), reviewing("ok", FIXED_FINE)],
        decide("finish", answer="Speed is now 14."),
    )
    result = resume_pipeline("t", APPROVE, open_runs_db(), graph=graph)

    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.replace("10f", "14f").encode()
    told = user_text(orch.calls[-1][1])
    assert 'role="fix"' in told and PROBLEM in told and FIXED_FINE in told


def test_there_is_only_one_fix_round_for_a_batch(project):
    # Exactly two engineers and two reviews: a second fix round would fail the run.
    _, _, result = fix_run(
        project,
        [engineer_that_edits(), fixer("13f")],
        [reviewing("fix", PROBLEM), reviewing("fix", STILL_WRONG)],
    )

    assert result.status == "waiting"
    assert roles(result) == ["engineer", "review", "fix", "review"]
    assert result.waiting_for["review"] == (
        "The first review found problems and the engineer fixed its batch; "
        "the second review still found problems. A batch gets one fix round, "
        f"so this is as it stands.\n\n{STILL_WRONG}"
    )
    assert result.state["review"] == {
        "verdict": "fix",
        "findings": STILL_WRONG,
        "fixed": True,
        "fix": False,
        "unasked": False,
        "why_asked": "",
        "mixed": None,
    }
    assert "+    float Speed = 13f;" in result.waiting_for["diff"]


def test_a_fixed_batch_that_could_not_be_reviewed_says_so(project):
    _, _, result = fix_run(
        project,
        [engineer_that_edits(), fixer()],
        [reviewing("fix", PROBLEM), scripted(final("Looks good now."))],
    )

    assert result.waiting_for["review"] == (
        "The first review found problems and the engineer fixed its batch, but the fixed "
        "batch was not reviewed: the review ended without a verdict. "
        "(The reply was not in the format asked for.)"
    )
    assert result.state["review"]["verdict"] == ""
    assert result.state["review"]["fixed"] is True


def test_a_new_batch_gets_its_own_fix_round(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief=BRIEF),
        decide("engineer", brief="Make it 16f."),
    )
    third = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="13f", new_string="15f"),
        final("Now 15."),
    )
    fourth = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="15f", new_string="16f"),
        final("Now 16."),
    )
    graph = make_graph(
        orch,
        [engineer_that_edits(), fixer("13f"), third, fourth],
        [
            reviewing("fix", PROBLEM),
            reviewing("fix", STILL_WRONG),
            reviewing("fix", "15f is not 16f."),
            reviewing("ok", "16f."),
        ],
    )
    start(project, graph)
    result = resume_pipeline(
        "t", {"decision": "reject", "note": "16, please"}, open_runs_db(), graph=graph
    )

    assert result.status == "waiting"
    assert roles(result) == [
        *["engineer", "review", "fix", "review", "user"],
        *["engineer", "review", "fix", "review"],
    ]
    assert "+    float Speed = 16f;" in result.waiting_for["diff"]


# --- when there is no fix round ----------------------------------------------------


def test_no_fix_round_once_the_budget_is_spent(project):
    # The review costs $0.10 (5,000 Opus 5.5 output tokens) of a $0.05 budget.
    costly = scripted(
        final(json.dumps({"verdict": "fix", "findings": PROBLEM}), output_tokens=5_000)
    )
    _, _, result = fix_run(project, [engineer_that_edits()], [costly], max_cost_usd=0.05)

    assert result.status == "waiting"
    assert roles(result) == ["engineer", "review"]  # a fix would have needed a second engineer
    assert result.waiting_for["review"] == (
        "The review found problems. They are not fixed: the request's budget is spent."
        f"\n\n{PROBLEM}"
    )
    assert result.state["review"] == {
        "verdict": "fix",
        "findings": PROBLEM,
        "fixed": False,
        "fix": False,
        "unasked": False,
        "why_asked": "",
        "mixed": None,
    }
    assert "+    float Speed = 12f;" in result.waiting_for["diff"]


def test_a_fix_round_that_spends_the_budget_leaves_its_batch_unreviewed(project):
    # The fix costs $0.10 of a $0.05 budget, so no second review is paid for.
    _, _, result = fix_run(
        project,
        [engineer_that_edits(), fixer(output_tokens=5_000)],
        [reviewing("fix", PROBLEM)],
        max_cost_usd=0.05,
    )

    assert roles(result) == ["engineer", "review", "fix", "review"]
    assert result.waiting_for["review"] == (
        "The first review found problems and the engineer fixed its batch, but the fixed "
        "batch was not reviewed: the request's budget is spent."
    )
    assert "+    float Speed = 14f;" in result.waiting_for["diff"]


def test_an_ok_verdict_goes_straight_to_the_user(project):
    _, _, result = fix_run(project, [engineer_that_edits()], [reviewing("ok", "Fine.")])

    assert roles(result) == ["engineer", "review"]
    assert result.state["review"] == {
        "verdict": "ok",
        "findings": "Fine.",
        "fixed": False,
        "fix": False,
        "unasked": False,
        "why_asked": "",
        "mixed": None,
    }


def test_a_batch_that_was_not_reviewed_gets_no_fix_round(project):
    _, _, result = fix_run(project, [engineer_that_edits()], [scripted(final("Fine."))])

    assert roles(result) == ["engineer", "review"]
    assert result.state["review"]["fix"] is False


def test_a_fix_that_takes_the_whole_batch_back_asks_the_user_nothing(project):
    undo = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="12f", new_string="10f"),
        final("The review is right that this was the wrong change; I took it back."),
    )
    orch, _, result = fix_run(
        project,
        [engineer_that_edits(), undo],
        [reviewing("fix", PROBLEM)],
        decide("finish", answer="Nothing was changed."),
    )

    assert result.status == "completed"  # no batch, so no second review and no pause
    assert roles(result) == ["engineer", "review", "fix"]
    assert result.state["pending"] == []
    assert result.state["review"]["fix"] is False  # the fix round is behind it
    assert "Staged files: none" in result.state["reports"][-1]["report"]
    assert "I took it back" in user_text(orch.calls[-1][1])


# --- rounds, resume ----------------------------------------------------------------


def test_a_fix_round_does_not_use_up_a_round(project):
    orch, graph, _ = fix_run(
        project,
        [engineer_that_edits(), fixer()],
        [reviewing("fix", PROBLEM), reviewing("ok", FIXED_FINE)],
        decide("finish", answer="Speed is now 14."),
        max_rounds=2,
    )
    resume_pipeline("t", APPROVE, open_runs_db(), graph=graph)

    # One engineer round used; "review", "fix" and "user" reports don't count.
    assert "<rounds_left>1</rounds_left>" in user_text(orch.calls[-1][1])
    assert orch.calls[-1][0] is team.Decision


def test_a_failed_fix_round_is_retried_from_the_batch(project):
    broken = failing(tool_call("ls", path="/"), final("never reached"), fail_on=2)
    first_review = reviewing("fix", PROBLEM)
    orch = ScriptedOrchestrator(decide("engineer", brief=BRIEF))
    graph = make_graph(
        orch,
        [engineer_that_edits(), broken, fixer()],
        [first_review, reviewing("ok", FIXED_FINE)],
    )
    failed = start(project, graph)

    assert failed.status == "failed"
    assert failed.failed_node == "fix"
    assert roles(failed) == ["engineer", "review"]

    result = resume_pipeline("t", None, open_runs_db(), graph=graph)
    assert result.status == "waiting"
    assert roles(result) == ["engineer", "review", "fix", "review"]
    assert "+    float Speed = 14f;" in result.waiting_for["diff"]
    assert len(first_review.seen_prompts) == 1  # the first review was not paid for again


# --- the note itself -------------------------------------------------------------------


def test_the_fix_note_names_files_that_could_not_be_staged_again():
    note = team.review_fix_note(PROBLEM, ["/A.cs"], ["/B.cs", "/C.cs"])

    assert "Your batch is staged again: /A.cs." in note
    assert note.endswith(
        "Not staged again, because the project's file changed since: /B.cs, /C.cs. "
        "Read each as it is now and make your change to it again.\n</review>"
    )


def test_the_fix_note_says_so_when_nothing_could_be_staged_again():
    note = team.review_fix_note(PROBLEM, [], ["/B.cs"])

    assert "staged again:" not in note
    assert "Check each finding in the code first." in note
    assert "Not staged again, because the project's file changed since: /B.cs." in note


# --- what the user is shown -----------------------------------------------------------


def test_the_pause_prints_the_fix_and_the_second_review(project, capsys):
    _, _, result = fix_run(
        project,
        [engineer_that_edits(), fixer()],
        [reviewing("fix", PROBLEM), reviewing("ok", FIXED_FINE)],
    )
    capsys.readouterr()

    assert nexus_cli.show(result) == 4
    assert capsys.readouterr().out.startswith(
        f"{FIX_REPORT}\n\nStaged files: /Jump.cs\n\n"
        "The first review found problems and the engineer fixed its batch; "
        f"the second review found no problems.\n\n{FIXED_FINE}\n\n"
        "Apply these changes to the project?\n\n--- a/Jump.cs\n"
    )


def test_a_verdict_on_the_last_step_still_gets_its_fix_round(project, monkeypatch):
    import dataclasses

    from langchain_core.messages import AIMessage

    monkeypatch.setattr(team, "REVIEW", dataclasses.replace(team.REVIEW, max_model_calls=2))
    read = AIMessage(
        content="",
        tool_calls=[{"name": "read_file", "args": {"file_path": "/Jump.cs"}, "id": "0"}],
    )
    _, _, result = fix_run(
        project,
        [engineer_that_edits(), fixer()],
        [scripted(read, review_reply("fix", PROBLEM)), reviewing("ok", FIXED_FINE)],
    )

    assert roles(result) == ["engineer", "review", "fix", "review"]
    assert result.state["reports"][2]["brief"].startswith(PROBLEM)
