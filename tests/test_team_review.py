"""The review of a staged batch before the user is asked about it.

Until 2026-12-19 the user approved a diff nothing had checked: a reviewer could
only read the project, and the batch is not in the project until it is
approved. In two of the four saved runs with a change, a review after the
approval led to a second batch and a second approval.

Now every batch is reviewed first, as a fixed step: a read-only agent sees the
project as the batch would leave it, with the request, the engineer's brief and
the diff, and ends with a verdict the pipeline routes on in plain code. The
pause shows the review next to the diff. Scripted models: no API calls.
"""

import dataclasses
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from nexus import __main__ as nexus_cli
from nexus.pipelines import team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline, saved_run
from tests.fakes import (
    REFUSAL,
    ScriptedOrchestrator,
    api_reply,
    claude_replying,
    decide,
    failing,
    final,
    review_reply,
    reviewing,
    scripted,
    tool_call,
    user_text,
)

ORIGINAL = "class Jump {\r\n    float Speed = 10f;\r\n}\r\n"
REQUEST = "Make jumps higher"
BRIEF = "Set Speed to 12f in /Jump.cs."
NO_PROBLEMS = "Speed is 12f in Jump.cs, and nothing else reads the old value."
PROBLEM = "`/Jump.cs`: `float Speed = 12f;` but the brief asks for 14f."
APPROVE = {"decision": "approve", "note": ""}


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


def make_graph(orchestrator, engineers, reviews, tmp_path=None, on_review=None):
    """The team with scripted models: each engineer dispatch takes the next of
    ``engineers``, each review the next of ``reviews``."""
    engineers, reviews = list(engineers), list(reviews)

    def model_for(role):
        if role == "orchestrator":
            return orchestrator
        if role == "review" and on_review:
            on_review()
        return (reviews if role == "review" else engineers).pop(0)

    options = {"projects_dir": tmp_path / "projects"} if tmp_path else {}
    return team.build(model_for=model_for, **options).compile(name="team")


def start(project, graph, **extra):
    inputs = {"request": REQUEST, "project": str(project), **extra}
    return run_pipeline(graph, "t", inputs, open_runs_db())


def one_change(*reviews, orchestrator=None, **graph_options):
    orch = orchestrator or ScriptedOrchestrator(
        decide("engineer", brief=BRIEF), decide("finish", answer="Speed is now 12.")
    )
    return orch, make_graph(orch, [engineer_that_edits()], reviews, **graph_options)


def calls(*named: tuple[str, dict]) -> AIMessage:
    """One reply that calls several tools; each call's id is its place in the list."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": str(i)} for i, (name, args) in enumerate(named)
        ],
    )


def tool_results(model) -> list[str]:
    """What the agent's tool calls returned, as its model was shown them, in order."""
    return [str(m.content) for m in model.seen_prompts[-1] if isinstance(m, ToolMessage)]


# --- the review and the pause ---------------------------------------------------


def test_a_batch_is_reviewed_before_the_user_is_asked(project):
    _, graph = one_change(reviewing("ok", NO_PROBLEMS))
    result = start(project, graph)

    assert result.status == "waiting"
    asked = result.waiting_for
    assert asked["question"] == "Apply these changes to the project?"
    assert asked["review"] == f"The review found no problems.\n\n{NO_PROBLEMS}"
    assert asked["summary"] == "Raised Speed to 12 in Jump.cs.\n\nStaged files: /Jump.cs"
    assert "+    float Speed = 12f;" in asked["diff"]
    assert [r["role"] for r in result.state["reports"]] == ["engineer", "review"]
    assert result.state["review"] == {
        "verdict": "ok",
        "findings": NO_PROBLEMS,
        "fixed": False,
        "fix": False,
        "unasked": False,
        "why_asked": "",
        "mixed": None,
    }
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()  # nothing written yet


def test_the_orchestrator_reads_the_review_after_the_users_decision(project):
    orch, graph = one_change(reviewing("ok", NO_PROBLEMS))
    start(project, graph)
    result = resume_pipeline("t", APPROVE, open_runs_db(), graph=graph)

    assert result.status == "completed"
    assert [r["role"] for r in result.state["reports"]] == ["engineer", "review", "user"]
    told = user_text(orch.calls[-1][1])
    assert (
        '<report n="2" role="review">\n<brief>\n'
        "Review the engineer's staged batch before it is applied.\n</brief>\n"
        f"<result>\nThe review found no problems.\n\n{NO_PROBLEMS}\n</result>" in told
    )


def test_the_reviewer_is_given_the_request_the_brief_and_the_diff(project):
    reviewer = reviewing()
    _, graph = one_change(reviewer)
    start(project, graph)

    (message,) = [m for m in reviewer.seen_prompts[0] if isinstance(m, HumanMessage)]
    assert message.content == (
        f"<request>\n{REQUEST}\n</request>\n\n"
        f"<brief>\n{BRIEF}\n</brief>\n\n"
        "<diff>\n--- a/Jump.cs\n+++ b/Jump.cs\n@@ -1,3 +1,3 @@\n class Jump {\n"
        "-    float Speed = 10f;\n+    float Speed = 12f;\n }\n</diff>"
    )
    # A fresh reviewer: it has not seen the engineer's own account of the change.
    assert "Raised Speed to 12" not in str(reviewer.seen_prompts[0])


def test_the_reviewer_has_its_own_instructions_and_step_limit(project):
    reviewer = reviewing()
    _, graph = one_change(reviewer)
    start(project, graph)

    assert team.role_spec("review") is team.REVIEW
    assert reviewer.seen_prompts[0][0].text.startswith(team.REVIEW.prompt)
    assert team.REVIEW.max_model_calls == 30
    assert team.REVIEW.skills == ()


def test_the_reviewer_sees_the_project_as_the_batch_would_leave_it(project):
    (project / "Old.cs").write_text("class Old {}\n")
    (project / "Keep.cs").write_text("class Keep {}\n")
    engineer = scripted(
        calls(
            ("edit_file", {"file_path": "/Jump.cs", "old_string": "10f", "new_string": "12f"}),
            ("write_file", {"file_path": "/New.cs", "content": "class New {}\n"}),
            ("delete", {"file_path": "/Old.cs"}),
        ),
        final("Done."),
    )
    reviewer = scripted(
        calls(
            ("read_file", {"file_path": "/Jump.cs"}),
            ("read_file", {"file_path": "/New.cs"}),
            ("read_file", {"file_path": "/Old.cs"}),
            ("read_file", {"file_path": "/Keep.cs"}),
            ("ls", {"path": "/"}),
        ),
        review_reply(),
    )
    orch = ScriptedOrchestrator(decide("engineer", brief=BRIEF))
    result = start(project, make_graph(orch, [engineer], [reviewer]))

    assert result.waiting_for["files"] == ["/Jump.cs", "/New.cs", "/Old.cs"]
    jump, new, old, keep, listing = tool_results(reviewer)
    assert "float Speed = 12f;" in jump and "10f" not in jump
    assert "class New {}" in new
    assert old == "Error: File '/Old.cs' not found"
    assert "class Keep {}" in keep
    # Listings show the project as it is now, as the reviewer is told.
    assert "/Old.cs" in listing and "/New.cs" not in listing
    for name in ("Jump.cs", "Old.cs", "Keep.cs"):  # and the project is as it was
        assert (project / name).exists()
    assert not (project / "New.cs").exists()


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("write_file", {"file_path": "/Jump.cs", "content": "class Jump {}\n"}),
        ("edit_file", {"file_path": "/Jump.cs", "old_string": "12f", "new_string": "99f"}),
        ("delete", {"file_path": "/Jump.cs"}),
    ],
)
def test_the_reviewer_cannot_change_the_batch(project, name, args):
    reviewer = scripted(tool_call(name, **args), review_reply())
    _, graph = one_change(reviewer)
    result = start(project, graph)

    assert reviewer.seen_tools[0] == ["ls", "read_file", "glob", "grep"]
    (refused,) = tool_results(reviewer)
    assert refused.startswith(f"Error: {name} is not a valid tool")
    assert "+    float Speed = 12f;" in result.waiting_for["diff"]
    assert "99f" not in result.waiting_for["diff"]
    assert result.waiting_for["files"] == ["/Jump.cs"]


def test_the_reviewer_cannot_open_secrets_or_private_files(tmp_path, project):
    (project / ".env").write_text("KEY=hunter2\n")
    (project / "statement.csv").write_text("12345\n")
    (tmp_path / "projects").mkdir()
    (tmp_path / "projects" / "p.toml").write_text(
        f'path = "{project.as_posix()}"\nprivate = ["*.csv"]\n'
    )
    reviewer = scripted(
        calls(
            ("read_file", {"file_path": "/.env"}),
            ("read_file", {"file_path": "/statement.csv"}),
            ("ls", {"path": "/"}),
        ),
        review_reply(),
    )
    _, graph = one_change(reviewer, tmp_path=tmp_path)
    start(project, graph)

    env, statement, listing = tool_results(reviewer)
    assert env == "Error: permission denied for read on /.env"
    assert statement == "Error: permission denied for read on /statement.csv"
    assert "/Jump.cs" in listing and ".env" not in listing and "statement" not in listing


# A review that finds problems: tests/test_team_fix.py.


# --- a batch that could not be reviewed ------------------------------------------


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        (final("It looks fine to me."), "(The reply was not in the format asked for.)"),
        (
            final(json.dumps({"verdict": "maybe", "findings": "x"})),
            "(The reply was not in the format asked for.)",
        ),
        (final(""), "(The reply was not in the format asked for.)"),
    ],
)
def test_a_review_without_a_verdict_is_reported_as_no_review(project, reply, why):
    _, graph = one_change(scripted(reply))
    result = start(project, graph)

    assert result.status == "waiting"  # the user still decides
    expected = f"The batch was not reviewed: the review ended without a verdict. {why}"
    assert result.waiting_for["review"] == expected
    assert result.state["review"] == {
        "verdict": "",
        "findings": f"the review ended without a verdict. {why}",
        "fixed": False,
        "fix": False,
        "unasked": False,
        "why_asked": "",
        "mixed": None,
    }
    assert result.state["reports"][-1] == {
        "role": "review",
        "brief": "Review the engineer's staged batch before it is applied.",
        "report": expected,
    }


def test_a_review_that_was_cut_off_is_no_review(project):
    cut_off = api_reply([{"type": "text", "text": '{"verdict": "fi'}], "max_tokens")
    _, graph = one_change(claude_replying(cut_off))
    result = start(project, graph)

    assert result.waiting_for["review"] == (
        "The batch was not reviewed: the review ended without a verdict. "
        "(The reply was cut off at the model's output limit; this report is incomplete.)"
    )
    assert result.state["cost_usd"] > 0  # what it spent still counts


def test_a_review_cut_off_while_thinking_is_no_review_either(project):
    """It is not asked again, as other specialists are (``StepLimit.after_model``):
    LangChain raises a last reply that isn't the verdict before that step runs.
    One reply only: asking again would find none."""
    thinking = {"type": "thinking", "thinking": "The batch adds", "signature": "sig"}
    _, graph = one_change(claude_replying(api_reply([thinking], "max_tokens")))
    result = start(project, graph)

    assert result.waiting_for["review"] == (
        "The batch was not reviewed: the review ended without a verdict. "
        "(The reply was cut off at the model's output limit; this report is incomplete.)"
    )


def test_a_review_that_was_declined_is_no_review(project):
    _, graph = one_change(claude_replying(REFUSAL))
    result = start(project, graph)

    assert result.waiting_for["review"] == (
        "The batch was not reviewed: the review ended without a verdict. "
        "(The model declined to continue (refusal: cyber); this report is incomplete.)"
    )


def test_a_review_stopped_at_its_step_limit_is_no_review(project, monkeypatch):
    monkeypatch.setattr(team, "REVIEW", dataclasses.replace(team.REVIEW, max_model_calls=2))
    read = ("read_file", {"file_path": "/Jump.cs"})
    _, graph = one_change(scripted(calls(read), calls(read), review_reply()))
    result = start(project, graph)

    assert result.waiting_for["review"] == (
        "The batch was not reviewed: the review ended without a verdict. "
        "(Stopped at the step limit of 2 model calls; this report may be incomplete.)"
    )


def test_a_verdict_written_on_the_last_allowed_step_stands_and_says_so(project, monkeypatch):
    monkeypatch.setattr(team, "REVIEW", dataclasses.replace(team.REVIEW, max_model_calls=2))
    read = ("read_file", {"file_path": "/Jump.cs"})
    _, graph = one_change(scripted(calls(read), review_reply("ok", NO_PROBLEMS)))
    result = start(project, graph)

    note = "(Stopped at the step limit of 2 model calls; this report may be incomplete.)"
    assert result.state["review"]["verdict"] == "ok"
    assert result.state["review"]["findings"] == f"{NO_PROBLEMS}\n\n{note}"


def test_a_batch_is_not_reviewed_once_the_budget_is_spent(project):
    # The engineer's last reply costs $0.10 (5,000 Opus 5.5 output tokens) of a $0.05 budget.
    engineer = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Raised Speed to 12 in Jump.cs.", output_tokens=5_000),
    )
    orch = ScriptedOrchestrator(decide("engineer", brief=BRIEF))
    graph = make_graph(orch, [engineer], [])  # asking for a review model would fail the run
    result = start(project, graph, max_cost_usd=0.05)

    assert result.status == "waiting"
    assert result.waiting_for["review"] == (
        "The batch was not reviewed: the request's budget is spent."
    )
    assert result.state["cost_usd"] == pytest.approx(0.10)


def test_a_batch_whose_files_changed_since_staging_is_not_reviewed(project):
    reviewer = reviewing()

    def edit_by_hand():
        (project / "Jump.cs").write_bytes(b"edited by hand\r\n")

    _, graph = one_change(reviewer, on_review=edit_by_hand)
    result = start(project, graph)

    assert result.waiting_for["review"] == (
        "The batch was not reviewed: these files changed in the project after the batch "
        "was staged: /Jump.cs."
    )
    assert reviewer.seen_prompts == []  # no model call for a view that isn't the batch


# --- rounds, cost, resume ---------------------------------------------------------


def test_a_review_does_not_use_up_a_round(project):
    orch, graph = one_change(reviewing())
    start(project, graph, max_rounds=2)
    resume_pipeline("t", APPROVE, open_runs_db(), graph=graph)

    # One engineer round used; "review" and "user" reports don't count.
    assert "<rounds_left>1</rounds_left>" in user_text(orch.calls[-1][1])


def test_what_a_review_costs_counts_toward_the_run(project):
    reviewer = scripted(final(json.dumps({"verdict": "ok", "findings": "x"}), output_tokens=1_000))
    _, graph = one_change(reviewer)
    result = start(project, graph)

    assert result.state["cost_usd"] == pytest.approx(0.02)  # 1,000 Opus 5.5 output tokens


def test_a_failed_review_is_retried_without_running_the_engineer_again(project):
    broken = failing(review_reply(), fail_on=1)
    orch, graph = one_change(broken, reviewing("ok", NO_PROBLEMS))  # one engineer model only
    failed = start(project, graph)

    assert failed.status == "failed"
    assert failed.failed_node == "review"
    assert [r["role"] for r in failed.state["reports"]] == ["engineer"]

    result = resume_pipeline("t", None, open_runs_db(), graph=graph)
    assert result.status == "waiting"
    assert result.waiting_for["review"] == f"The review found no problems.\n\n{NO_PROBLEMS}"
    assert len(orch.calls) == 1


def test_each_batch_gets_its_own_review(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief=BRIEF),
        decide("engineer", brief="Make it 14f instead."),
    )
    second = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="12f", new_string="14f"),
        final("Now 14."),
    )
    graph = make_graph(
        orch, [engineer_that_edits(), second], [reviewing("ok", "12f."), reviewing("ok", "14f.")]
    )
    start(project, graph)
    result = resume_pipeline(
        "t", {"decision": "reject", "note": "14, please"}, open_runs_db(), graph=graph
    )

    assert result.status == "waiting"
    assert result.waiting_for["review"] == "The review found no problems.\n\n14f."
    assert "+    float Speed = 14f;" in result.waiting_for["diff"]
    assert result.waiting_for["summary"] == "Now 14.\n\nStaged files: /Jump.cs"
    roles = [r["role"] for r in result.state["reports"]]
    assert roles == ["engineer", "review", "user", "engineer", "review"]


def test_a_review_belongs_to_its_batch(project):
    orch = ScriptedOrchestrator(
        decide("engineer", brief=BRIEF),
        decide("engineer", brief="Anything else to change?"),
        decide("finish", answer="Speed is now 12."),
    )
    graph = make_graph(
        orch, [engineer_that_edits(), scripted(final("Nothing more to change."))], [reviewing()]
    )
    start(project, graph)
    result = resume_pipeline("t", APPROVE, open_runs_db(), graph=graph)

    assert result.status == "completed"  # no batch, so no review and no pause
    assert [r["role"] for r in result.state["reports"]][-2:] == ["user", "engineer"]
    assert result.state["review"] == {}


# --- how the verdict is asked for ---------------------------------------------------


def test_the_verdict_is_the_models_structured_output_beside_the_four_read_tools(project):
    sent: list[dict] = []
    verdict = {"verdict": "ok", "findings": NO_PROBLEMS}
    reviewer = claude_replying(
        api_reply([{"type": "text", "text": json.dumps(verdict)}]), sent=sent
    )
    _, graph = one_change(reviewer)
    result = start(project, graph)

    assert result.state["review"] == {
        **verdict,
        "fixed": False,
        "fix": False,
        "unasked": False,
        "why_asked": "",
        "mixed": None,
    }
    (request,) = sent
    assert [tool["name"] for tool in request["tools"]] == ["ls", "read_file", "glob", "grep"]
    asked = request["output_config"]["format"]
    assert asked["type"] == "json_schema"
    assert asked["schema"]["properties"]["verdict"]["enum"] == ["ok", "fix"]
    assert sorted(asked["schema"]["required"]) == ["findings", "verdict"]
    assert "tool_choice" not in request  # no forced tool use


# --- what the user is shown -----------------------------------------------------------


def test_the_pause_prints_the_review_between_the_summary_and_the_question(project, capsys):
    _, graph = one_change(reviewing("ok", NO_PROBLEMS))
    result = start(project, graph)
    capsys.readouterr()

    assert nexus_cli.show(result) == 4
    out = capsys.readouterr().out
    assert out.startswith(
        "Raised Speed to 12 in Jump.cs.\n\nStaged files: /Jump.cs\n\n"
        f"The review found no problems.\n\n{NO_PROBLEMS}\n\n"
        "Apply these changes to the project?\n\n--- a/Jump.cs\n"
    )


def test_a_saved_pause_shows_the_review_again(project):
    _, graph = one_change(reviewing("ok", NO_PROBLEMS))
    first = start(project, graph)
    again = saved_run("t", open_runs_db(), graph=graph)

    assert again.waiting_for == first.waiting_for
    assert again.waiting_for["review"] == f"The review found no problems.\n\n{NO_PROBLEMS}"


def test_a_command_pause_prints_as_before(capsys):
    from nexus.run import RunResult

    asked = {"question": "Run this command?", "summary": "Run tests", "command": "dotnet test"}
    nexus_cli.show(RunResult("t", "waiting", {}, waiting_for=asked))
    assert capsys.readouterr().out == "Run tests\n\nRun this command?\n\ndotnet test\n"
