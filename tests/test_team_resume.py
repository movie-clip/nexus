"""A specialist step that fails partway starts over when the run is resumed.

A specialist is a Deep Agent called inside a pipeline step. LangGraph would
save the agent's own steps with the run and continue them on resume, but what
the agent built up outside that conversation is gone by then: the engineer's
staged files, and every specialist's step count. So no specialist keeps its
steps (``checkpointer=False``), and a resumed step runs from its brief again.
Scripted models: no API calls.
"""

import sqlite3

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from nexus.pipelines import team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline
from tests.fakes import ScriptedOrchestrator, decide, failing, final, reviewing, scripted, tool_call


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_text("class Jump {}\n")
    return root


def team_graph(orchestrator, specialist_models):
    """The team with scripted models: each specialist dispatch takes the next one."""
    models = list(specialist_models)

    def model_for(role):
        if role == "review":
            return reviewing()  # every batch is reviewed (tests/test_team_review.py)
        return orchestrator if role == "orchestrator" else models.pop(0)

    return team.build(model_for=model_for).compile(name="team")


def run_then_resume(project, orchestrator, first, second, thread="t"):
    """Start a run whose specialist model is ``first``; resume it with ``second``."""
    graph = team_graph(orchestrator, [first, second])
    inputs = {"request": "Do the work", "project": str(project)}
    failed = run_pipeline(graph, thread, inputs, open_runs_db())
    return failed, resume_pipeline(thread, None, open_runs_db(), graph=graph)


def earlier_steps(model) -> list:
    """The agent's own earlier replies and tool results in the first prompt a model saw."""
    return [m for m in model.seen_prompts[0] if isinstance(m, AIMessage | ToolMessage)]


def test_a_resumed_engineer_starts_over_and_its_batch_is_what_it_staged(project):
    """Before, the resumed engineer saw the file it had written and went on from
    there, but that file was no longer staged: the report named two files and
    the batch offered for approval held one."""
    orch = ScriptedOrchestrator(decide("engineer", brief="Add New.cs and rename the class."))
    first = failing(
        tool_call("write_file", file_path="/New.cs", content="class New {}\n"),
        final("never reached"),
        fail_on=2,
    )
    second = scripted(
        tool_call("write_file", file_path="/New.cs", content="class New {}\n"),
        tool_call("edit_file", file_path="/Jump.cs", old_string="Jump", new_string="Leap"),
        final("Created /New.cs and edited /Jump.cs."),
    )
    failed, resumed = run_then_resume(project, orch, first, second)

    assert (failed.status, failed.failed_node) == ("failed", "engineer")
    assert earlier_steps(second) == []  # it starts from its brief, not from where it failed
    assert resumed.status == "waiting"
    assert resumed.waiting_for["files"] == ["/Jump.cs", "/New.cs"]
    assert resumed.waiting_for["summary"].endswith("Staged files: /Jump.cs, /New.cs")
    assert sorted(p.name for p in project.iterdir()) == ["Jump.cs"]  # nothing written yet


@pytest.mark.parametrize("role", list(team.READ_ONLY_SPECIALISTS))
def test_a_resumed_read_only_specialist_starts_over(project, role):
    """Its step limit is counted in the agent run, so a continued conversation
    would get the whole limit again on top of the calls already made."""
    orch = ScriptedOrchestrator(
        decide(role, brief="Look at Jump.cs."), decide("finish", answer="Done.")
    )
    first = failing(tool_call("read_file", file_path="/Jump.cs"), final("never reached"), fail_on=2)
    second = scripted(tool_call("read_file", file_path="/Jump.cs"), final("It is a class."))
    failed, resumed = run_then_resume(project, orch, first, second)

    assert (failed.status, failed.failed_node) == ("failed", role)
    assert earlier_steps(second) == []
    assert resumed.status == "completed"
    assert resumed.state["reports"][0]["report"] == "It is a class."


def test_a_saved_run_holds_no_steps_from_inside_an_agent(project, isolated_runs_db):
    orch = ScriptedOrchestrator(
        decide("scout", brief="Look at Jump.cs."),
        decide("engineer", brief="Rename the class."),
    )
    scout = scripted(tool_call("read_file", file_path="/Jump.cs"), final("It is a class."))
    engineer = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="Jump", new_string="Leap"),
        final("Renamed."),
    )
    graph = team_graph(orch, [scout, engineer])
    inputs = {"request": "Rename", "project": str(project)}
    result = run_pipeline(graph, "t", inputs, open_runs_db())
    assert result.status == "waiting"

    with sqlite3.connect(isolated_runs_db) as db:
        inside = db.execute("select count(*) from checkpoints where checkpoint_ns != ''").fetchone()
        steps = db.execute("select count(*) from checkpoints where checkpoint_ns = ''").fetchone()
    assert inside == (0,)
    assert steps[0] > 0
