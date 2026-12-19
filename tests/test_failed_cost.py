"""What an unfinished step spent is saved with the run, so the budget counts it.

A step that raises writes nothing to the run's state, its cost included: the
run's cost, and the request's budget, used to miss every failed attempt. So
when an attempt ends at an unfinished step (an error, or Ctrl+C), nexus adds
what that step's model calls cost to the saved run, with LangGraph's
``update_state``. The step is still the next one, and its error is still shown.
Scripted models: no API calls.
"""

import logging

import pytest
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.graph.state import CompiledStateGraph

from nexus.pipelines import ask, team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline, saved_run
from tests.fakes import (
    ScriptedOrchestrator,
    decide,
    failing,
    final,
    reviewing,
    scripted,
    tool_call,
    user_text,
)

SONNET = "claude-sonnet-5-5"
INJECTED = "RuntimeError('injected API failure')"
CUT_OFF = "the run was cut off before this step finished"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_text("class Jump {}\n")
    return root


def ten_cents():
    """A tool call that cost $0.10: 10k Sonnet 5.5 output tokens."""
    message = tool_call("read_file", file_path="/Jump.cs")
    message.response_metadata = {"model_name": SONNET}
    message.usage_metadata = {"input_tokens": 0, "output_tokens": 10_000, "total_tokens": 10_000}
    return message


def pays_then_fails(error: BaseException | None = None):
    """A specialist's model: one $0.10 call, then the next call raises."""
    return failing(ten_cents(), final("never reached"), fail_on=2, error=error)


def pays_then_reports(text="It is a class."):
    return scripted(ten_cents(), final(text))


def team_graph(orchestrator, specialists):
    queue = list(specialists)

    def model_for(role):
        if role == "review":
            return reviewing()  # every batch is reviewed (tests/test_team_review.py)
        return orchestrator if role == "orchestrator" else queue.pop(0)

    return team.build(model_for=model_for).compile(name="team")


def start(project, graph, **extra):
    inputs = {"request": "Do the work", "project": str(project), **extra}
    return run_pipeline(graph, "t", inputs, open_runs_db())


def resume(graph, decision=None):
    return resume_pipeline("t", decision, open_runs_db(), graph=graph)


def shown(graph):
    """The run as ``nexus.resume --show`` reads it from its checkpoint."""
    return saved_run("t", open_runs_db(), graph=graph)


def newest_save() -> dict:
    """What LangGraph noted with the run's newest save: who wrote it, for which pipeline."""
    saved = open_runs_db().get_tuple({"configurable": {"thread_id": "t"}})
    assert saved is not None
    return dict(saved.metadata)


# --- the failed step's cost reaches the run ---------------------------------------


@pytest.mark.parametrize("role", ["scout", "reviewer", "engineer"])
def test_a_failed_specialist_step_adds_what_it_spent_to_the_run(project, role):
    """Before, the run's cost stayed at 0 and only the log knew better."""
    orch = ScriptedOrchestrator(decide(role, brief="Look at Jump.cs."))
    failed = start(project, team_graph(orch, [pays_then_fails()]))

    assert (failed.status, failed.failed_node) == ("failed", role)
    assert failed.error == "RuntimeError: injected API failure"
    assert failed.state["cost_usd"] == pytest.approx(0.10)
    assert failed.spent_usd == pytest.approx(0.10)


def test_the_budget_counts_a_failed_attempt(project):
    orch = ScriptedOrchestrator(decide("scout", brief="Look."), decide("finish", answer="Done."))
    graph = team_graph(orch, [pays_then_fails(), pays_then_reports()])
    start(project, graph)
    result = resume(graph)

    assert result.status == "completed"
    assert result.state["cost_usd"] == pytest.approx(0.20)  # both attempts
    assert result.spent_usd == pytest.approx(0.10)  # the second attempt alone
    assert "<budget>spent $0.20 of $2.00; $1.80 left</budget>" in user_text(orch.calls[1][1])
    assert [r["report"] for r in result.state["reports"]] == ["It is a class."]  # one scout round


def test_a_step_that_keeps_failing_uses_up_the_budget(project):
    """Retries are not free: after them the orchestrator may only finish."""
    orch = ScriptedOrchestrator(decide("scout", brief="Look."), decide("finish", answer="Done."))
    graph = team_graph(orch, [pays_then_fails(), pays_then_fails(), scripted(final("ok"))])
    start(project, graph, max_cost_usd=0.15)
    assert resume(graph).state["cost_usd"] == pytest.approx(0.20)
    result = resume(graph)

    assert result.status == "completed"
    assert orch.calls[1][0] is team.FinalDecision
    assert "The budget is spent" in user_text(orch.calls[1][1])


def test_a_step_that_fails_before_its_first_model_call_adds_nothing(project):
    orch = ScriptedOrchestrator(decide("scout", brief="Look."))
    graph = team_graph(orch, [failing(final("never reached"), fail_on=1)])
    failed = start(project, graph)

    assert (failed.status, failed.failed_node) == ("failed", "scout")
    assert failed.state.get("cost_usd", 0.0) == 0.0
    assert newest_save()["source"] == "loop"  # the run's own save: nothing was added to it


def test_a_follow_up_request_starts_its_budget_after_the_failed_attempt(project):
    orch = ScriptedOrchestrator(
        decide("scout", brief="Look."),
        decide("finish", answer="Done."),
        decide("finish", answer="Noted."),
    )
    graph = team_graph(orch, [pays_then_fails(), pays_then_reports()])
    start(project, graph)
    resume(graph)
    result = resume_pipeline("t", None, open_runs_db(), graph=graph, message="Thanks.")

    assert result.state["cost_usd"] == pytest.approx(0.20)
    assert "<budget>spent $0.00 of $2.00" in user_text(orch.calls[2][1])


# --- the orchestrator's own step ---------------------------------------------------


class PaysThenFails(ScriptedOrchestrator):
    """An orchestrator whose call number ``fail_on`` costs $0.10 and then raises,
    as when a decision came back incomplete and the call asking again failed."""

    def __init__(self, *decisions: dict, fail_on: int) -> None:
        super().__init__(*decisions)
        self.fail_on = fail_on
        self.count = 0

    def with_structured_output(self, schema, method: str):
        answer = super().with_structured_output(schema, method)

        def respond(messages, config: RunnableConfig):
            self.count += 1
            if self.count == self.fail_on:
                scripted(final("{}", output_tokens=10_000, model=SONNET)).invoke("x", config)
                raise RuntimeError("injected API failure")
            return answer.invoke(messages)

        return RunnableLambda(respond)


def test_the_orchestrators_first_round_failing_adds_what_it_spent(project):
    orch = PaysThenFails(decide("finish", answer="Done."), fail_on=1)
    graph = team_graph(orch, [])
    failed = start(project, graph)

    assert (failed.status, failed.failed_node) == ("failed", "orchestrator")
    assert failed.state["cost_usd"] == pytest.approx(0.10)
    assert failed.state["revision"]  # the step before it is not run again, and not lost
    result = resume(graph)
    assert (result.status, result.state["answer"]) == ("completed", "Done.")
    assert result.state["cost_usd"] == pytest.approx(0.10)


def test_the_orchestrator_failing_after_a_specialist_adds_what_it_spent(project):
    orch = PaysThenFails(
        decide("scout", brief="Look."), decide("finish", answer="Done."), fail_on=2
    )
    graph = team_graph(orch, [pays_then_reports()])
    failed = start(project, graph)

    assert (failed.status, failed.failed_node) == ("failed", "orchestrator")
    assert failed.state["cost_usd"] == pytest.approx(0.20)  # the scout's, and the failed round's
    result = resume(graph)
    assert result.status == "completed"
    assert len(result.state["reports"]) == 1  # the scout did not run again


def test_the_orchestrator_failing_after_an_approval_adds_what_it_spent(project):
    orch = PaysThenFails(
        decide("engineer", brief="Rename."), decide("finish", answer="Done."), fail_on=2
    )
    engineer = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="Jump", new_string="Leap"),
        final("Renamed."),
    )
    graph = team_graph(orch, [engineer])
    assert start(project, graph).status == "waiting"
    failed = resume(graph, {"decision": "approve"})

    assert (failed.status, failed.failed_node) == ("failed", "orchestrator")
    assert failed.state["cost_usd"] == pytest.approx(0.10)
    assert (project / "Jump.cs").read_text() == "class Leap {}\n"
    result = resume(graph)
    assert result.status == "completed"
    # Applied once:
    assert [r["role"] for r in result.state["reports"]] == ["engineer", "review", "user"]


# --- the ask pipeline ---------------------------------------------------------------


def test_a_failed_ask_step_adds_what_it_spent(project):
    models = [pays_then_fails(), pays_then_reports("2 meters.")]
    graph = ask.build(model_factory=lambda: models.pop(0)).compile(name="ask")
    inputs = {"request": "How high?", "project": str(project)}
    failed = run_pipeline(graph, "t", inputs, open_runs_db())

    assert (failed.status, failed.failed_node) == ("failed", "answer")
    assert failed.state["cost_usd"] == pytest.approx(0.10)
    result = resume(graph)
    assert (result.status, result.state["answer"]) == ("completed", "2 meters.")
    assert result.state["cost_usd"] == pytest.approx(0.20)


# --- the step is still the next one, and its error is still shown ---------------------


def test_show_still_says_where_a_failed_run_stopped_and_why(project):
    """Saving the cost makes a new save of the run, and the error is kept with
    the one before it."""
    orch = ScriptedOrchestrator(decide("scout", brief="Look."))
    graph = team_graph(orch, [pays_then_fails()])
    start(project, graph)
    saved = shown(graph)

    assert (saved.status, saved.failed_node, saved.error) == ("failed", "scout", INJECTED)
    assert saved.state["cost_usd"] == pytest.approx(0.10)


def test_resume_still_finds_the_pipeline_after_a_failed_step(project):
    """The pipeline's name is saved with each save of the run."""
    orch = ScriptedOrchestrator(decide("scout", brief="Look."))
    start(project, team_graph(orch, [pays_then_fails()]))
    saved = newest_save()
    assert (saved["source"], saved["pipeline"]) == ("update", "team")


def test_a_second_failure_shows_its_own_error_and_adds_its_own_cost(project):
    orch = ScriptedOrchestrator(decide("scout", brief="Look."))
    second = pays_then_fails(error=ValueError("another failure"))
    graph = team_graph(orch, [pays_then_fails(), second])
    start(project, graph)
    failed = resume(graph)

    assert (failed.failed_node, failed.error) == ("scout", "ValueError: another failure")
    assert failed.state["cost_usd"] == pytest.approx(0.20)
    assert shown(graph).error == "ValueError('another failure')"


# --- Ctrl+C ---------------------------------------------------------------------------


def test_a_step_cut_off_by_ctrl_c_adds_what_it_spent(project):
    orch = ScriptedOrchestrator(decide("scout", brief="Look."), decide("finish", answer="Done."))
    graph = team_graph(orch, [pays_then_fails(error=KeyboardInterrupt()), pays_then_reports()])
    with pytest.raises(KeyboardInterrupt):
        start(project, graph)
    saved = shown(graph)

    assert (saved.status, saved.failed_node, saved.error) == ("failed", "scout", CUT_OFF)
    assert saved.state["cost_usd"] == pytest.approx(0.10)
    result = resume(graph)
    assert result.status == "completed"
    assert result.state["cost_usd"] == pytest.approx(0.20)


def test_a_retry_that_is_cut_off_doesnt_show_the_earlier_error(project):
    orch = ScriptedOrchestrator(decide("scout", brief="Look."))
    graph = team_graph(orch, [pays_then_fails(), pays_then_fails(error=KeyboardInterrupt())])
    start(project, graph)
    with pytest.raises(KeyboardInterrupt):
        resume(graph)
    saved = shown(graph)

    assert (saved.failed_node, saved.error) == ("scout", CUT_OFF)
    assert saved.state["cost_usd"] == pytest.approx(0.20)


class CutOffAt(ScriptedOrchestrator):
    """An orchestrator whose call number ``at`` is cut off by Ctrl+C, having spent nothing."""

    def __init__(self, *decisions: dict, at: int) -> None:
        super().__init__(*decisions)
        self.at = at
        self.count = 0

    def with_structured_output(self, schema, method: str):
        answer = super().with_structured_output(schema, method)

        def respond(messages):
            self.count += 1
            if self.count == self.at:
                raise KeyboardInterrupt
            return answer.invoke(messages)

        return RunnableLambda(respond)


def test_a_step_cut_off_after_a_retry_that_worked_doesnt_show_the_old_error(project):
    """The error is read one save back only when the newest save is the one
    that added a cost. Here nothing was added: the scout failed for free, its
    retry worked, and the next step was cut off for free."""
    orch = CutOffAt(decide("scout", brief="Look."), decide("finish", answer="Done."), at=2)
    graph = team_graph(orch, [failing(final("never reached"), fail_on=1), scripted(final("ok"))])
    assert start(project, graph).failed_node == "scout"
    with pytest.raises(KeyboardInterrupt):
        resume(graph)
    saved = shown(graph)

    assert (saved.status, saved.failed_node, saved.error) == ("failed", "orchestrator", CUT_OFF)
    assert len(saved.state["reports"]) == 1


# --- when the cost can't be saved ------------------------------------------------------


def test_a_cost_that_cant_be_saved_is_logged_and_the_failure_still_reported(
    project, monkeypatch, caplog
):
    def refuse(self, *args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(CompiledStateGraph, "update_state", refuse)
    orch = ScriptedOrchestrator(decide("scout", brief="Look."))
    graph = team_graph(orch, [pays_then_fails()])
    with caplog.at_level(logging.WARNING, logger="nexus.run"):
        failed = start(project, graph)

    assert (failed.status, failed.failed_node) == ("failed", "scout")
    assert failed.error == "RuntimeError: injected API failure"
    assert failed.state.get("cost_usd", 0.0) == 0.0
    assert failed.spent_usd == pytest.approx(0.10)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("$0.1000" in w and "database is locked" in w for w in warnings)
    assert shown(graph).error == INJECTED


def test_a_cost_that_didnt_land_in_the_run_is_logged(project, monkeypatch, caplog):
    """LangGraph picks the step the amount is written as. Should it ever pick
    one that can't write the cost, the amount is dropped without an error."""
    monkeypatch.setattr(CompiledStateGraph, "update_state", lambda self, *args, **kwargs: None)
    orch = ScriptedOrchestrator(decide("scout", brief="Look."))
    with caplog.at_level(logging.WARNING, logger="nexus.run"):
        failed = start(project, team_graph(orch, [pays_then_fails()]))

    assert (failed.status, failed.error) == ("failed", "RuntimeError: injected API failure")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("$0.1000" in w and "cost rose by $0.0000" in w for w in warnings)
