"""A reply the model declined (``stop_reason: "refusal"``).

Deep Agents and ``langchain-anthropic`` raise ``ModelRefusalError`` for one.
For a specialist nexus turns that into its report, so the run goes on and the
orchestrator and the user are told; a decline in the orchestrator's own call
stops the run at that step.

These tests use nexus's real Claude client over a fake HTTP connection
(``claude_replying``): the libraries decide what a refusal is from the API's
response, which a scripted message doesn't have. No API calls.
"""

import pytest
from langchain_core.exceptions import ModelRefusalError

from nexus.agents import StepLimit, read_only_agent, run_agent
from nexus.pipelines import team
from nexus.run import open_runs_db, run_pipeline
from tests.fakes import (
    REFUSAL,
    ScriptedOrchestrator,
    api_reply,
    claude_replying,
    decide,
    reviewing,
    user_text,
)

DECLINED = "(The model declined to continue (refusal: cyber); this report is incomplete.)"
INPUT_PRICE = 2.00 / 1_000_000  # Sonnet 5.5, US dollars per input token


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_text("class Jump {}\n")
    return root


def scout_report(project, *replies) -> tuple[str, float]:
    limit = StepLimit(5)
    agent = read_only_agent(str(project), claude_replying(*replies), "You scout.", "scout", limit)
    return run_agent(agent, "Find things.", limit)


def tool_use(name: str, **args) -> dict:
    block = {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": args}
    return api_reply([block], "tool_use")


def test_a_declined_reply_is_the_report_and_its_call_is_paid_for(project):
    text, cost = scout_report(project, REFUSAL)
    assert text == DECLINED
    assert cost == pytest.approx(412 * INPUT_PRICE)


def test_a_reply_declined_after_other_steps_is_reported_too(project):
    text, cost = scout_report(project, tool_use("read_file", file_path="/Jump.cs"), REFUSAL)
    assert text == DECLINED
    assert cost == pytest.approx(2 * 412 * INPUT_PRICE)  # both calls


def test_what_the_model_wrote_before_declining_is_kept(project):
    partial = {**REFUSAL, "content": [{"type": "text", "text": "The jump code is in"}]}
    assert scout_report(project, partial)[0] == f"The jump code is in\n\n{DECLINED}"


def test_a_decline_without_a_category_says_so(project):
    text, _ = scout_report(project, {**REFUSAL, "stop_details": None})
    assert text == "(The model declined to continue (refusal); this report is incomplete.)"


def test_a_decline_that_carries_no_message_is_still_a_report():
    class Declines:
        def invoke(self, _input):
            raise ModelRefusalError

    text, cost = run_agent(Declines(), "Find things.", StepLimit(5))
    assert text == "(The model declined to continue (refusal); this report is incomplete.)"
    assert cost == 0


def test_a_reply_that_was_not_declined_is_untouched(project):
    done = api_reply([{"type": "text", "text": "Jump.cs holds one class."}])
    assert scout_report(project, done)[0] == "Jump.cs holds one class."


def team_run(project, orchestrator, specialist=None):
    def model_for(role):
        if role == "review":
            return reviewing()  # every batch is reviewed (tests/test_team_review.py)
        return orchestrator if role == "orchestrator" else specialist

    graph = team.build(model_for=model_for).compile(name="team")
    inputs = {"request": "Do the work", "project": str(project)}
    return run_pipeline(graph, "t", inputs, open_runs_db())


def test_the_run_goes_on_after_a_specialist_is_declined(project):
    orch = ScriptedOrchestrator(
        decide("scout", brief="Read Jump.cs."),
        decide("finish", answer="The scout was declined; nothing was read."),
    )
    result = team_run(project, orch, claude_replying(REFUSAL))
    assert result.status == "completed"
    assert result.state["reports"][0]["report"] == DECLINED
    assert DECLINED in user_text(orch.calls[1][1])  # the orchestrator is told


def test_an_engineer_declined_partway_offers_what_it_staged_and_says_so(project):
    orch = ScriptedOrchestrator(decide("engineer", brief="Add New.cs, then more."))
    engineer = claude_replying(
        tool_use("write_file", file_path="/New.cs", content="class New {}\n"), REFUSAL
    )
    result = team_run(project, orch, engineer)
    assert result.status == "waiting"
    assert result.waiting_for["files"] == ["/New.cs"]
    assert result.waiting_for["summary"] == f"{DECLINED}\n\nStaged files: /New.cs"


def test_a_decline_in_the_orchestrators_own_call_stops_the_run(project):
    result = team_run(project, claude_replying(REFUSAL))
    assert (result.status, result.failed_node) == ("failed", "orchestrator")
    assert result.error is not None
    assert result.error.startswith("ModelRefusalError: ")
    assert "category='cyber'" in result.error
