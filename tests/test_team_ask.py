"""The orchestrator can pause a run with one question for the user.

Until 2026-12-19 the orchestrator could only finish with its open questions,
which ends the request: the user's reply was a follow-up, a new request. Now
that reviewed batches can be written without asking, the user wanted a run to
continue until the request is done and to be asked only what nexus can't
decide (2026-12-19).

So the orchestrator has one more step, ``ask``: the run pauses with its
question and takes the user's answer in words (``nexus.resume --message``).
The answer comes back as a report from "ask", in the same request, and the
question uses up a round, so a run can't ask without end. Scripted models: no
API calls.
"""

import pytest
from langgraph.types import Command

from nexus import __main__ as nexus_cli
from nexus import resume as resume_cli
from nexus.errors import InputError
from nexus.pipelines import team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline, saved_run
from tests.fakes import ScriptedOrchestrator, decide, user_text
from tests.test_team_engineer import ORIGINAL, engineer_that_edits, make_graph

REQUEST = "Make jumps higher"
QUESTION = (
    "Jump height is set in two places: Jump.cs (the player) and Enemy.cs. Raise it for "
    "(a) the player only or (b) both? I recommend (a): the request names no enemies."
)
ASK = decide("ask", brief=QUESTION)
FINISH = decide("finish", answer="Raised the player's jump.")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_bytes(ORIGINAL.encode())
    return root


def start(project, *decisions, engineers=(), **inputs):
    orch = ScriptedOrchestrator(*decisions)
    graph = make_graph(orch, list(engineers))
    start = {"request": REQUEST, "project": str(project), **inputs}
    return orch, graph, run_pipeline(graph, "t", start, open_runs_db())


def answer(graph, text: str):
    return resume_pipeline("t", None, open_runs_db(), graph=graph, message=text)


# --- the question and the answer ---------------------------------------------------


def test_the_orchestrator_can_pause_the_run_with_a_question(project):
    _, _, result = start(project, ASK)

    assert result.status == "waiting"
    assert result.exit_code == 4
    assert result.waiting_for == {"kind": "question", "question": QUESTION}
    assert result.state["reports"] == []  # nothing is recorded until the user answers


def test_the_answer_goes_back_to_the_orchestrator_in_the_same_request(project):
    orch, graph, _ = start(project, ASK, FINISH)
    result = answer(graph, "The player only.")

    assert result.status == "completed"
    assert result.state["answer"] == "Raised the player's jump."
    assert result.state["reports"] == [
        {"role": "ask", "brief": QUESTION, "report": "The user answered: The player only."}
    ]
    assert result.state["request"] == REQUEST  # not a follow-up: the same request goes on
    assert result.state.get("turns", []) == []
    told = user_text(orch.calls[-1][1])
    assert (
        f'<report n="1" role="ask">\n<brief>\n{QUESTION}\n</brief>\n'
        "<result>\nThe user answered: The player only.\n</result>" in told
    )


def test_the_run_goes_on_with_the_work_after_the_answer(project):
    _, graph, _ = start(
        project,
        ASK,
        decide("engineer", brief="Set Speed to 12f in /Jump.cs."),
        FINISH,
        engineers=[engineer_that_edits()],
    )
    result = answer(graph, "(a)")

    assert result.status == "waiting"  # the batch, as before: this project asks
    assert result.waiting_for["question"] == "Apply these changes to the project?"
    assert [r["role"] for r in result.state["reports"]] == ["ask", "engineer", "review"]


# --- a bound ----------------------------------------------------------------------


def test_a_question_uses_a_round(project):
    orch, graph, _ = start(project, ASK, FINISH, max_rounds=1)
    result = answer(graph, "(a)")

    assert team.rounds_used(result.state) == 1
    schema, messages = orch.calls[-1]
    assert schema is team.FinalDecision  # no round left: it can only finish
    assert "<rounds_left>0</rounds_left>" in user_text(messages)


def test_with_no_rounds_left_it_cannot_ask():
    assert "ask" in team.Decision.model_json_schema()["properties"]["next"]["enum"]
    final = team.FinalDecision.model_json_schema()["properties"]["next"]
    assert final["const"] == "finish" and "enum" not in final  # the one step it offers


def test_a_question_without_words_is_sent_back(project):
    orch, _, result = start(project, decide("ask", brief="  "), FINISH)

    assert result.status == "completed"
    _, messages = orch.calls[1]
    assert messages[-1] == (
        "user",
        "That decision can't be carried out: chose ask without a question. Decide again.",
    )


# --- answering --------------------------------------------------------------------


def test_a_question_takes_words_not_a_decision(project):
    _, graph, _ = start(project, ASK, FINISH)

    with pytest.raises(InputError, match=r"is waiting for an answer in words: use --message"):
        resume_pipeline("t", {"decision": "approve", "note": ""}, open_runs_db(), graph=graph)
    with pytest.raises(InputError, match=r"is waiting for an answer in words: use --message"):
        resume_pipeline("t", None, open_runs_db(), graph=graph)
    assert saved_run("t", open_runs_db(), graph=graph).status == "waiting"  # still asking


def test_an_approval_still_takes_a_decision_not_a_message(project):
    _, graph, result = start(
        project, decide("engineer", brief="Set Speed to 12f."), engineers=[engineer_that_edits()]
    )
    assert result.status == "waiting"

    with pytest.raises(InputError, match="is waiting for a decision; answer it first"):
        answer(graph, "yes, apply it")
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()


@pytest.mark.parametrize("bad", ["(a)", {"answer": ""}, {"answer": "   "}, {"decision": "approve"}])
def test_a_malformed_answer_asks_again(project, bad):
    # Not reachable through nexus.resume, which sends {"answer": <the message>};
    # another caller of the graph (Studio, say) can send anything.
    _, graph, _ = start(project, ASK, FINISH)
    config = {"configurable": {"thread_id": "t"}}
    bound = graph.copy(update={"checkpointer": open_runs_db()})
    bound.invoke(Command(resume=bad), config)

    again = saved_run("t", open_runs_db(), graph=graph)
    assert again.status == "waiting"
    assert again.waiting_for["kind"] == "question"
    assert again.waiting_for["question"] == f"{QUESTION} (answer in words; got {bad!r})"
    assert again.state["reports"] == []
    done = answer(graph, "(a)")  # the repeated question takes a real answer
    assert done.status == "completed"
    assert done.state["reports"][0]["report"] == "The user answered: (a)"


def test_an_answer_is_passed_on_as_typed(project):
    _, graph, _ = start(project, ASK, FINISH)
    result = answer(graph, '  Both. "Enemy.cs" too →\nand keep 10f as the default.  ')
    assert result.state["reports"][0]["report"] == (
        'The user answered: Both. "Enemy.cs" too →\nand keep 10f as the default.'
    )


# --- the command line -------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch, in_repo_root):
    monkeypatch.setattr(nexus_cli, "load_env", lambda: None)
    monkeypatch.setattr(resume_cli, "load_env", lambda: None)


def use_team(monkeypatch, *decisions):
    orch = ScriptedOrchestrator(*decisions)
    monkeypatch.setattr(team, "graph", make_graph(orch, []))
    return orch


def test_the_question_is_printed_with_how_to_answer(cli, monkeypatch, project, capsys):
    use_team(monkeypatch, ASK, FINISH)

    code = nexus_cli.main([REQUEST, "--project", str(project), "--thread", "t"])
    out = capsys.readouterr()
    assert code == 4
    assert out.out == f"{QUESTION}\n"  # the question alone: no summary, diff or command
    assert "[waiting] thread=t" in out.err
    assert 'Answer: python -m nexus.resume --thread t --message "..."' in out.err
    assert "--decision" not in out.err  # not an approval

    assert resume_cli.main(["--thread", "t", "--message", "The player only."]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "Raised the player's jump."


def test_show_prints_the_question_again(cli, monkeypatch, project, capsys):
    use_team(monkeypatch, ASK, FINISH)
    nexus_cli.main([REQUEST, "--project", str(project), "--thread", "t"])
    capsys.readouterr()

    assert resume_cli.main(["--thread", "t", "--show"]) == 4
    out = capsys.readouterr()
    assert out.out == f"{QUESTION}\n"
    assert 'Answer: python -m nexus.resume --thread t --message "..."' in out.err


def test_a_decision_typed_for_a_question_is_refused(cli, monkeypatch, project, capsys):
    use_team(monkeypatch, ASK, FINISH)
    nexus_cli.main([REQUEST, "--project", str(project), "--thread", "t"])
    capsys.readouterr()

    with pytest.raises(SystemExit) as stopped:
        resume_cli.main(["--thread", "t", "--decision", "approve"])
    assert stopped.value.code == 2
    assert "is waiting for an answer in words: use --message" in capsys.readouterr().err


# --- what the orchestrator is told ------------------------------------------------


def test_the_orchestrator_is_told_when_to_ask_and_when_not_to():
    prompt = " ".join(team.ORCHESTRATOR.prompt.split())
    assert "- ask: pauses the run and puts one question to the user" in prompt
    assert "Use it only when you cannot go on without a choice that is the user's to make" in prompt
    assert "Don't ask what a scout can find out" in prompt
    assert "It uses up a round" in prompt
