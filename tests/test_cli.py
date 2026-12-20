"""The commands a person types: `python -m nexus` and `python -m nexus.resume`,
run in-process with scripted models (the team graph is swapped for one)."""

import io
import json
import logging
import sys

import pytest
from langchain_core.runnables import RunnableLambda

from nexus import __main__ as nexus_cli
from nexus import resume as resume_cli
from nexus import run as run_cli
from nexus.pipelines import team
from tests.fakes import ScriptedOrchestrator, decide, user_text
from tests.test_team_engineer import ORIGINAL, engineer_that_edits, make_graph


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_bytes(ORIGINAL.encode())
    return root


@pytest.fixture
def cli(monkeypatch, in_repo_root):
    """No real .env: the scripted models need no key, and none should leak in."""
    monkeypatch.setattr(nexus_cli, "load_env", lambda: None)
    monkeypatch.setattr(resume_cli, "load_env", lambda: None)


def use_team(monkeypatch, orchestrator, engineers=()):
    # resume finds the graph by name in langgraph.json, which points here too.
    monkeypatch.setattr(team, "graph", make_graph(orchestrator, list(engineers)))


def run(project, *extra):
    return nexus_cli.main(["Make jumps higher", "--project", str(project), "--thread", "t", *extra])


def test_change_waits_then_approve_applies_it(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("finish", answer="Speed is now 12."),
    )
    use_team(monkeypatch, orch, [engineer_that_edits()])

    assert run(project) == 4
    out = capsys.readouterr()
    assert "Apply these changes to the project?" in out.out
    assert "+    float Speed = 12f;" in out.out
    assert "nexus.resume --thread t --decision approve" in out.err
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()

    assert resume_cli.main(["--thread", "t", "--decision", "approve"]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "Speed is now 12."
    assert "[completed] thread=t" in out.err
    assert b"12f" in (project / "Jump.cs").read_bytes()


def test_reject_passes_the_note_on_and_writes_nothing(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("finish", answer="Stopped: the user wants 11f."),
    )
    use_team(monkeypatch, orch, [engineer_that_edits()])
    run(project)

    code = resume_cli.main(["--thread", "t", "--decision", "reject", "--note", "use 11f"])
    assert code == 0
    assert "Their note: use 11f" in user_text(orch.calls[-1][1])
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()


def test_failed_run_says_how_to_retry_and_resume_retries(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator()  # no decisions: the orchestrator step raises
    use_team(monkeypatch, orch)
    assert run(project) == 3
    assert "Retry the failed step: python -m nexus.resume --thread t" in capsys.readouterr().err

    orch.decisions.append(decide("finish", answer="Done."))
    assert resume_cli.main(["--thread", "t"]) == 0
    assert capsys.readouterr().out.strip() == "Done."


def test_a_message_continues_a_completed_run(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator(
        decide("finish", answer="Plan: raise Speed."),
        decide("finish", answer="Raised."),
    )
    use_team(monkeypatch, orch)
    assert run(project) == 0
    capsys.readouterr()

    assert resume_cli.main(["--thread", "t", "--message", "Go with the plan."]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "Raised."
    assert 'Reply: python -m nexus.resume --thread t --message "..."' in out.err
    assert "<request>\nGo with the plan.\n</request>" in user_text(orch.calls[-1][1])


def test_json_prints_the_whole_result(cli, monkeypatch, project, capsys):
    use_team(monkeypatch, ScriptedOrchestrator(decide("finish", answer="Hi.")))
    assert run(project, "--json") == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["status"], result["thread_id"], result["state"]["answer"]) == (
        "completed",
        "t",
        "Hi.",
    )


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["q", "--project", ".", "--pipeline", "ask", "--max-rounds", "2"], "team pipeline only"),
        (["q", "--project", "no/such/dir"], "project directory not found"),
        (["q", "--project", ".", "--max-rounds", "11"], "max_rounds"),
        (["q", "--project", ".", "--pipeline", "ask", "--budget", "1"], "team pipeline only"),
        (["q", "--project", ".", "--budget", "0"], "max_cost_usd"),
        (["q", "--project", ".", "--budget", "lots"], "invalid float value"),
    ],
)
def test_nexus_refuses_bad_arguments(cli, capsys, argv, message):
    with pytest.raises(SystemExit) as exit_info:
        nexus_cli.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_help_states_the_limits_of_rounds_and_budget(cli, capsys):
    """Whoever writes the command, a person or the producer skill, can check
    the flags against --help instead of finding the limits by a refusal."""
    with pytest.raises(SystemExit) as exit_info:
        nexus_cli.main(["--help"])
    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "(default 6, at most 10)" in text
    assert "(default 5, at most 20)" in text


def test_the_limits_help_states_are_the_ones_enforced(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator(decide("finish", answer="Hi."), decide("finish", answer="Hi."))
    use_team(monkeypatch, orch)
    rounds, budget = team.MAX_ROUNDS_LIMIT, team.BUDGET_LIMIT_USD
    assert (rounds, budget) == (10, 20)
    assert run(project, "--max-rounds", str(rounds), "--budget", str(budget)) == 0
    assert f"<rounds_left>{rounds}</rounds_left>" in user_text(orch.calls[0][1])
    assert "<budget>spent $0.00 of $20.00; $20.00 left</budget>" in user_text(orch.calls[0][1])
    for flag, value, field in [
        ("--max-rounds", rounds + 1, "max_rounds"),
        ("--budget", budget + 1, "max_cost_usd"),
    ]:
        with pytest.raises(SystemExit) as exit_info:
            run(project, flag, str(value))
        assert exit_info.value.code == 2
        assert field in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--thread", "t", "--note", "x"], "--note goes with --decision"),
        (["--thread", "nope"], "no run with thread 'nope'"),
        (["--thread", "t", "--decision", "maybe"], "invalid choice"),
        (["--thread", "t", "--decision", "approve", "--message", "x"], "not allowed with"),
        (["--thread", "t", "--message", "x", "--note", "y"], "--note goes with --decision"),
    ],
)
def test_resume_refuses_bad_arguments(cli, capsys, argv, message):
    with pytest.raises(SystemExit) as exit_info:
        resume_cli.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_budget_flag_reaches_the_orchestrator(cli, monkeypatch, project):
    orch = ScriptedOrchestrator(decide("finish", answer="Hi."))
    use_team(monkeypatch, orch)
    assert run(project, "--budget", "0.5") == 0
    assert "<budget>spent $0.00 of $0.50; $0.50 left</budget>" in user_text(orch.calls[0][1])


def test_a_failed_run_shows_what_the_attempt_spent(cli, monkeypatch, project, capsys):
    from nexus.run import RunResult

    failed = RunResult("t", "failed", {"cost_usd": 0.25}, "scout", "boom", spent_usd=0.4)
    assert nexus_cli.show(failed) == 3
    err = capsys.readouterr().err
    assert "[failed] thread=t cost=$0.2500 (this attempt spent $0.4000)\n" in err


def test_a_follow_up_shows_what_this_request_cost(cli, capsys):
    from nexus.run import RunResult

    turn = {"request": "q", "answer": "a", "reports_at_end": 2, "cost_at_end": 0.75}
    state = {"cost_usd": 0.9, "turns": [turn], "answer": "Done."}
    assert nexus_cli.show(RunResult("t", "completed", state)) == 0
    assert "[completed] thread=t cost=$0.9000 (this request $0.1500)" in capsys.readouterr().err


def test_a_pipeline_without_follow_ups_offers_no_reply(cli, capsys):
    from nexus.run import RunResult

    assert nexus_cli.show(RunResult("t", "completed", {"answer": "Hi."})) == 0
    assert "Reply:" not in capsys.readouterr().err


# --- output that is piped or redirected --------------------------------------------


def pipe_output(monkeypatch):
    """Make stdout and stderr what Windows gives a program whose output is piped
    or redirected: the console's code page, and an error for anything outside it.
    Called inside a test (pytest puts its own streams back between a fixture and
    the test). Returns a function that reads what was written, as UTF-8."""
    streams = {}
    for name in ("stdout", "stderr"):
        streams[name] = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        monkeypatch.setattr(sys, name, streams[name])

    def written(name: str) -> str:
        streams[name].flush()
        return streams[name].buffer.getvalue().decode("utf-8")

    return written


def test_an_answer_prints_whatever_characters_it_holds(cli, monkeypatch, project):
    """`→` is not in cp1252: printing it to a pipe used to fail the command
    after the run had finished and been paid for."""
    use_team(monkeypatch, ScriptedOrchestrator(decide("finish", answer="Jump → higher ✓")))
    written = pipe_output(monkeypatch)
    assert run(project) == 0
    assert written("stdout").strip() == "Jump → higher ✓"
    assert "[completed] thread=t" in written("stderr")


def test_a_resumed_run_prints_any_character_too(cli, monkeypatch, project):
    orch = ScriptedOrchestrator(decide("finish", answer="One."), decide("finish", answer="Two →"))
    use_team(monkeypatch, orch)
    assert run(project) == 0
    written = pipe_output(monkeypatch)
    assert resume_cli.main(["--thread", "t", "--message", "again"]) == 0
    assert written("stdout").split() == ["Two", "→"]


def test_the_engine_cli_prints_as_utf8_too(monkeypatch, in_repo_root):
    from nexus import run as run_cli

    monkeypatch.setattr(run_cli, "load_env", lambda: None)
    written = pipe_output(monkeypatch)
    assert run_cli.main(["--pipeline", "smoke", "--thread", "utf8"]) == 0
    assert (sys.stdout.encoding, sys.stderr.encoding) == ("utf-8", "utf-8")
    assert json.loads(written("stdout"))["status"] == "completed"


def test_a_refusal_that_quotes_what_was_typed_prints_too(cli, monkeypatch, capsys):
    written = pipe_output(monkeypatch)
    with pytest.raises(SystemExit):
        resume_cli.main(["--thread", "t", "--decision", "→"])
    assert "invalid choice: '→'" in written("stderr")


def test_a_character_utf8_cannot_hold_prints_as_a_question_mark(monkeypatch):
    """Half of a surrogate pair, as a model's reply cut mid-character can leave."""
    from nexus.run import utf8_output

    written = pipe_output(monkeypatch)
    utf8_output()
    print("half: \ud83d")
    print("half: \ud83d", file=sys.stderr)
    assert written("stdout").strip() == written("stderr").strip() == "half: ?"


# --- reading a saved run again ---------------------------------------------------------


def test_show_prints_the_waiting_diff_again_and_runs_nothing(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("finish", answer="Speed is now 12."),
    )
    use_team(monkeypatch, orch, [engineer_that_edits()])
    assert run(project) == 4
    first = capsys.readouterr()
    calls, saved = len(orch.calls), checkpoints("t")

    for _ in range(2):  # as often as you like
        assert resume_cli.main(["--thread", "t", "--show"]) == 4
        again = capsys.readouterr()
        assert again.out == first.out
        assert "+    float Speed = 12f;" in again.out
        assert "[waiting] thread=t" in again.err
        assert "nexus.resume --thread t --decision approve" in again.err
    assert (len(orch.calls), checkpoints("t")) == (calls, saved)
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.encode()

    # The run is as it was: the decision still applies the batch.
    assert resume_cli.main(["--thread", "t", "--decision", "approve"]) == 0
    assert b"12f" in (project / "Jump.cs").read_bytes()


def test_show_prints_a_finished_answer_again(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator(decide("finish", answer="Plan: raise Speed."))
    use_team(monkeypatch, orch)
    assert run(project) == 0
    first = capsys.readouterr()

    assert resume_cli.main(["--thread", "t", "--show"]) == 0
    again = capsys.readouterr()
    assert again.out == first.out == "Plan: raise Speed.\n"
    assert "[completed] thread=t cost=$0.0000" in again.err
    assert 'Reply: python -m nexus.resume --thread t --message "..."' in again.err
    assert len(orch.calls) == 1


def test_show_of_a_failed_run_says_where_it_stopped_and_why(cli, monkeypatch, project, capsys):
    orch = ScriptedOrchestrator()  # no decisions: the orchestrator step raises
    use_team(monkeypatch, orch)
    assert run(project) == 3
    capsys.readouterr()

    assert resume_cli.main(["--thread", "t", "--show"]) == 3
    again = capsys.readouterr()
    assert again.out == ""
    assert "Stopped at step orchestrator: IndexError('pop from empty list')" in again.err
    assert "[failed] thread=t cost=$0.0000\n" in again.err  # no "this attempt spent": none was made
    assert "Retry the failed step: python -m nexus.resume --thread t" in again.err
    assert len(orch.calls) == 1

    orch.decisions.append(decide("finish", answer="Done."))
    assert resume_cli.main(["--thread", "t"]) == 0


def test_show_of_a_run_that_was_cut_off_names_the_step(cli, monkeypatch, project, capsys):
    """Ctrl+C or a closed terminal: the step never finished, and no error was saved."""

    class CutOff(ScriptedOrchestrator):
        def with_structured_output(self, schema, method: str):
            def respond(messages):
                raise KeyboardInterrupt

            return RunnableLambda(respond)

    use_team(monkeypatch, CutOff())
    with pytest.raises(KeyboardInterrupt):
        run(project)
    capsys.readouterr()

    assert resume_cli.main(["--thread", "t", "--show"]) == 3
    err = capsys.readouterr().err
    assert "Stopped at step orchestrator: the run was cut off before this step finished" in err
    assert "Retry the failed step: python -m nexus.resume --thread t" in err


def checkpoints(thread: str) -> int:
    from nexus.run import open_runs_db

    return len(list(open_runs_db().list({"configurable": {"thread_id": thread}})))


def test_show_as_json(cli, monkeypatch, project, capsys):
    use_team(
        monkeypatch,
        ScriptedOrchestrator(decide("engineer", brief="Set Speed to 12f.")),
        [engineer_that_edits()],
    )
    assert run(project) == 4
    capsys.readouterr()
    assert resume_cli.main(["--thread", "t", "--show", "--json"]) == 4
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "waiting"
    assert "Speed = 12f" in result["waiting_for"]["diff"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--thread", "nope", "--show"], "no run with thread 'nope'"),
        (["--thread", "t", "--show", "--decision", "approve"], "not allowed with"),
        (["--thread", "t", "--show", "--message", "x"], "not allowed with"),
        (["--thread", "t", "--show", "--note", "x"], "--note goes with --decision"),
    ],
)
def test_show_refuses_bad_arguments(cli, capsys, argv, message):
    with pytest.raises(SystemExit) as exit_info:
        resume_cli.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


# --- the run's log file -----------------------------------------------------------


@pytest.fixture
def run_log(isolated_runs_db, caplog):
    """Where thread ``t`` keeps its log. Log lines at INFO, as the commands set
    it (under pytest the root logger is already set up, so they don't)."""
    caplog.set_level(logging.INFO)
    return isolated_runs_db.parent / "logs" / "t" / "run.log"


def test_a_run_keeps_its_log_lines_in_a_file(cli, monkeypatch, project, run_log):
    """What the console showed can be read again later: nexus logs only to the
    console otherwise, and a failed run's lines were gone with the window."""
    use_team(monkeypatch, ScriptedOrchestrator(decide("finish", answer="Done.")))
    assert run(project) == 0
    lines = run_log.read_text(encoding="utf-8").splitlines()
    assert [line.split(" ", 2)[2] for line in lines] == [
        "nexus.run INFO start graph=team thread=t",
        "nexus.revision INFO project has no git commit; none recorded for this request",
        "nexus.run INFO node=begin wrote=['revision']",
        "nexus.team INFO round=1 next=finish spent=$0.00 reason=because",
        "nexus.run INFO node=orchestrator wrote=['answer', 'cost_usd', 'verdict']",
        "nexus.run INFO completed thread=t",
        "nexus.run INFO this attempt spent $0.0000 in 0 model calls",
    ]
    assert all(line[:2] == "20" and line[19] == "," for line in lines)  # the time first


def test_a_resume_adds_to_the_same_file_and_a_failure_is_there_in_full(
    cli, monkeypatch, project, run_log, capsys
):
    orch = ScriptedOrchestrator()  # no decisions: the orchestrator step raises
    use_team(monkeypatch, orch)
    assert run(project) == 3
    failed = run_log.read_text(encoding="utf-8")
    assert (
        "nexus.run ERROR failed node=orchestrator error=IndexError: pop from empty list" in failed
    )
    assert "Traceback (most recent call last):" in failed
    assert "IndexError: pop from empty list" in failed.splitlines()
    assert f"Log: {run_log}\n" in capsys.readouterr().err

    orch.decisions.append(decide("finish", answer="Done."))
    assert resume_cli.main(["--thread", "t"]) == 0
    both = run_log.read_text(encoding="utf-8")
    assert both.startswith(failed)
    assert "nexus.run INFO resume graph=team thread=t" in both[len(failed) :]
    assert "Log: " not in capsys.readouterr().err  # only a failed run points at it


def test_showing_a_run_writes_nothing_to_its_log(cli, monkeypatch, project, run_log, capsys):
    use_team(monkeypatch, ScriptedOrchestrator())
    assert run(project) == 3
    before = run_log.read_bytes()
    assert resume_cli.main(["--thread", "t", "--show"]) == 3
    assert run_log.read_bytes() == before
    assert f"Log: {run_log}\n" in capsys.readouterr().err


@pytest.mark.parametrize("how", [["--show"], [], ["--decision", "approve"]])
def test_a_command_that_is_refused_leaves_no_log_behind(cli, monkeypatch, run_log, how):
    use_team(monkeypatch, ScriptedOrchestrator())
    with pytest.raises(SystemExit):
        resume_cli.main(["--thread", "never-ran", *how])
    assert not run_log.parent.parent.exists()


def test_the_log_file_is_let_go_when_the_command_ends(cli, monkeypatch, project, run_log):
    use_team(monkeypatch, ScriptedOrchestrator())
    handlers = list(logging.getLogger().handlers)
    assert run(project) == 3
    assert logging.getLogger().handlers == handlers
    run_log.unlink()  # Windows refuses to delete a file that is still open


def test_the_log_is_let_go_when_the_run_is_cut_off(cli, monkeypatch, project, run_log):
    class CutOff(ScriptedOrchestrator):
        def with_structured_output(self, schema, method: str):
            def respond(messages):
                raise KeyboardInterrupt

            return RunnableLambda(respond)

    use_team(monkeypatch, CutOff())
    handlers = list(logging.getLogger().handlers)
    with pytest.raises(KeyboardInterrupt):
        run(project)
    assert logging.getLogger().handlers == handlers
    assert "nexus.run INFO start graph=team thread=t" in run_log.read_text(encoding="utf-8")


def test_the_log_is_beside_the_runs_command_logs(isolated_runs_db):
    from nexus import commands

    logs = isolated_runs_db.parent / "logs"
    assert run_cli.run_log_path("t") == logs / "t" / "run.log"
    # The same folder name as the command logs use, whatever the thread is called.
    assert run_cli.run_log_path("a/b:c d") == logs / "a_b_c_d" / "run.log"
    assert commands.log_stem("a/b:c d", 1, "compile").parent == logs / "a_b_c_d"


def test_text_outside_the_windows_code_page_is_logged_as_it_is(cli, monkeypatch, project, run_log):
    orch = ScriptedOrchestrator(decide("finish", answer="Done.", reason="\u26a0\ufe0f caf\u00e9"))
    use_team(monkeypatch, orch)
    assert run(project) == 0
    assert "reason=\u26a0\ufe0f caf\u00e9\n" in run_log.read_text(encoding="utf-8")


# --- a long error -------------------------------------------------------------------


class Raises(ScriptedOrchestrator):
    """An orchestrator whose step raises an error that carries a lot of data,
    as a decode error carries the bytes it was reading."""

    def with_structured_output(self, schema, method: str):
        def respond(messages):
            raise ValueError("misread: " + "0123456789" * 600)

        return RunnableLambda(respond)


def test_a_long_error_is_cut_when_it_is_printed(cli, monkeypatch, project, capsys, run_log):
    """A saved error can hold what the step was reading: a real one printed 6 KB
    of a project file (2026-12-20). The log file has it in full."""
    use_team(monkeypatch, Raises())
    assert run(project) == 3
    live = capsys.readouterr().err
    assert resume_cli.main(["--thread", "t", "--show"]) == 3
    saved = capsys.readouterr().err
    full = repr(ValueError("misread: " + "0123456789" * 600))
    assert run_cli.ERROR_SHOWN == 500 and len(full) == 6023
    assert f"Stopped at step orchestrator: {full[:500]}... (5,523 more characters)\n" in saved
    assert "0123456789" * 49 not in saved
    assert "0123456789" * 49 not in live.split("Traceback")[0]
    assert "0123456789" * 600 in run_log.read_text(encoding="utf-8")  # the traceback, in full


def test_a_long_error_is_cut_in_the_json_result_too(cli, monkeypatch, project, capsys):
    use_team(monkeypatch, Raises())
    assert run(project, "--json") == 3
    error = json.loads(capsys.readouterr().out)["error"]
    full = "ValueError: misread: " + "0123456789" * 600
    assert error == full[:500] + "... (5,521 more characters)"


def test_an_error_that_fits_is_printed_whole(cli, monkeypatch, project, capsys):
    use_team(monkeypatch, ScriptedOrchestrator())
    assert run(project) == 3
    capsys.readouterr()
    assert resume_cli.main(["--thread", "t", "--show"]) == 3
    assert "Stopped at step orchestrator: IndexError('pop from empty list')\n" in (
        capsys.readouterr().err
    )
