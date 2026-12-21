"""An approved batch that fails a ``verify`` command is undone.

Before, a failed ``verify`` left the project holding a change that doesn't
build, until the engineer's next batch was approved (the run of 2026-10-08:
``compile`` failed 12 seconds after the batch was written).

Now nexus puts every file of the batch back and runs the failed command once
more on the restored project. If it passes there, the batch broke it: the
batch stays undone and is kept for the engineer. If it does not pass there
either, nothing shows the batch broke it, so the batch is written again, as
the user approved it. Each stage is its own step. Scripted models and a fake
check command: no API calls.
"""

import sys
import textwrap
from pathlib import Path

import pytest

from nexus.pipelines import team
from nexus.project_fs import Private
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
from tests.test_commands import write_config

ORIGINAL = b"class Jump {\r\n    float Speed = 10f;\r\n}\r\n"
CHANGED = ORIGINAL.replace(b"10f", b"12f")

# A check whose result depends on what the project holds, as a compile does.
CHECK = textwrap.dedent(
    """\
    import os, sys, time
    mode = sys.argv[1]
    runs = int(open("runs.txt").read()) if os.path.exists("runs.txt") else 0
    open("runs.txt", "w").write(str(runs + 1))
    changed = "12f" in open("Jump.cs").read()
    if mode == "compiles" and not changed:
        print("build ok")
    elif mode == "compiles":
        print("Jump.cs(2,19): error CS0029: 12f is too high")
        sys.exit(1)
    elif mode == "broken":
        print("error: the build tool is broken")
        sys.exit(1)
    elif mode == "was_failing":
        print("Old.cs(1,1): error CS0246: no type Old")
        print("Old.cs(9,1): error CS0103: no name old")
        sys.exit(1)
    elif mode == "was_failing_and_the_batch_adds_one":
        print("Old.cs(1,1): error CS0246: no type Old")
        if changed:
            print("Jump.cs(2,19): error CS0029: 12f is too high")
        sys.exit(1)
    elif mode == "as_unity":
        # As Unity does: a .meta beside each file and folder that has none, and
        # no .meta whose file or folder is gone.
        for folder, _, files in os.walk("New"):
            for name in files:
                if name.endswith(".meta") and not os.path.exists(os.path.join(folder, name[:-5])):
                    os.remove(os.path.join(folder, name))
                elif not name.endswith(".meta"):
                    open(os.path.join(folder, name + ".meta"), "w").write("guid")
        if os.path.isdir("New"):
            open("New.meta", "w").write("guid")
        elif os.path.exists("New.meta"):
            os.remove("New.meta")
        if changed:
            print("Jump.cs(2,19): error CS0029: 12f is too high")
            sys.exit(1)
        print("build ok")
    elif mode == "reformats":
        open("Jump.cs", "w").write("reformatted by the check\\n")
        sys.exit(1)
    elif mode == "hangs_the_second_time":
        if runs:
            time.sleep(30)
        sys.exit(1)
    elif mode == "reformats_the_second_time":
        if runs:
            open("Jump.cs", "w").write("reformatted by the check\\n")
        sys.exit(1)
    elif mode == "hangs":
        time.sleep(30)
    """
)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "check.py").write_text(CHECK)
    (root / "Jump.cs").write_bytes(ORIGINAL)
    return root


def with_check(tmp_path, project, mode: str, verify: str = '["check"]', timeout: int = 60):
    write_config(
        tmp_path / "projects",
        project,
        f"""\
        verify = {verify}

        [commands.check]
        description = "Compile."
        run = [PYTHON, "check.py", "{mode}"]
        timeout = {timeout}

        [commands.later]
        description = "Runs after check."
        run = [PYTHON, "-c", "open('later.txt', 'w').write('ran')"]
        """,
    )


def edit_jump(old="10f", new="12f", report="Raised Speed."):
    return scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string=old, new_string=new),
        final(report),
    )


def make_graph(tmp_path, orchestrator, engineers):
    queue = list(engineers)

    def model_for(role):
        if role == "review":
            return reviewing()
        return orchestrator if role == "orchestrator" else queue.pop(0)

    builder = team.build(model_for=model_for, projects_dir=tmp_path / "projects")
    return builder.compile(name="team")


def approve(graph):
    return resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)


def change_and_approve(project, tmp_path, *decisions, engineers=None):
    orch = ScriptedOrchestrator(decide("engineer", brief="Set Speed to 12f."), *decisions)
    graph = make_graph(tmp_path, orch, engineers or [edit_jump()])
    inputs = {"request": "Make jumps higher", "project": str(project)}
    assert run_pipeline(graph, "t", inputs, open_runs_db()).status == "waiting"
    return orch, graph, approve(graph)


def verify_reports(result) -> list[dict]:
    return [r for r in result.state["reports"] if r["role"] == "verify"]


def runs_of_the_check(project) -> int:
    return int((project / "runs.txt").read_text())


FINISH = decide("finish", answer="Stopped.")


# --- the batch broke the check ----------------------------------------------------


def test_a_batch_that_breaks_a_verify_command_is_undone(project, tmp_path):
    with_check(tmp_path, project, "compiles")
    orch, _, result = change_and_approve(project, tmp_path, FINISH)

    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL  # byte for byte, CRLF included
    failed, undone, again = verify_reports(result)
    assert failed["brief"] == "Run automatically after the change was applied: check"
    assert "Result: FAILED, exit code 1" in failed["report"]
    assert "error CS0029" in failed["report"]
    assert undone == {
        "role": "verify",
        "brief": "Undo the change, because check failed with it",
        "report": (
            "`check` failed with the batch in the project, so the batch was "
            "undone: /Jump.cs is as it was before the batch. `check` now runs again, "
            "on the project without the batch."
        ),
    }
    assert again["brief"] == "Run again without the change: check"
    assert "Result: succeeded, exit code 0" in again["report"]
    assert again["report"].endswith(
        "`check` passes without the batch, so the batch is what broke it. The batch "
        "stays undone: the project is as it was before it. The batch is kept: an "
        "engineer sent now starts from it, staged again."
    )
    assert runs_of_the_check(project) == 2
    told = user_text(orch.calls[-1][1])
    assert "the batch is what broke it" in told and "error CS0029" in told


def test_each_run_of_the_check_keeps_its_own_log(project, tmp_path):
    with_check(tmp_path, project, "compiles")
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    failed, _, again = verify_reports(result)
    first, second = (
        Path(report["report"].split("Full log: ", 1)[1].splitlines()[0])
        for report in (failed, again)
    )
    # Each log is numbered as its report is: engineer, review, user, then these.
    assert (first.name, second.name) == ("4-check.log", "6-check.log")
    assert "error CS0029" in first.read_text() and "build ok" in second.read_text()


def test_the_undone_batch_is_kept_for_the_engineer(project, tmp_path):
    with_check(tmp_path, project, "compiles")
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    assert result.state["unapplied"] == {
        "batch": [{"path": "/Jump.cs", "before": ORIGINAL.decode(), "after": CHANGED.decode()}],
        "note": "",
        "approved": True,
        "unasked": False,
        "undone": "check",
    }
    assert result.state["applied"] == {}
    assert result.state["undo"] == {}


def test_the_engineer_sent_after_an_undo_starts_from_its_batch(project, tmp_path):
    with_check(tmp_path, project, "compiles")
    # "12f" exists only in the undone batch, so this edit works only if it was staged again.
    second = edit_jump("12f", "11f", "Speed is now 11.")
    orch, graph, result = change_and_approve(
        project,
        tmp_path,
        decide("engineer", brief="check failed: error CS0029: 12f is too high. Use 11f."),
        decide("finish", answer="Speed is 11."),
        engineers=[edit_jump(), second],
    )

    assert result.status == "waiting"  # the fixed batch needs its own approval
    message = second.seen_prompts[0][-1].text
    assert message == (
        "check failed: error CS0029: 12f is too high. Use 11f.\n\n"
        "<earlier_batch>\n"
        "You staged a batch for this work earlier. The user approved it and it was written, "
        "but the project's check `check` then failed with it and passed without it. So the "
        "batch was undone: the project is as it was before your batch.\n"
        "It is staged again: /Jump.cs. `read_file` shows your earlier versions. Fix what "
        "made `check` fail (the brief above says what) and keep the rest of the batch.\n"
        "</earlier_batch>"
    )
    assert "+    float Speed = 11f;" in result.waiting_for["diff"]

    result = approve(graph)
    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.replace(b"10f", b"11f")
    assert "Result: succeeded" in verify_reports(result)[-1]["report"]
    assert result.state["unapplied"] == {}


def test_the_note_after_an_undo_names_a_file_that_changed_since():
    kept = {"batch": [], "note": "", "approved": True, "undone": "check"}
    note = team.earlier_batch_note(kept, [], ["/Jump.cs"])

    assert note == (
        "<earlier_batch>\n"
        "You staged a batch for this work earlier. The user approved it and it was written, "
        "but the project's check `check` then failed with it and passed without it. So the "
        "batch was undone: the project is as it was before your batch.\n"
        "Not staged again, because the project's file changed since: /Jump.cs. Read each as "
        "it is now and make your change to it again.\n"
        "</earlier_batch>"
    )


def test_an_undo_removes_new_files_and_folders_and_restores_deleted_files(project, tmp_path):
    with_check(tmp_path, project, "compiles")
    (project / "Old.cs").write_bytes(b"class Old {}\r\n")
    (project / "Kept").mkdir()
    (project / "Kept" / "Here.cs").write_bytes(b"class Here {}\n")
    from langchain_core.messages import AIMessage

    def call(i, name, **args):
        return {"name": name, "args": args, "id": str(i)}

    engineer = scripted(
        AIMessage(
            content="",
            tool_calls=[
                call(0, "edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
                call(1, "write_file", file_path="/New/Deep/Added.cs", content="class Added {}\n"),
                call(2, "write_file", file_path="/Kept/Also.cs", content="class Also {}\n"),
                call(3, "delete", file_path="/Old.cs"),
            ],
        ),
        final("Done."),
    )
    _, _, result = change_and_approve(project, tmp_path, FINISH, engineers=[engineer])

    assert (project / "Jump.cs").read_bytes() == ORIGINAL
    assert (project / "Old.cs").read_bytes() == b"class Old {}\r\n"
    assert not (project / "New").exists()  # the folders the batch made are gone too
    assert sorted(p.name for p in (project / "Kept").iterdir()) == ["Here.cs"]
    undone = verify_reports(result)[1]["report"]
    assert "/Jump.cs, /Kept/Also.cs, /New/Deep/Added.cs, /Old.cs are as they were" in undone


def test_an_undo_leaves_what_the_check_wrote_beside_the_new_files(project, tmp_path):
    """Unity, impact's check, writes a .meta file beside each new file and
    folder. Those are not the batch's files, so an undo leaves them, and the
    folder that holds them; the engineer's next batch is written there."""
    with_check(tmp_path, project, "as_unity")
    from langchain_core.messages import AIMessage

    edit = {"file_path": "/Jump.cs", "old_string": "10f", "new_string": "12f"}
    added = {"file_path": "/New/Added.cs", "content": "class Added {}\n"}
    first = scripted(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "edit_file", "args": edit, "id": "0"},
                {"name": "write_file", "args": added, "id": "1"},
            ],
        ),
        final("Done."),
    )
    _, graph, result = change_and_approve(
        project,
        tmp_path,
        decide("engineer", brief="check failed: 12f is too high. Use 11f."),
        decide("finish", answer="Speed is 11."),
        engineers=[first, edit_jump("12f", "11f", "Speed is now 11.")],
    )

    assert result.status == "waiting"  # the fixed batch needs its own approval
    _, undone, again = verify_reports(result)
    assert "/Jump.cs, /New/Added.cs are as they were before the batch" in undone["report"]
    assert "so the batch is what broke it" in again["report"]
    assert (project / "Jump.cs").read_bytes() == ORIGINAL
    # The folder was not empty when the batch was undone: it held Added.cs.meta,
    # which the check itself removed when it ran again.
    assert list((project / "New").iterdir()) == []
    assert (project / "New.meta").exists()

    result = approve(graph)
    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL.replace(b"10f", b"11f")
    assert sorted(p.name for p in (project / "New").iterdir()) == ["Added.cs", "Added.cs.meta"]
    assert "Result: succeeded" in verify_reports(result)[-1]["report"]


# --- the check fails without the batch too ------------------------------------------


def test_a_check_that_fails_without_the_batch_too_gets_the_batch_written_again(project, tmp_path):
    with_check(tmp_path, project, "broken")
    orch, _, result = change_and_approve(project, tmp_path, FINISH)

    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == CHANGED  # as the user approved it
    failed, undone, again, rewritten = verify_reports(result)
    assert "Result: FAILED" in failed["report"] and "Result: FAILED" in again["report"]
    assert "the batch was undone" in undone["report"]
    assert rewritten == {
        "role": "verify",
        "brief": "Write the change again",
        "report": (
            "`check` fails without the batch too, so it was failing before this change; "
            "whether the batch adds errors of its own shows in the two reports above (the "
            "second sets their error lines against each other, where both runs printed "
            "some). The batch is written again, as the user approved it: /Jump.cs."
        ),
    }
    assert runs_of_the_check(project) == 2
    assert result.state["unapplied"] == {}
    assert result.state["applied"] == {}
    assert result.state["undo"] == {}
    assert "it was failing before this change" in user_text(orch.calls[-1][1])


def test_the_second_report_says_so_when_the_errors_are_the_same(project, tmp_path):
    """The run of 2026-12-20 printed the same 16 errors twice for each of four
    batches, and the orchestrator had to compare them by eye."""
    with_check(tmp_path, project, "was_failing")
    orch, _, result = change_and_approve(project, tmp_path, FINISH)

    failed, _, again, _ = verify_reports(result)
    assert "Errors (2 unique):\n  Old.cs(1,1): error CS0246: no type Old\n" in failed["report"]
    same = "Errors (2 unique): the same as with the batch (that run's report lists them)."
    assert same in again["report"]
    assert "Errors (2 unique):\n" not in again["report"]
    assert same in user_text(orch.calls[-1][1])


def test_the_second_report_names_the_errors_only_the_batch_has(project, tmp_path):
    with_check(tmp_path, project, "was_failing_and_the_batch_adds_one")
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    failed, _, again, _ = verify_reports(result)
    assert "Errors (2 unique):" in failed["report"]
    assert (
        "Errors (1 unique): 1 of them also with the batch.\n"
        "Only with the batch (1):\n"
        "  Jump.cs(2,19): error CS0029: 12f is too high\n"
    ) in again["report"]
    assert (project / "Jump.cs").read_bytes() == CHANGED  # written again all the same


def test_the_first_report_of_a_check_is_never_a_comparison(project, tmp_path):
    """Also for a second batch in the same run: each batch's check is compared
    with its own run without the batch, and with nothing else."""
    with_check(tmp_path, project, "was_failing")
    _, _, result = change_and_approve(project, tmp_path, FINISH)
    failed, _, again, _ = verify_reports(result)
    assert "batch" not in failed["report"]
    assert result.state["undo"] == {}


def test_a_check_that_gives_no_result_the_second_time_gets_the_batch_written_again(
    project, tmp_path
):
    # Its first run has to end inside the limit, also on a busy PC, where a
    # child Python can take more than a second to start.
    with_check(tmp_path, project, "hangs_the_second_time", timeout=5)
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    assert (project / "Jump.cs").read_bytes() == CHANGED
    *_, again, rewritten = verify_reports(result)
    assert "TIMED OUT" in again["report"]
    assert rewritten["report"] == (
        "`check` gave no result without the batch (see the report before this one), so "
        "nothing shows that the batch broke it. The batch is written again, as the user "
        "approved it: /Jump.cs."
    )


def test_a_batch_that_cannot_be_written_again_is_kept(project, tmp_path):
    with_check(tmp_path, project, "reformats_the_second_time")
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    assert (project / "Jump.cs").read_text() == "reformatted by the check\n"
    rewritten = verify_reports(result)[-1]
    assert rewritten["report"] == (
        "`check` fails without the batch too, so it was failing before this change; "
        "whether the batch adds errors of its own shows in the two reports above (the "
        "second sets their error lines against each other, where both runs printed "
        "some). But the "
        "batch could not be written again, because these files changed in the meantime: "
        "/Jump.cs. Nothing was written. The batch is kept: an engineer sent now starts "
        "from it, staged again except for those files."
    )
    assert result.state["unapplied"]["approved"] is True
    assert "undone" not in result.state["unapplied"]
    assert result.state["unapplied"]["batch"][0]["path"] == "/Jump.cs"


# --- when nothing is undone -----------------------------------------------------------


def test_a_check_that_passes_undoes_nothing(project, tmp_path):
    with_check(tmp_path, project, "compiles")
    engineer = edit_jump("10f", "11f")
    _, _, result = change_and_approve(project, tmp_path, FINISH, engineers=[engineer])

    assert (project / "Jump.cs").read_bytes() == ORIGINAL.replace(b"10f", b"11f")
    (passed,) = verify_reports(result)
    assert "Result: succeeded" in passed["report"]
    assert runs_of_the_check(project) == 1
    assert result.state["applied"] == {}
    assert result.state["undo"] == {}


def test_a_check_that_timed_out_undoes_nothing(project, tmp_path):
    with_check(tmp_path, project, "hangs", timeout=1)
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    assert (project / "Jump.cs").read_bytes() == CHANGED
    (timed_out,) = verify_reports(result)
    assert "TIMED OUT" in timed_out["report"]
    assert runs_of_the_check(project) == 1
    assert result.state["applied"] == {}


def test_a_check_that_could_not_start_undoes_nothing(project, tmp_path, monkeypatch):
    with_check(tmp_path, project, "compiles")

    def vanished(prepared):
        raise FileNotFoundError("tool vanished")

    monkeypatch.setattr(team.commands, "run_prepared", vanished)
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    assert (project / "Jump.cs").read_bytes() == CHANGED
    (report,) = verify_reports(result)
    assert "could not start: tool vanished" in report["report"]


def test_a_check_that_cannot_be_prepared_undoes_nothing(project, tmp_path):
    write_config(
        tmp_path / "projects",
        project,
        """\
        verify = ["check"]

        [commands.check]
        description = "d"
        run = ["no-such-program-here"]
        """,
    )
    _, _, result = change_and_approve(project, tmp_path, FINISH)

    assert (project / "Jump.cs").read_bytes() == CHANGED
    (report,) = verify_reports(result)
    assert report["report"].startswith("Not run:")


def test_a_file_the_check_changed_is_not_overwritten_by_an_undo(project, tmp_path):
    with_check(tmp_path, project, "reformats")
    orch, _, result = change_and_approve(project, tmp_path, FINISH)

    assert (project / "Jump.cs").read_text() == "reformatted by the check\n"
    failed, not_undone = verify_reports(result)
    assert not_undone["report"] == (
        "`check` failed with the batch in the project, but the batch was not "
        "undone: these files no longer hold what the batch wrote, and putting them back "
        "would lose what changed them: /Jump.cs. Nothing was put back; the project holds "
        "the batch and those changes."
    )
    assert runs_of_the_check(project) == 1  # not run again: there was nothing to compare
    assert result.state["unapplied"] == {}
    assert result.state["applied"] == {}
    assert result.state["undo"] == {}
    assert "the batch was not undone" in user_text(orch.calls[-1][1])


def test_an_undo_is_all_or_nothing(project, tmp_path):
    """One file of the batch changed since it was written: the other is not put back either."""
    with_check(tmp_path, project, "reformats")
    from langchain_core.messages import AIMessage

    engineer = scripted(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "edit_file",
                    "args": {"file_path": "/Jump.cs", "old_string": "10f", "new_string": "12f"},
                    "id": "0",
                },
                {
                    "name": "write_file",
                    "args": {"file_path": "/New.cs", "content": "class New {}\n"},
                    "id": "1",
                },
            ],
        ),
        final("Done."),
    )
    change_and_approve(project, tmp_path, FINISH, engineers=[engineer])

    assert (project / "New.cs").exists()  # still there: nothing was put back


def test_the_commands_after_a_failed_one_do_not_run(project, tmp_path):
    with_check(tmp_path, project, "broken", verify='["check", "later"]')
    change_and_approve(project, tmp_path, FINISH)

    assert not (project / "later.txt").exists()


def test_undoing_does_not_use_up_rounds(project, tmp_path):
    with_check(tmp_path, project, "compiles")
    orch = ScriptedOrchestrator(decide("engineer", brief="b"), FINISH)
    graph = make_graph(tmp_path, orch, [edit_jump()])
    inputs = {"request": "r", "project": str(project), "max_rounds": 2}
    run_pipeline(graph, "t", inputs, open_runs_db())
    approve(graph)

    assert "<rounds_left>1</rounds_left>" in user_text(orch.calls[-1][1])


def test_a_tester_command_that_fails_undoes_nothing(project, tmp_path):
    """Only ``verify`` commands undo: a command the orchestrator chose is a
    question it asked, not a check on a batch."""
    write_config(
        tmp_path / "projects",
        project,
        f"""\
        [commands.check]
        description = "Compile."
        run = [{sys.executable!r}, "check.py", "compiles"]
        approval = "auto"
        """,
    )
    _, _, result = change_and_approve(project, tmp_path, decide("tester", command="check"), FINISH)

    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert [r["role"] for r in result.state["reports"]][-1] == "tester"


# --- each stage is its own step -------------------------------------------------------


def stopping_at(monkeypatch, call_number: int):
    """Make the given run of a command raise, as a crash of nexus itself would."""
    real, seen = team.commands.run_prepared, []

    def crashing(prepared):
        seen.append(prepared.name)
        if len(seen) == call_number:
            raise RuntimeError("nexus was killed here")
        return real(prepared)

    monkeypatch.setattr(team.commands, "run_prepared", crashing)
    return seen


def test_a_run_that_stops_while_checking_again_resumes_there(project, tmp_path, monkeypatch):
    with_check(tmp_path, project, "compiles")
    stopping_at(monkeypatch, 2)
    orch, graph, failed = change_and_approve(project, tmp_path, FINISH)

    assert failed.status == "failed"
    assert failed.failed_node == "recheck"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL  # the undo is already saved
    assert len(verify_reports(failed)) == 2

    result = resume_pipeline("t", None, open_runs_db(), graph=graph)
    assert result.status == "completed"
    assert len(verify_reports(result)) == 3
    assert "the batch is what broke it" in verify_reports(result)[-1]["report"]
    assert (project / "Jump.cs").read_bytes() == ORIGINAL
    assert len(orch.calls) == 2  # the engineer round and the finish: nothing ran twice


def failing_once(monkeypatch, name: str, on_call: int = 1):
    """Make the pipeline's own ``name`` raise on its given call, as a crash would."""
    real, calls = getattr(team, name), []

    def crashing(*args, **kwargs):
        calls.append(1)
        if len(calls) == on_call:
            raise RuntimeError("nexus was killed here")
        return real(*args, **kwargs)

    monkeypatch.setattr(team, name, crashing)


def test_a_run_that_stops_while_undoing_resumes_there(project, tmp_path, monkeypatch):
    with_check(tmp_path, project, "compiles")
    failing_once(monkeypatch, "undo_changes")
    _, graph, failed = change_and_approve(project, tmp_path, FINISH)

    assert failed.status == "failed"
    assert failed.failed_node == "undo"
    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert runs_of_the_check(project) == 1

    result = resume_pipeline("t", None, open_runs_db(), graph=graph)
    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL
    assert runs_of_the_check(project) == 2  # the failed run was not repeated, the recheck ran
    assert len(verify_reports(result)) == 3


def test_a_run_that_stops_while_writing_again_resumes_there(project, tmp_path, monkeypatch):
    with_check(tmp_path, project, "broken")
    failing_once(monkeypatch, "apply_changes", on_call=2)  # the first call is apply's
    _, graph, failed = change_and_approve(project, tmp_path, FINISH)

    assert failed.status == "failed"
    assert failed.failed_node == "reapply"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL  # undone, not yet written again
    assert runs_of_the_check(project) == 2

    result = resume_pipeline("t", None, open_runs_db(), graph=graph)
    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert runs_of_the_check(project) == 2  # no command ran again
    assert "written again" in verify_reports(result)[-1]["report"]


# --- a batch that may no longer be touched -------------------------------------------


def test_a_batch_whose_file_became_private_is_not_undone(project, tmp_path, monkeypatch):
    with_check(tmp_path, project, "compiles")
    orch = ScriptedOrchestrator(decide("engineer", brief="b"), FINISH)
    graph = make_graph(tmp_path, orch, [edit_jump()])
    run_pipeline(graph, "t", {"request": "r", "project": str(project)}, open_runs_db())

    real, calls = team.commands.private_of, []

    def private_later(project_dir, projects_dir):
        calls.append(1)
        if len(calls) == 1:  # apply: the file may still be changed
            return real(project_dir, projects_dir)
        return Private(("Jump.cs",))

    monkeypatch.setattr(team.commands, "private_of", private_later)
    result = approve(graph)

    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert verify_reports(result)[-1]["report"] == (
        "`check` failed with the batch in the project, but the batch was not "
        "undone: '/Jump.cs' is private in this project; agents may not open it. Nothing "
        "was put back; the project holds the batch."
    )
    assert runs_of_the_check(project) == 1
    assert result.state["applied"] == {} and result.state["undo"] == {}


def test_a_batch_whose_file_became_private_is_not_written_again(project, tmp_path, monkeypatch):
    """As when a batch is applied: a file the user has marked private since is
    not written, and the run stops there."""
    with_check(tmp_path, project, "broken")
    orch = ScriptedOrchestrator(decide("engineer", brief="b"), FINISH)
    graph = make_graph(tmp_path, orch, [edit_jump()])
    run_pipeline(graph, "t", {"request": "r", "project": str(project)}, open_runs_db())

    real, calls = team.commands.private_of, []

    def private_later(project_dir, projects_dir):
        calls.append(1)
        if len(calls) <= 2:  # apply and undo
            return real(project_dir, projects_dir)
        return Private(("Jump.cs",))

    monkeypatch.setattr(team.commands, "private_of", private_later)
    result = approve(graph)

    assert (result.status, result.failed_node) == ("failed", "reapply")
    assert "'/Jump.cs' is private in this project" in (result.error or "")
    assert (project / "Jump.cs").read_bytes() == ORIGINAL
