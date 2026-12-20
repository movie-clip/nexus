"""A reviewed batch is written without asking, where the project allows it.

Until 2026-12-19 every engineer batch paused for the user's approval. In the
real runs looked at, the user approved 8 of 8 batches, and one run spent about
24 of its 37 minutes waiting (the user, 2026-12-19: nexus should continue until
the request is done and ask only what it can't decide).

Now a project's config may say ``changes = "auto"``. A batch is then written
at once when its review found no problems, it deletes no file, and the project
is a git repository where none of the batch's files holds uncommitted changes
that the run did not make itself; otherwise the run pauses as before and says
why. (Until 2026-12-20 any uncommitted change in the project made every batch
ask; the first real run on impact paused for that, over the user's own notes.
Until later that day git was asked once, when the run began, so a file changed
after that counted as clean: in a follow-up, or while the run worked.) The
choice is made once, right after the review, and saved with the run. Scripted
models and a fake check command: no API calls.
"""

import os
from typing import cast

import pytest

from nexus import __main__ as nexus_cli
from nexus import commands
from nexus.errors import InputError
from nexus.pipelines import team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline
from nexus.staging import StagedBackend
from tests.fakes import (
    ScriptedOrchestrator,
    decide,
    final,
    review_reply,
    reviewing,
    scripted,
    tool_call,
    user_text,
)
from tests.test_commands import write_config
from tests.test_revision import git, needs_git
from tests.test_team_undo import CHECK

pytestmark = needs_git

ORIGINAL = b"class Jump {\r\n    float Speed = 10f;\r\n}\r\n"
CHANGED = ORIGINAL.replace(b"10f", b"12f")
OLD = b"class Old {}\r\n"
REQUEST = "Make jumps higher"
BRIEF = "Set Speed to 12f in /Jump.cs."
APPLIED = (
    'Applied without asking the user (the project sets changes = "auto" and the review '
    "found no problems): /Jump.cs."
)
FINISH = decide("finish", answer="Speed is now 12.")


@pytest.fixture
def project(tmp_path):
    """A git repository with one commit and nothing uncommitted."""
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_bytes(ORIGINAL)
    (root / "Old.cs").write_bytes(OLD)
    (root / "check.py").write_text(CHECK)
    (root / ".gitignore").write_text("runs.txt\n")
    git(root, "init", "-q")
    git(root, "config", "core.autocrlf", "false")
    git(root, "add", ".")
    git(root, "commit", "-qm", "init")
    return root


def configure(tmp_path, project, changes: str | None = "auto", check: str | None = None):
    lines = [f'changes = "{changes}"'] if changes else []
    if check:
        lines += [
            'verify = ["check"]',
            "",
            "[commands.check]",
            'description = "Compile."',
            f'run = [PYTHON, "check.py", "{check}"]',
            "timeout = 60",
        ]
    write_config(tmp_path / "projects", project, "\n".join(lines) + "\n")


def edit_jump(old="10f", new="12f", report="Raised Speed."):
    return scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string=old, new_string=new),
        final(report),
    )


def make_graph(tmp_path, orchestrator, engineers, reviews=None):
    """The team with scripted models: each engineer dispatch takes the next of
    ``engineers``; each review the next of ``reviews``, or finds no problems."""
    engineers, reviews = list(engineers), list(reviews or [])

    def model_for(role):
        if role == "orchestrator":
            return orchestrator
        if role == "review":
            return reviews.pop(0) if reviews else reviewing()
        return engineers.pop(0)

    builder = team.build(model_for=model_for, projects_dir=tmp_path / "projects")
    return builder.compile(name="team")


def run(project, tmp_path, *decisions, engineers=None, reviews=None, **inputs):
    orch = ScriptedOrchestrator(decide("engineer", brief=BRIEF), *(decisions or [FINISH]))
    graph = make_graph(tmp_path, orch, engineers or [edit_jump()], reviews)
    start = {"request": REQUEST, "project": str(project), **inputs}
    return orch, graph, run_pipeline(graph, "t", start, open_runs_db())


def roles(result) -> list[str]:
    return [r["role"] for r in result.state["reports"]]


def report_of(result, role: str) -> dict:
    return next(r for r in reversed(result.state["reports"]) if r["role"] == role)


# --- written without asking -------------------------------------------------------


def test_a_reviewed_batch_is_written_without_asking_where_the_project_allows_it(project, tmp_path):
    configure(tmp_path, project)
    orch, _, result = run(project, tmp_path)

    assert result.status == "completed"  # no pause
    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert roles(result) == ["engineer", "review", "apply"]
    assert report_of(result, "apply") == {
        "role": "apply",
        "brief": "Apply the reviewed batch without asking the user",
        "report": APPLIED,
    }
    assert result.state["review"]["unasked"] is True
    assert result.state["review"]["why_asked"] == ""
    assert result.state["unasked"] == [["/Jump.cs"]]
    told = user_text(orch.calls[-1][1])
    assert '<report n="3" role="apply">' in told and APPLIED in told


@pytest.mark.parametrize("changes", ["ask", None])
def test_a_project_that_does_not_say_auto_asks_as_before(project, tmp_path, changes):
    configure(tmp_path, project, changes)
    _, graph, result = run(project, tmp_path)

    assert result.status == "waiting"
    assert result.state["review"]["unasked"] is False
    assert result.state["review"]["why_asked"] == ""  # nothing to explain: it always asks
    assert "why" not in result.waiting_for
    assert (project / "Jump.cs").read_bytes() == ORIGINAL

    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)
    assert roles(result) == ["engineer", "review", "user"]
    assert result.state.get("unasked", []) == []


def test_a_project_without_a_config_asks(project, tmp_path):
    _, _, result = run(project, tmp_path)
    assert result.status == "waiting"
    assert result.state["review"]["unasked"] is False


def test_writing_without_asking_uses_no_round(project, tmp_path):
    configure(tmp_path, project)
    _, _, result = run(project, tmp_path)
    assert team.rounds_used(result.state) == 1  # the engineer; not the review or the write


def test_the_checks_run_after_a_batch_written_without_asking(project, tmp_path):
    configure(tmp_path, project, check="broken")  # fails with and without the batch
    _, _, result = run(project, tmp_path)

    assert result.status == "completed"
    assert roles(result) == ["engineer", "review", "apply", "verify", "verify", "verify", "verify"]
    assert (project / "Jump.cs").read_bytes() == CHANGED  # written again
    for report in result.state["reports"]:
        assert "approved" not in report["brief"] + report["report"]  # nobody approved it
    assert report_of(result, "verify")["report"].endswith("The batch is written again: /Jump.cs.")
    assert result.state["unasked"] == [["/Jump.cs"]]


# --- the user is still asked ------------------------------------------------------


def asked(result) -> str:
    assert result.status == "waiting"
    assert result.state["review"]["unasked"] is False
    assert result.waiting_for["why"] == result.state["review"]["why_asked"]
    return result.waiting_for["why"]


def test_a_batch_whose_review_still_found_problems_is_shown_to_the_user(project, tmp_path):
    configure(tmp_path, project)
    problems = [reviewing("fix", "Speed must be 14f."), reviewing("fix", "Speed must be 14f.")]
    engineers = [edit_jump(), scripted(final("The brief says 12f; kept."))]
    _, _, result = run(project, tmp_path, engineers=engineers, reviews=problems)

    assert asked(result) == "the review still found problems"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL


def test_a_batch_fixed_after_its_review_is_written_without_asking(project, tmp_path):
    configure(tmp_path, project)
    reviews = [reviewing("fix", "Speed must be 14f."), reviewing("ok")]
    engineers = [edit_jump(), edit_jump("12f", "14f", "Raised it to 14.")]
    _, _, result = run(project, tmp_path, engineers=engineers, reviews=reviews)

    assert result.status == "completed"
    assert roles(result) == ["engineer", "review", "fix", "review", "apply"]
    assert b"14f" in (project / "Jump.cs").read_bytes()


def test_a_batch_that_was_not_reviewed_is_shown_to_the_user(project, tmp_path):
    configure(tmp_path, project)
    _, _, result = run(project, tmp_path, reviews=[scripted(final("It looks fine to me."))])
    assert asked(result) == "the batch was not reviewed"


def searching_review(verdict: str = "ok", findings: str = "Nothing wrong with the change."):
    """A reviewer's model that searches once before its verdict."""
    return scripted(tool_call("grep", pattern="Speed"), review_reply(verdict, findings))


def break_the_reviews_search(monkeypatch) -> None:
    def fail(self, *args, **kwargs):
        raise OSError("locked")

    monkeypatch.setattr(StagedBackend, "grep", fail)


def test_a_batch_whose_review_had_a_tool_call_fail_is_shown_to_the_user(
    project, tmp_path, monkeypatch
):
    """The review is what lets a batch be written unseen. One whose search
    failed on a file went on another way, but may have missed what it looked for."""
    configure(tmp_path, project)
    break_the_reviews_search(monkeypatch)
    _, _, result = run(project, tmp_path, reviews=[searching_review()])

    assert asked(result) == "a tool call failed during the review: grep (OSError)"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL
    assert result.state["review"]["verdict"] == "ok"
    assert report_of(result, "review")["report"].endswith(
        "(1 tool call failed inside the tool and returned nothing: grep (OSError). The "
        "agent was told. The run's log has the error.)"
    )


def test_a_review_whose_search_worked_lets_the_batch_through(project, tmp_path):
    configure(tmp_path, project)
    _, _, result = run(project, tmp_path, reviews=[searching_review()])
    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == CHANGED


def test_a_failed_tool_call_in_the_first_review_does_not_count_against_the_second(
    project, tmp_path, monkeypatch
):
    """The fix round's batch is reviewed again; that review decides."""
    configure(tmp_path, project)
    calls = []

    def fail_once(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("locked")
        return original(self, *args, **kwargs)

    original = StagedBackend.grep
    monkeypatch.setattr(StagedBackend, "grep", fail_once)
    reviews = [searching_review("fix", "Speed must be 14f."), searching_review()]
    engineers = [edit_jump(), edit_jump("12f", "14f", "Raised it to 14.")]
    _, _, result = run(project, tmp_path, engineers=engineers, reviews=reviews)
    assert result.status == "completed"
    assert b"14f" in (project / "Jump.cs").read_bytes()


def test_a_project_that_asks_anyway_gives_no_reason(project, tmp_path, monkeypatch):
    configure(tmp_path, project, changes="ask")
    break_the_reviews_search(monkeypatch)
    _, _, result = run(project, tmp_path, reviews=[searching_review()])
    assert result.status == "waiting"
    assert result.state["review"]["why_asked"] == ""


def test_a_batch_that_deletes_a_file_is_shown_to_the_user(project, tmp_path):
    configure(tmp_path, project)
    deleting = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        tool_call("delete", file_path="/Old.cs"),
        final("Raised Speed and removed Old.cs."),
    )
    _, _, result = run(project, tmp_path, engineers=[deleting])

    assert asked(result) == "the batch deletes /Old.cs"
    assert (project / "Old.cs").exists()


def test_a_project_outside_git_means_the_user_is_asked(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "Jump.cs").write_bytes(ORIGINAL)
    configure(tmp_path, folder)
    _, _, result = run(folder, tmp_path)
    assert asked(result) == "the project is not in a git repository with a commit"
    assert result.state["revision"]["uncommitted"] == []


def test_every_reason_is_named(project, tmp_path):
    configure(tmp_path, project)
    (project / "Old.cs").write_bytes(OLD + b"// mine, not committed\r\n")
    deleting = scripted(tool_call("delete", file_path="/Old.cs"), final("Removed Old.cs."))
    not_reviewed = [scripted(final("It looks fine to me."))]
    _, _, result = run(project, tmp_path, engineers=[deleting], reviews=not_reviewed)

    assert asked(result) == (
        "the batch was not reviewed; the batch deletes /Old.cs; "
        "the batch changes /Old.cs, which holds uncommitted changes this run did not make"
    )


# --- uncommitted changes the run did not make ---------------------------------------

MINE = ORIGINAL + b"// mine, not committed\r\n"
WHY_JUMP = "the batch changes /Jump.cs, which holds uncommitted changes this run did not make"


def editing(path: str, old: str, new: str):
    return scripted(
        tool_call("edit_file", file_path=path, old_string=old, new_string=new), final("Done.")
    )


def test_uncommitted_changes_in_other_files_do_not_stop_the_write(project, tmp_path):
    # The first real run (impact, 2026-12-20) paused over the user's own notes.
    configure(tmp_path, project)
    (project / "notes.txt").write_text("mine, not committed")  # git doesn't know it
    (project / "Old.cs").write_bytes(OLD + b"// mine\r\n")  # changed
    _, _, result = run(project, tmp_path)

    assert result.status == "completed"
    assert report_of(result, "apply")["report"] == APPLIED
    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert result.state["revision"]["dirty"] is True
    assert result.state["revision"]["uncommitted"] == ["Old.cs", "notes.txt"]


def test_a_batch_that_changes_a_file_with_uncommitted_changes_is_shown_to_the_user(
    project, tmp_path
):
    configure(tmp_path, project)
    (project / "Jump.cs").write_bytes(MINE)
    _, _, result = run(project, tmp_path)

    assert asked(result) == WHY_JUMP
    assert (project / "Jump.cs").read_bytes() == MINE


def test_a_staged_change_is_an_uncommitted_change(project, tmp_path):
    configure(tmp_path, project)
    (project / "Jump.cs").write_bytes(MINE)
    git(project, "add", "Jump.cs")
    _, _, result = run(project, tmp_path)
    assert asked(result) == WHY_JUMP


def test_a_file_git_does_not_know_yet_is_an_uncommitted_change(project, tmp_path):
    configure(tmp_path, project)
    (project / "Drafts").mkdir()
    (project / "Drafts" / "Draft.cs").write_bytes(b"class Draft {}\r\n")
    engineer = editing("/Drafts/Draft.cs", "Draft {}", "Draft { }")
    _, _, result = run(project, tmp_path, engineers=[engineer])

    assert asked(result) == (
        "the batch changes /Drafts/Draft.cs, which holds uncommitted changes this run did not make"
    )


def test_a_renamed_file_counts_under_both_of_its_names(project, tmp_path):
    configure(tmp_path, project)
    git(project, "mv", "Old.cs", "Older.cs")
    engineer = scripted(
        tool_call("write_file", file_path="/Old.cs", content="class Old2 {}\n"),
        tool_call("edit_file", file_path="/Older.cs", old_string="Old {}", new_string="Older {}"),
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Done."),
    )
    _, _, result = run(project, tmp_path, engineers=[engineer])

    assert result.state["revision"]["uncommitted"] == ["Old.cs", "Older.cs"]
    assert asked(result) == (  # /Jump.cs is in the batch too, and is not named
        "the batch changes /Old.cs, /Older.cs, "
        "which holds uncommitted changes this run did not make"
    )


def test_a_file_the_user_deleted_is_an_uncommitted_change(project, tmp_path):
    configure(tmp_path, project)
    (project / "Old.cs").unlink()
    engineer = scripted(
        tool_call("write_file", file_path="/Old.cs", content="class Old2 {}\n"), final("Done.")
    )
    _, _, result = run(project, tmp_path, engineers=[engineer])
    assert asked(result) == (
        "the batch changes /Old.cs, which holds uncommitted changes this run did not make"
    )


def test_a_new_file_is_written_without_asking(project, tmp_path):
    configure(tmp_path, project)
    (project / "notes.txt").write_text("mine, not committed")
    engineer = scripted(
        tool_call("write_file", file_path="/Fresh.cs", content="class Fresh {}\n"), final("Done.")
    )
    _, _, result = run(project, tmp_path, engineers=[engineer])

    assert result.status == "completed"
    assert (project / "Fresh.cs").read_text() == "class Fresh {}\n"


@pytest.fixture
def game(tmp_path):
    """A project that is one folder of a larger git repository."""
    repo = tmp_path / "repo"
    (repo / "game").mkdir(parents=True)
    (repo / "game" / "Jump.cs").write_bytes(ORIGINAL)
    (repo / "README.md").write_text("The game.\n")
    git(repo, "init", "-q")
    git(repo, "config", "core.autocrlf", "false")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "init")
    return repo / "game"


def test_changes_outside_the_projects_folder_do_not_count(game, tmp_path):
    configure(tmp_path, game)
    (game.parent / "README.md").write_text("The game, by me.\n")
    _, _, result = run(game, tmp_path)

    assert result.status == "completed"
    assert (game / "Jump.cs").read_bytes() == CHANGED
    assert result.state["revision"]["dirty"] is True  # the repository's, as recorded before
    assert result.state["revision"]["uncommitted"] == []


def test_files_are_named_from_the_projects_folder_not_the_repositorys(game, tmp_path):
    configure(tmp_path, game)
    (game / "Jump.cs").write_bytes(MINE)
    _, _, result = run(game, tmp_path)

    assert result.state["revision"]["uncommitted"] == ["Jump.cs"]
    assert asked(result) == WHY_JUMP


def test_a_follow_up_still_asks_about_a_file_changed_before_the_run(project, tmp_path):
    configure(tmp_path, project)
    (project / "Old.cs").write_bytes(OLD + b"// mine\r\n")
    orch = ScriptedOrchestrator(
        decide("engineer", brief=BRIEF),
        FINISH,
        decide("engineer", brief="Rename Old."),
        decide("finish", answer="Renamed."),
    )
    graph = make_graph(tmp_path, orch, [edit_jump(), editing("/Old.cs", "Old {}", "Older {}")])
    start = {"request": REQUEST, "project": str(project)}
    first = run_pipeline(graph, "t", start, open_runs_db())
    assert first.status == "completed"  # /Jump.cs had nothing uncommitted

    result = resume_pipeline("t", None, open_runs_db(), graph=graph, message="Rename Old")

    assert asked(result) == (
        "the batch changes /Old.cs, which holds uncommitted changes this run did not make"
    )


# --- files whose changes git would not show ---------------------------------------------


def ignoring(project, *patterns: str) -> None:
    (project / ".gitignore").write_text("".join(f"{p}\n" for p in ("runs.txt", *patterns)))
    git(project, "add", ".gitignore")
    git(project, "commit", "-qm", "ignore more")


def writing(*paths: str):
    calls = [tool_call("write_file", file_path=path, content="made\n") for path in paths]
    return scripted(*calls, final("Done."))


def test_a_batch_that_changes_a_file_git_ignores_is_shown_to_the_user(project, tmp_path):
    configure(tmp_path, project)
    ignoring(project, "*.gen.cs", "Build/")
    engineer = writing("/Build/out/Report.txt", "/Fresh.cs", "/Jump.gen.cs")
    _, _, result = run(project, tmp_path, engineers=[engineer])

    assert result.state["revision"]["uncommitted"] == []
    assert asked(result) == "the batch changes /Build/out/Report.txt, /Jump.gen.cs, ignored by git"
    assert not (project / "Fresh.cs").exists()


def test_a_file_git_ignores_that_was_there_before_is_shown_to_the_user(project, tmp_path):
    configure(tmp_path, project)
    ignoring(project, "*.local")
    (project / "Settings.local").write_bytes(b"speed = 10f\r\n")  # git says nothing about it
    engineer = editing("/Settings.local", "10f", "12f")
    _, _, result = run(project, tmp_path, engineers=[engineer])

    assert result.state["revision"]["uncommitted"] == []
    assert asked(result) == "the batch changes /Settings.local, ignored by git"


def test_a_file_git_tracks_is_not_ignored_whatever_the_patterns_say(project, tmp_path):
    configure(tmp_path, project)
    ignoring(project, "*.cs")  # Jump.cs was committed before: git still shows its changes
    _, _, result = run(project, tmp_path)

    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == CHANGED


def test_a_batch_that_changes_a_file_in_a_repository_inside_the_project_is_shown_to_the_user(
    project, tmp_path
):
    # A submodule with nothing uncommitted: the project's git shows its folder
    # at most, never what changed in the file.
    library = tmp_path / "library"
    library.mkdir()
    (library / "Lib.cs").write_bytes(b"class Lib {}\r\n")
    git(library, "init", "-q")
    git(library, "config", "core.autocrlf", "false")
    git(library, "add", ".")
    git(library, "commit", "-qm", "init")
    allow = ("-c", "protocol.file.allow=always")
    git(project, *allow, "submodule", "add", "-q", str(library), "Vendor/lib")
    git(project, "commit", "-qm", "add the library")
    configure(tmp_path, project)
    engineer = scripted(
        tool_call("edit_file", file_path="/Vendor/lib/Lib.cs", old_string="{}", new_string="{ }"),
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Done."),
    )
    _, _, result = run(project, tmp_path, engineers=[engineer])

    assert result.state["revision"]["uncommitted"] == []
    assert asked(result) == "the batch changes /Vendor/lib/Lib.cs, inside another git repository"


def test_a_file_already_named_is_not_named_again(project, tmp_path):
    # A repository of its own that git doesn't know: reported as new, by its folder.
    (project / "Draft").mkdir()
    (project / "Draft" / "Draft.cs").write_bytes(b"class Draft {}\r\n")
    git(project / "Draft", "init", "-q")
    configure(tmp_path, project)
    engineer = editing("/Draft/Draft.cs", "{}", "{ }")
    _, _, result = run(project, tmp_path, engineers=[engineer])

    assert asked(result) == (
        "the batch changes /Draft/Draft.cs, which holds uncommitted changes this run did not make"
    )


def test_when_git_cannot_be_asked_the_user_is(project, tmp_path, monkeypatch):
    configure(tmp_path, project)
    monkeypatch.setattr(commands, "unseen_by_git", lambda folder, paths: None)
    _, _, result = run(project, tmp_path)

    assert asked(result) == "git could not be asked about the batch's files"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL


def test_git_is_asked_about_the_batchs_files_by_their_path_in_the_project(
    project, tmp_path, monkeypatch
):
    configure(tmp_path, project)
    (project / "Old.cs").write_bytes(OLD + b"// mine\r\n")
    seen = []

    def unseen(folder, paths):
        seen.append((str(folder), paths))
        return {}

    monkeypatch.setattr(commands, "unseen_by_git", unseen)
    engineer = scripted(
        tool_call("edit_file", file_path="/Old.cs", old_string="Old {}", new_string="Old { }"),
        tool_call("write_file", file_path="/Deep/er/New.cs", content="class New {}\n"),
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Done."),
    )
    run(project, tmp_path, engineers=[engineer])

    # /Old.cs already stops the write: git isn't asked about it.
    assert seen == [(str(project), ["Deep/er/New.cs", "Jump.cs"])]


def test_a_project_that_asks_anyway_does_not_ask_git(project, tmp_path, monkeypatch):
    configure(tmp_path, project, "ask")
    monkeypatch.setattr(commands, "unseen_by_git", lambda folder, paths: 1 / 0)
    _, _, result = run(project, tmp_path)
    assert result.status == "waiting"


def state_with(
    wrote: dict[str, list[str]] | None = None, commit: str | None = "c0ffee"
) -> team.TeamState:
    revision: dict = {"commit": commit, "dirty": True, "uncommitted": []}
    return cast(team.TeamState, {"revision": revision, "project": ".", "wrote": wrote or {}})


@pytest.fixture
def git_reports(monkeypatch):
    """Sets what git reports as uncommitted in the project, now."""

    def reports(*paths: str) -> team.TeamState:
        monkeypatch.setattr(commands, "uncommitted_files", lambda folder: list(paths))
        return state_with()

    return reports


def why(state: team.TeamState, batch: list[team.ChangeDict]) -> list[str]:
    return team.why_asked(state, "ok", batch, team.mixed_files(state, batch))


def change(path: str) -> team.ChangeDict:
    return {"path": path, "before": "a", "after": "b"}


@pytest.fixture
def git_sees_all(monkeypatch):
    monkeypatch.setattr(commands, "unseen_by_git", lambda folder, paths: {})


def test_the_files_are_matched_by_path_not_by_name(git_sees_all, git_reports):
    state = git_reports("Editor/Jump.cs", "Jump.cs.meta")
    assert why(state, [change("/Jump.cs"), change("/Runtime/Jump.cs")]) == []
    assert why(state, [change("/Editor/Jump.cs")]) == [
        "the batch changes /Editor/Jump.cs, which holds uncommitted changes this run did not make"
    ]


def test_a_folder_git_reports_whole_covers_the_files_in_it(git_sees_all, git_reports):
    # Git names a repository inside the project by its folder, not file by file.
    state = git_reports("Vendor/lib/", "Tools/sub")
    for path in ("/Vendor/lib/a.cs", "/Tools/sub/deep/b.cs"):
        assert why(state, [change(path)]) == [
            f"the batch changes {path}, which holds uncommitted changes this run did not make"
        ]
    assert why(state, [change("/Vendor/library.cs"), change("/Tools/s")]) == []


@pytest.mark.skipif(os.name != "nt", reason="file names differ by case alone only off Windows")
def test_on_windows_a_file_is_the_same_file_in_any_case(git_sees_all, git_reports):
    state = git_reports("Editor/Jump.cs")
    assert why(state, [change("/editor/JUMP.cs")]) == [
        "the batch changes /editor/JUMP.cs, which holds uncommitted changes this run did not make"
    ]
    # ... and so is the record of what the run wrote to it.
    state["wrote"] = {team.project_file("/Editor/Jump.cs"): [team.fingerprint("a")]}
    assert why(state, [change("/editor/JUMP.cs")]) == []


def test_only_the_text_the_run_wrote_makes_an_uncommitted_file_its_own(git_sees_all, git_reports):
    state = git_reports("Jump.cs", "Old.cs")
    state["wrote"] = {
        team.project_file("/Jump.cs"): [team.fingerprint("earlier"), team.fingerprint("a")],
        team.project_file("/Old.cs"): [team.fingerprint("something else")],
        team.project_file("/New.cs"): [team.fingerprint("a")],  # another file's record
    }
    assert team.mixed_files(state, [change("/Jump.cs"), change("/Old.cs")]) == ["/Old.cs"]
    assert why(state, [change("/Jump.cs")]) == []
    assert why(state, [change("/Jump.cs"), change("/Old.cs")]) == [
        "the batch changes /Old.cs, which holds uncommitted changes this run did not make"
    ]


def test_when_git_cannot_say_what_is_uncommitted_the_user_is_asked(monkeypatch):
    monkeypatch.setattr(commands, "uncommitted_files", lambda folder: None)
    monkeypatch.setattr(commands, "unseen_by_git", lambda folder, paths: 1 / 0)  # not asked twice
    state = state_with()
    assert team.mixed_files(state, [change("/Jump.cs")]) is None
    assert why(state, [change("/Jump.cs")]) == ["git could not be asked about the batch's files"]


def test_a_project_outside_git_is_not_asked_about_uncommitted_files(monkeypatch):
    monkeypatch.setattr(commands, "uncommitted_files", lambda folder: 1 / 0)
    state = state_with(commit=None)
    assert team.mixed_files(state, [change("/Jump.cs")]) is None
    assert why(state, [change("/Jump.cs")]) == [
        "the project is not in a git repository with a commit"
    ]


def test_the_users_answer_is_used_when_they_are_asked(project, tmp_path):
    configure(tmp_path, project)
    (project / "Jump.cs").write_bytes(MINE)
    _, graph, _ = run(project, tmp_path)
    result = resume_pipeline("t", {"decision": "reject", "note": "no"}, open_runs_db(), graph=graph)

    assert roles(result) == ["engineer", "review", "user"]
    assert (project / "Jump.cs").read_bytes() == MINE
    assert result.state.get("unasked", []) == []


# --- decided once -----------------------------------------------------------------


def test_the_choice_made_after_the_review_holds_when_the_step_is_run_again(
    project, tmp_path, monkeypatch
):
    configure(tmp_path, project)
    real = team.apply_changes

    def fails_once(*args, **kwargs):
        monkeypatch.setattr(team, "apply_changes", real)
        raise OSError("disk hiccup")

    monkeypatch.setattr(team, "apply_changes", fails_once)
    _, graph, result = run(project, tmp_path)
    assert result.status == "failed" and result.failed_node == "apply"

    configure(tmp_path, project, "ask")  # the project's file changes while the run is stopped
    result = resume_pipeline("t", None, open_runs_db(), graph=graph)

    assert result.status == "completed"  # not asked: the review step had decided
    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert roles(result) == ["engineer", "review", "apply"]


def test_a_setting_changed_while_the_run_waits_does_not_skip_the_users_answer(project, tmp_path):
    configure(tmp_path, project, "ask")
    _, graph, result = run(project, tmp_path)
    assert result.status == "waiting"

    configure(tmp_path, project, "auto")
    result = resume_pipeline("t", {"decision": "reject", "note": ""}, open_runs_db(), graph=graph)
    assert (project / "Jump.cs").read_bytes() == ORIGINAL
    assert roles(result) == ["engineer", "review", "user"]


def test_an_earlier_answer_is_not_taken_for_a_later_batch(project, tmp_path):
    # Batch 1 deletes a file, so the user is asked, and rejects it with a note.
    # Batch 2 deletes nothing and is written without asking: the old "reject"
    # and its note belong to batch 1.
    configure(tmp_path, project)
    deleting = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        tool_call("delete", file_path="/Old.cs"),
        final("Raised Speed and removed Old.cs."),
    )
    keeping = scripted(
        tool_call("write_file", file_path="/Old.cs", content=OLD.decode()),
        final("Kept Old.cs."),
    )
    orch, graph, result = run(
        project,
        tmp_path,
        decide("engineer", brief="Keep Old.cs; only raise Speed."),
        FINISH,
        engineers=[deleting, keeping],
    )
    assert result.status == "waiting"
    reject = {"decision": "reject", "note": "keep Old.cs"}
    result = resume_pipeline("t", reject, open_runs_db(), graph=graph)

    assert result.status == "completed"
    assert roles(result) == ["engineer", "review", "user", "engineer", "review", "apply"]
    assert report_of(result, "apply")["report"] == APPLIED  # no note, not a rejection
    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert (project / "Old.cs").read_bytes() == OLD
    assert result.state["unasked"] == [["/Jump.cs"]]


# --- a batch that was not kept ----------------------------------------------------


def test_a_batch_that_breaks_a_check_is_undone_and_not_listed(project, tmp_path):
    configure(tmp_path, project, check="compiles")  # fails with 12f, passes without
    orch, _, result = run(project, tmp_path)

    assert result.status == "completed"
    assert (project / "Jump.cs").read_bytes() == ORIGINAL
    assert roles(result) == ["engineer", "review", "apply", "verify", "verify", "verify"]
    for report in result.state["reports"]:
        assert "approved" not in report["brief"] + report["report"]
    assert result.state["unasked"] == []  # the project holds nothing of it
    assert result.state["unapplied"]["unasked"] is True


def test_the_engineer_is_told_its_undone_batch_was_written_without_asking(project, tmp_path):
    configure(tmp_path, project, check="compiles")
    second = scripted(final("Looked again; nothing to change."))
    _, _, result = run(
        project,
        tmp_path,
        decide("engineer", brief="Fix the compile error."),
        FINISH,
        engineers=[edit_jump(), second],
    )

    told = str(second.seen_prompts[0][-1].content)
    assert "It was written without the user being asked, but the project's check" in told
    assert "approved" not in told
    assert result.status == "completed"


def test_a_batch_that_can_no_longer_be_written_is_kept_for_the_engineer(
    project, tmp_path, monkeypatch
):
    configure(tmp_path, project)
    real = team.apply_changes

    def someone_edits_first(root, batch, private=None):
        (project / "Jump.cs").write_bytes(ORIGINAL + b"// edited meanwhile\r\n")
        monkeypatch.setattr(team, "apply_changes", real)
        return real(root, batch, private)

    monkeypatch.setattr(team, "apply_changes", someone_edits_first)
    second = scripted(final("Looked again."))
    _, _, result = run(
        project,
        tmp_path,
        decide("engineer", brief="Make the change to Jump.cs again."),
        FINISH,
        engineers=[edit_jump(), second],
    )

    assert report_of(result, "apply")["report"] == (
        "The batch was to be applied without asking the user, but nothing was written to the "
        "project, because these files changed on disk after staging: /Jump.cs. A batch is "
        "applied whole or not at all. The batch is kept: an engineer sent now starts from "
        "it, staged again except for those files."
    )
    assert result.state.get("unasked", []) == []  # nothing was ever written
    told = str(second.seen_prompts[0][-1].content)
    assert "It was to be written without the user being asked, but none of it was written" in told
    assert "approved" not in told


def test_a_batch_that_could_not_be_written_again_is_not_listed(project, tmp_path):
    # The check fails without the batch too and rewrites Jump.cs on its second
    # run, so the batch can't be written again: the project holds none of it.
    configure(tmp_path, project, check="reformats_the_second_time")
    _, _, result = run(project, tmp_path)

    assert result.status == "completed"
    assert "could not be written again" in report_of(result, "verify")["report"]
    assert result.state["unasked"] == []
    assert result.state["unapplied"]["unasked"] is True


# --- a follow-up ------------------------------------------------------------------


def two_requests(tmp_path, project, second, between=lambda: None, first=None):
    """A first request that changes /Jump.cs, then ``between`` (what the user
    does meanwhile), then a follow-up whose engineer is ``second``."""
    orch = ScriptedOrchestrator(
        decide("engineer", brief=BRIEF),
        FINISH,
        decide("engineer", brief="The next change."),
        decide("finish", answer="Done."),
    )
    graph = make_graph(tmp_path, orch, [first or edit_jump(), second])
    start = {"request": REQUEST, "project": str(project)}
    begun = run_pipeline(graph, "t", start, open_runs_db())
    between()
    return begun, resume_pipeline("t", None, open_runs_db(), graph=graph, message="And now this")


def test_a_follow_up_is_not_asked_about_the_runs_own_change(project, tmp_path):
    # The first request leaves its own change uncommitted; the follow-up is
    # still not asked: the file holds exactly what the run wrote.
    configure(tmp_path, project)
    first, result = two_requests(tmp_path, project, edit_jump("12f", "14f"))

    assert first.state["unasked"] == [["/Jump.cs"]]
    assert result.status == "completed"
    assert result.state["revision"]["dirty"] is True  # the first request's change
    assert result.state["revision"]["uncommitted"] == ["Jump.cs"]  # git reports it, all the same
    assert b"14f" in (project / "Jump.cs").read_bytes()
    assert result.state["unasked"] == [["/Jump.cs"]]  # this request's only


def test_a_follow_up_asks_about_a_file_the_user_changed_since_the_run_began(project, tmp_path):
    """The gap found on 2026-12-20: git was asked once, when the run began, so
    a file the user changed between two requests counted as clean and the
    follow-up wrote into it without a pause."""
    configure(tmp_path, project)
    mine = OLD + b"// mine, after the first request\r\n"
    begun, result = two_requests(
        tmp_path,
        project,
        editing("/Old.cs", "Old {}", "Older {}"),
        between=lambda: (project / "Old.cs").write_bytes(mine),
    )

    assert begun.status == "completed" and begun.state["revision"]["uncommitted"] == []
    assert asked(result) == (
        "the batch changes /Old.cs, which holds uncommitted changes this run did not make"
    )
    assert (project / "Old.cs").read_bytes() == mine


def test_a_follow_up_asks_when_the_user_changed_the_file_the_run_wrote(project, tmp_path):
    configure(tmp_path, project)
    mine = CHANGED + b"// mine, on top of the run's change\r\n"
    _, result = two_requests(
        tmp_path,
        project,
        edit_jump("12f", "14f"),
        between=lambda: (project / "Jump.cs").write_bytes(mine),
    )

    assert asked(result) == WHY_JUMP
    assert (project / "Jump.cs").read_bytes() == mine


def test_a_file_the_user_committed_since_the_run_began_no_longer_asks(project, tmp_path):
    configure(tmp_path, project)
    (project / "Old.cs").write_bytes(OLD + b"// mine\r\n")

    def commit():
        git(project, "add", "Old.cs")
        git(project, "commit", "-qm", "mine")

    begun, result = two_requests(
        tmp_path, project, editing("/Old.cs", "Old {}", "Older {}"), between=commit
    )

    assert begun.state["revision"]["uncommitted"] == ["Old.cs"]  # when the run began
    assert result.status == "completed"
    assert (project / "Old.cs").read_bytes() == b"class Older {}\r\n// mine\r\n"


def test_a_file_changed_while_the_run_works_is_asked_about(project, tmp_path):
    """Another session, or the user, saves the file after the run began and
    before the engineer reads it."""
    configure(tmp_path, project)
    orch = ScriptedOrchestrator(decide("engineer", brief=BRIEF), FINISH)

    def model_for(role):
        if role == "orchestrator":
            return orch
        if role == "review":
            return reviewing()
        (project / "Jump.cs").write_bytes(MINE)  # as the engineer is sent
        return edit_jump()

    graph = team.build(model_for=model_for, projects_dir=tmp_path / "projects").compile(name="team")
    start = {"request": REQUEST, "project": str(project)}
    result = run_pipeline(graph, "t", start, open_runs_db())

    assert result.state["revision"]["uncommitted"] == []  # clean when the run began
    assert asked(result) == WHY_JUMP
    assert (project / "Jump.cs").read_bytes() == MINE


def test_a_file_the_user_was_asked_about_is_asked_about_again(project, tmp_path):
    """The user's approval of one batch doesn't make their own uncommitted
    change the run's: git still can't show the two apart."""
    configure(tmp_path, project)
    (project / "Jump.cs").write_bytes(MINE)
    orch = ScriptedOrchestrator(
        decide("engineer", brief=BRIEF), decide("engineer", brief="And 14f."), FINISH
    )
    graph = make_graph(tmp_path, orch, [edit_jump(), edit_jump("12f", "14f")])
    start = {"request": REQUEST, "project": str(project)}
    assert asked(run_pipeline(graph, "t", start, open_runs_db())) == WHY_JUMP

    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)

    assert b"12f" in (project / "Jump.cs").read_bytes()  # the approved batch was written
    assert asked(result) == WHY_JUMP
    assert result.state.get("wrote", {}) == {}


def test_a_file_the_run_deleted_can_be_written_again_without_asking(project, tmp_path):
    """Deleting asks; once the user approved it, the missing file is the run's
    own change, though git reports it as uncommitted."""
    configure(tmp_path, project)
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Remove Old."),
        decide("engineer", brief="Bring Old back."),
        FINISH,
    )
    deleting = scripted(tool_call("delete", file_path="/Old.cs"), final("Removed."))
    writing_old = scripted(
        tool_call("write_file", file_path="/Old.cs", content="class Old2 {}\n"), final("Back.")
    )
    graph = make_graph(tmp_path, orch, [deleting, writing_old])
    start = {"request": REQUEST, "project": str(project)}
    assert asked(run_pipeline(graph, "t", start, open_runs_db())) == "the batch deletes /Old.cs"

    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)

    assert result.status == "completed"
    assert (project / "Old.cs").read_text() == "class Old2 {}\n"
    assert result.state["unasked"] == [["/Old.cs"]]


# --- the record of what the run wrote ---------------------------------------------


def test_the_run_keeps_a_fingerprint_of_each_text_it_wrote(project, tmp_path):
    configure(tmp_path, project)
    begun, result = two_requests(tmp_path, project, edit_jump("12f", "14f"))

    file = team.project_file("/Jump.cs")
    assert file == os.path.normcase("Jump.cs")
    twelve, fourteen = CHANGED.decode(), CHANGED.decode().replace("12f", "14f")
    assert begun.state["wrote"] == {file: [team.fingerprint(twelve)]}
    assert result.state["wrote"] == {file: [team.fingerprint(twelve), team.fingerprint(fourteen)]}


def test_a_text_written_twice_is_recorded_once(project, tmp_path):
    configure(tmp_path, project)
    orch = ScriptedOrchestrator(
        decide("engineer", brief=BRIEF),
        decide("engineer", brief="Now 14f."),
        decide("engineer", brief="Back to 12f."),
        FINISH,
    )
    engineers = [edit_jump(), edit_jump("12f", "14f"), edit_jump("14f", "12f")]
    graph = make_graph(tmp_path, orch, engineers)
    start = {"request": REQUEST, "project": str(project)}
    result = run_pipeline(graph, "t", start, open_runs_db())

    assert result.status == "completed" and (project / "Jump.cs").read_bytes() == CHANGED
    twelve, fourteen = CHANGED.decode(), CHANGED.decode().replace("12f", "14f")
    assert result.state["wrote"] == {
        team.project_file("/Jump.cs"): [team.fingerprint(twelve), team.fingerprint(fourteen)]
    }


def test_a_fingerprint_tells_texts_apart_and_a_missing_file_from_an_empty_one():
    assert team.fingerprint("a") == team.fingerprint("a") != team.fingerprint("b")
    assert team.fingerprint(None) != team.fingerprint("")
    assert team.fingerprint("\udc80") != team.fingerprint("")  # bytes that were not text


def test_a_project_that_asks_keeps_no_record(project, tmp_path):
    """Nothing is written without asking there, and git is not asked at all."""
    configure(tmp_path, project, "ask")
    _, graph, _ = run(project, tmp_path)
    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)

    assert (project / "Jump.cs").read_bytes() == CHANGED
    assert result.state.get("wrote", {}) == {}


# --- what the user is shown -------------------------------------------------------


def test_the_run_names_what_it_wrote_without_asking(project, tmp_path, capsys):
    configure(tmp_path, project)
    _, _, result = run(project, tmp_path)
    capsys.readouterr()

    assert nexus_cli.show(result) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "Speed is now 12."
    assert (
        'Written without asking (the project sets changes = "auto"): 1 file\n'
        "  /Jump.cs\n"
        f'See the changes: git -C "{project}" status\n' in out.err
    )


def test_a_run_that_asked_about_everything_names_nothing(project, tmp_path, capsys):
    configure(tmp_path, project, "ask")
    _, graph, _ = run(project, tmp_path)
    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)
    capsys.readouterr()

    nexus_cli.show(result)
    assert "Written without asking" not in capsys.readouterr().err


def test_the_pause_says_why_the_user_is_asked(project, tmp_path, capsys):
    configure(tmp_path, project)
    (project / "Jump.cs").write_bytes(MINE)
    _, _, result = run(project, tmp_path)
    capsys.readouterr()

    assert nexus_cli.show(result) == 4
    assert f'Asked although the project sets changes = "auto": {WHY_JUMP}.\n' in (
        capsys.readouterr().out
    )


# --- the setting ------------------------------------------------------------------


def setting(project, tmp_path) -> str:
    config = commands.find_config(project, tmp_path / "projects")
    assert config is not None
    return config.changes


def test_the_setting_is_ask_unless_the_config_says_auto(project, tmp_path):
    configure(tmp_path, project, None)
    assert setting(project, tmp_path) == "ask"
    configure(tmp_path, project, "auto")
    assert setting(project, tmp_path) == "auto"


def test_any_other_value_is_refused(project, tmp_path):
    configure(tmp_path, project, "always")
    with pytest.raises(InputError, match="changes"):
        commands.find_config(project, tmp_path / "projects")
