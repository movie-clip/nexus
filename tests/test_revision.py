"""Each request records the commit its project was at when it began.

A request can be run again later, as a test case, only from the commit it ran
on. So the team notes the project's commit and whether the folder also held
changes git reports (then the commit alone doesn't reproduce it), and the
commit of nexus itself. Scripted models: no API calls.
"""

import os
import shutil
import subprocess

import pytest

from nexus import __main__ as nexus_cli
from nexus import commands
from nexus.pipelines import ask, team
from nexus.revision import revision_of
from nexus.run import NEXUS_ROOT, RunResult, open_runs_db, resume_pipeline, run_pipeline
from tests.fakes import ScriptedOrchestrator, decide, final, scripted
from tests.test_team_engineer import ORIGINAL, engineer_that_edits, make_graph

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(folder, *args) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=folder,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_bytes(ORIGINAL.encode())
    return root


@pytest.fixture
def repo(project):
    """The project as a git repository with one commit and nothing uncommitted."""
    git(project, "init", "-q")
    git(project, "config", "core.autocrlf", "false")
    git(project, "add", ".")
    git(project, "commit", "-qm", "init")
    return project


def head(folder) -> str:
    return git(folder, "rev-parse", "HEAD")


# --- reading git ----------------------------------------------------------------


@needs_git
def test_a_clean_repository_is_at_its_commit(repo):
    commit, dirty = commands.git_revision(repo)
    assert (commit, dirty) == (head(repo), False)
    assert commit is not None and len(commit) == 40


@needs_git
def test_a_changed_file_or_a_new_file_makes_it_dirty(repo):
    (repo / "Jump.cs").write_text("class Jump {}\n")
    assert commands.git_revision(repo) == (head(repo), True)
    git(repo, "checkout", "-q", "--", "Jump.cs")
    assert commands.git_revision(repo) == (head(repo), False)
    (repo / "New.cs").write_text("class New {}\n")  # untracked
    assert commands.git_revision(repo) == (head(repo), True)


@needs_git
def test_a_folder_inside_a_repository_is_at_that_repository_commit(repo):
    (repo / "src").mkdir()
    assert commands.git_revision(repo / "src") == (head(repo), False)


@needs_git
def test_a_repository_without_a_commit_has_none(project):
    git(project, "init", "-q")
    assert commands.git_revision(project) == (None, True)  # its files are all new


@needs_git
def test_a_folder_that_is_not_a_repository_has_no_commit(project):
    assert commands.git_revision(project) == (None, False)


@needs_git  # to make the repository; the lookup itself is then told there is no git
def test_without_git_installed_there_is_no_commit(repo, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert commands.git_revision(repo) == (None, False)


# --- which files hold uncommitted changes ---------------------------------------------


@needs_git
def test_a_clean_repository_has_no_uncommitted_files(repo):
    assert commands.uncommitted_files(repo) == []


@needs_git
def test_changed_staged_deleted_and_new_files_are_all_uncommitted(repo):
    for name in ("Staged.cs", "Gone.cs", "sub dir/Deep.cs"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("class A {}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "more")

    (repo / "Jump.cs").write_text("class Jump {}\n")  # changed
    (repo / "Staged.cs").write_text("class B {}\n")
    git(repo, "add", "Staged.cs")
    (repo / "Gone.cs").unlink()
    (repo / "sub dir" / "Deep.cs").write_text("class C {}\n")
    (repo / "new" / "deeper").mkdir(parents=True)
    (repo / "new" / "deeper" / "Ünï.cs").write_text("class D {}\n")  # git doesn't know it

    assert commands.uncommitted_files(repo) == [
        "Gone.cs",
        "Jump.cs",
        "Staged.cs",
        "new/deeper/Ünï.cs",
        "sub dir/Deep.cs",
    ]


@needs_git
def test_a_renamed_file_is_uncommitted_under_both_names(repo):
    git(repo, "mv", "Jump.cs", "Leap.cs")
    assert commands.uncommitted_files(repo) == ["Jump.cs", "Leap.cs"]


@needs_git
def test_a_file_git_ignores_is_not_listed(repo):
    (repo / ".gitignore").write_text("*.log\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-qm", "ignore logs")
    (repo / "build.log").write_text("noise\n")
    assert commands.uncommitted_files(repo) == []


@needs_git
def test_only_files_under_the_folder_are_listed_and_named_from_it(repo):
    (repo / "game" / "src").mkdir(parents=True)
    (repo / "game" / "src" / "Run.cs").write_text("class Run {}\n")
    (repo / "gamedata").mkdir()
    (repo / "gamedata" / "Level.txt").write_text("1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "more")

    (repo / "Jump.cs").write_text("class Jump {}\n")  # above the folder
    (repo / "gamedata" / "Level.txt").write_text("2\n")  # beside it, its name starts the same
    (repo / "game" / "src" / "Run.cs").write_text("class Run2 {}\n")
    (repo / "game" / "New.cs").write_text("class New {}\n")

    assert commands.uncommitted_files(repo / "game") == ["New.cs", "src/Run.cs"]
    assert commands.uncommitted_files(repo / "game" / "src") == ["Run.cs"]
    assert len(commands.uncommitted_files(repo) or []) == 4


@needs_git
def test_a_file_moved_into_the_folder_is_listed_under_its_name_there(repo):
    (repo / "game").mkdir()
    git(repo, "mv", "Jump.cs", "game/Jump.cs")
    assert commands.uncommitted_files(repo / "game") == ["Jump.cs"]


@needs_git
@pytest.mark.skipif(os.name != "nt", reason="a folder answers to any case only on Windows")
def test_on_windows_the_folder_may_be_given_in_another_case(repo):
    (repo / "Game").mkdir()
    (repo / "Game" / "New.cs").write_text("class New {}\n")
    assert commands.uncommitted_files(str(repo / "gAME")) == ["New.cs"]
    assert commands.uncommitted_files(str(repo).upper()) == ["Game/New.cs"]


@needs_git
@pytest.mark.skipif(os.name != "nt", reason="a folder answers to any case only on Windows")
def test_on_windows_git_may_know_the_folder_in_another_case(repo):
    # Git keeps the name a folder was committed under; the disk may now spell it otherwise.
    (repo / "game").mkdir()
    (repo / "game" / "Run.cs").write_text("class Run {}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "more")
    os.rename(repo / "game", repo / "Game")
    (repo / "Game" / "Run.cs").write_text("class Run2 {}\n")

    assert commands.uncommitted_files(repo) == ["game/Run.cs"]
    assert commands.uncommitted_files(repo / "Game") == ["Run.cs"]


@needs_git
def test_a_repository_without_a_commit_lists_its_files(project):
    git(project, "init", "-q")
    assert "Jump.cs" in (commands.uncommitted_files(project) or [])


@needs_git
def test_in_a_folder_that_is_not_a_repository_git_cannot_say(project):
    # None, not an empty list: "nothing uncommitted" would be a claim.
    assert commands.uncommitted_files(project) is None
    assert revision_of(str(project))["uncommitted"] == []  # the record names no file


@needs_git
def test_without_git_installed_git_cannot_say(repo, monkeypatch):
    (repo / "Jump.cs").write_text("class Jump {}\n")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert commands.uncommitted_files(repo) is None


# --- which files' changes git would not show ------------------------------------------

IGNORED, INSIDE = "ignored by git", "inside another git repository"


@pytest.fixture
def ignoring(repo):
    (repo / ".gitignore").write_text("*.log\nBuild/\n/Only Here.txt\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-qm", "ignore")
    return repo


@needs_git
def test_git_shows_changes_to_files_it_tracks_and_to_new_files(ignoring):
    assert commands.unseen_by_git(ignoring, ["Jump.cs", "New.cs", "src/deep/New.cs"]) == {}
    assert commands.unseen_by_git(ignoring, []) == {}


@needs_git
def test_files_git_ignores_are_named_whether_or_not_they_exist(ignoring):
    (ignoring / "Build").mkdir()
    (ignoring / "Build" / "out.txt").write_text("built\n")
    asked = ["Build/out.txt", "Build/new/Ünï code.txt", "Jump.cs", "logs/run.log", "Only Here.txt"]
    assert commands.unseen_by_git(ignoring, asked) == {
        "Build/out.txt": IGNORED,
        "Build/new/Ünï code.txt": IGNORED,
        "logs/run.log": IGNORED,
        "Only Here.txt": IGNORED,
    }
    assert commands.unseen_by_git(ignoring, ["src/Only Here.txt"]) == {}  # anchored to the top


@needs_git
def test_a_tracked_file_is_shown_even_if_a_pattern_matches_it(ignoring):
    (ignoring / "Kept.log").write_text("kept\n")
    git(ignoring, "add", "-f", "Kept.log")
    git(ignoring, "commit", "-qm", "keep one log")
    assert commands.unseen_by_git(ignoring, ["Kept.log", "Other.log"]) == {"Other.log": IGNORED}


@needs_git
def test_the_repositorys_own_exclude_file_counts(repo):
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "exclude").write_text("*.mine\n")
    assert commands.unseen_by_git(repo, ["Notes.mine"]) == {"Notes.mine": IGNORED}


@needs_git
def test_files_in_a_repository_inside_the_folder_are_named(ignoring):
    (ignoring / "Vendor" / "lib" / "src").mkdir(parents=True)
    git(ignoring / "Vendor" / "lib", "init", "-q")  # a repository of its own: a .git folder
    (ignoring / "Sub").mkdir()
    (ignoring / "Sub" / ".git").write_text("gitdir: ../.git/modules/Sub\n")  # as a submodule has

    asked = ["Vendor/lib/src/A.cs", "Vendor/lib/B.log", "Vendor/C.cs", "Sub/D.cs", "Jump.cs"]
    assert commands.unseen_by_git(ignoring, asked) == {
        "Vendor/lib/src/A.cs": INSIDE,
        "Vendor/lib/B.log": INSIDE,
        "Sub/D.cs": INSIDE,
    }


@needs_git
def test_a_folder_inside_a_repository_follows_that_repositorys_rules(ignoring):
    (ignoring / "game" / "Build").mkdir(parents=True)
    (ignoring / "game" / ".gitignore").write_text("*.tmp\n")
    asked = ["Run.cs", "Build/x.txt", "a.tmp", "b.log"]
    assert commands.unseen_by_git(ignoring / "game", asked) == {
        "Build/x.txt": IGNORED,
        "a.tmp": IGNORED,
        "b.log": IGNORED,
    }


@needs_git
def test_git_cannot_be_asked_about_a_file_outside_the_repository(repo):
    assert commands.unseen_by_git(repo, ["../outside.txt"]) is None


@needs_git
def test_git_cannot_be_asked_outside_a_repository_or_when_it_is_not_installed(
    project, repo, monkeypatch
):
    plain = project.parent / "plain"
    plain.mkdir()
    assert commands.unseen_by_git(plain, ["Jump.cs"]) is None
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert commands.unseen_by_git(repo, ["Jump.cs"]) is None


# --- what a request records ---------------------------------------------------------


def start(project, graph):
    inputs = {"request": "Make jumps higher", "project": str(project)}
    return run_pipeline(graph, "t", inputs, open_runs_db())


@needs_git
def test_a_request_records_the_project_commit_and_the_nexus_commit(repo):
    orch = ScriptedOrchestrator(decide("finish", answer="Hi."))
    result = start(repo, make_graph(orch, []))
    nexus_commit, nexus_dirty = commands.git_revision(NEXUS_ROOT)
    assert result.state["revision"] == {
        "commit": head(repo),
        "dirty": False,
        "uncommitted": [],
        "nexus_commit": nexus_commit,
        "nexus_dirty": nexus_dirty,
    }


@needs_git
def test_uncommitted_changes_are_recorded_and_logged_not_refused(repo, caplog):
    (repo / "Notes.txt").write_text("todo\n")
    orch = ScriptedOrchestrator(decide("finish", answer="Hi."))
    with caplog.at_level("WARNING", logger="nexus.pipelines.team"):
        result = start(repo, make_graph(orch, []))
    assert result.status == "completed"
    assert (result.state["revision"]["commit"], result.state["revision"]["dirty"]) == (
        head(repo),
        True,
    )
    assert "uncommitted changes" in caplog.text


def test_a_project_that_is_not_a_repository_records_no_commit(project):
    orch = ScriptedOrchestrator(decide("finish", answer="Hi."))
    result = start(project, make_graph(orch, []))
    assert result.status == "completed"
    assert (result.state["revision"]["commit"], result.state["revision"]["dirty"]) == (None, False)


@needs_git
def test_the_commit_is_the_one_at_the_start_however_long_the_request_waits(repo):
    """Read once, when the request begins: answering an approval later, after
    the project moved on, must not replace it."""
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."), decide("finish", answer="Done.")
    )
    graph = make_graph(orch, [engineer_that_edits()])
    assert start(repo, graph).status == "waiting"
    began_at = head(repo)

    (repo / "Other.cs").write_text("class Other {}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "unrelated")
    assert head(repo) != began_at

    decision = {"decision": "approve", "note": ""}
    result = resume_pipeline("t", decision, open_runs_db(), graph=graph)
    assert result.status == "completed"
    assert (result.state["revision"]["commit"], result.state["revision"]["dirty"]) == (
        began_at,
        False,
    )


@needs_git
def test_each_request_of_a_thread_keeps_its_own(repo):
    """The first request applied a change that nobody committed, so the
    follow-up begins on the same commit with uncommitted changes."""
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("finish", answer="Done."),
        decide("finish", answer="Noted."),
    )
    graph = make_graph(orch, [engineer_that_edits()])
    start(repo, graph)
    resume_pipeline("t", {"decision": "approve", "note": ""}, open_runs_db(), graph=graph)

    result = resume_pipeline("t", None, open_runs_db(), graph=graph, message="Thanks.")
    first, second = result.state["turns"][0]["revision"], result.state["revision"]
    assert (first["commit"], first["dirty"]) == (head(repo), False)
    assert (second["commit"], second["dirty"]) == (head(repo), True)


# --- the ask pipeline records it too --------------------------------------------------


def ask_once(project):
    graph = ask.build(model_factory=lambda: scripted(final("2 meters."))).compile(name="ask")
    inputs = {"request": "How high is a jump?", "project": str(project)}
    return run_pipeline(graph, "t", inputs, open_runs_db())


@needs_git
def test_an_ask_request_records_the_project_commit_and_the_nexus_commit(repo):
    """Before, only team runs did: an ask run couldn't be used as a test case."""
    result = ask_once(repo)
    nexus_commit, nexus_dirty = commands.git_revision(NEXUS_ROOT)
    assert result.status == "completed"
    assert result.state["answer"] == "2 meters."
    assert result.state["revision"] == {
        "commit": head(repo),
        "dirty": False,
        "uncommitted": [],
        "nexus_commit": nexus_commit,
        "nexus_dirty": nexus_dirty,
    }


@needs_git
def test_an_ask_request_on_uncommitted_changes_says_so(repo, caplog):
    (repo / "Notes.txt").write_text("todo\n")
    with caplog.at_level("WARNING", logger="nexus.revision"):
        result = ask_once(repo)
    assert (result.state["revision"]["commit"], result.state["revision"]["dirty"]) == (
        head(repo),
        True,
    )
    assert "uncommitted changes" in caplog.text


def test_an_ask_request_on_a_folder_that_is_not_a_repository_records_no_commit(project):
    result = ask_once(project)
    assert result.status == "completed"
    assert (result.state["revision"]["commit"], result.state["revision"]["dirty"]) == (None, False)


def test_the_ask_graph_starts_by_recording_it():
    graph = ask.build().compile()
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    assert edges == {("__start__", "begin"), ("begin", "answer"), ("answer", "__end__")}


@needs_git
def test_an_ask_run_shows_its_commit(repo, capsys):
    assert nexus_cli.show(ask_once(repo)) == 0
    assert f"project: commit {head(repo)}\n" in capsys.readouterr().err


# --- what a person is shown ----------------------------------------------------------


def shown(revision, capsys) -> str:
    state = {"answer": "Hi.", "revision": revision}
    assert nexus_cli.show(RunResult("t", "completed", state)) == 0
    return capsys.readouterr().err


def revision(commit, dirty):
    return {"commit": commit, "dirty": dirty, "nexus_commit": None, "nexus_dirty": False}


def test_the_status_names_the_commit(capsys):
    commit = "0123456789abcdef0123456789abcdef01234567"
    assert f"project: commit {commit}\n" in shown(revision(commit, False), capsys)
    assert f"project: commit {commit}, with uncommitted changes\n" in shown(
        revision(commit, True), capsys
    )
    assert "project: no git commit\n" in shown(revision(None, False), capsys)


def test_a_pipeline_that_records_no_commit_shows_none(capsys):
    assert nexus_cli.show(RunResult("t", "completed", {"answer": "Hi."})) == 0
    assert "project:" not in capsys.readouterr().err


def test_the_team_graph_starts_every_request_by_recording_it():
    graph = team.build().compile()
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    assert ("begin", "orchestrator") in edges
    assert ("next_turn", "begin") in edges
    assert ("__start__", "orchestrator") not in edges
