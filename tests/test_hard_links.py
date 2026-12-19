"""A second name for a secrets file: hard links.

A file can have several names (hard links), in one folder or in many, and
each opens the same content. A path can't show that: ``/notes.txt`` may be
another name of ``/.env``, or of a ``.env`` outside the project. So before an
agent opens a file with more than one name, nexus lists its names, and
refuses it when one of them is a secrets file or one of the project's private
files. Windows can list a file's names; elsewhere this check doesn't run
(README, "Secrets files"). Scripted models: no API calls.
"""

import ctypes
import os
import sys

import pytest
from langchain_core.messages import ToolMessage

from nexus import project_fs
from nexus.pipelines import ask
from nexus.project_fs import PathRefused, Private, ProjectFiles, names_of
from nexus.run import open_runs_db, run_pipeline
from nexus.staging import Change, StagedBackend, apply_changes
from tests.fakes import final, scripted, tool_call

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="names are listed on Windows only")

SECRET = "SECRET=hunter2\n"
OF_SECRET = "is another name of a secrets file; agents may not open it"
OF_PRIVATE = "is another name of a file that is private in this project; agents may not open it"
UNLISTED = "has more than one name and nexus could not list them; agents may not open it"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "docs" / "statements").mkdir(parents=True)
    (root / "src").mkdir()
    (root / ".env").write_text(SECRET)
    (root / "docs" / "statements" / "q1.csv").write_text("account 12345\n")
    (root / "src" / "plain.txt").write_text("plain text\n")
    # Other names for them:
    os.link(root / ".env", root / "notes.txt")
    os.link(root / "docs" / "statements" / "q1.csv", root / "src" / "table.csv")
    os.link(root / "src" / "plain.txt", root / "src" / "same.txt")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "id_rsa").write_text("-----BEGIN KEY-----\nhunter2\n")
    os.link(outside / "id_rsa", root / "src" / "readme.txt")
    # An ordinary file outside, in a folder named like the project's private one.
    (outside / "docs" / "statements").mkdir(parents=True)
    (outside / "docs" / "statements" / "report.txt").write_text("plain text too\n")
    os.link(outside / "docs" / "statements" / "report.txt", root / "src" / "report.txt")
    return root


PRIVATE = Private(("docs/statements",))


def paths(result) -> list[str]:
    return sorted({match["path"] for match in result.matches or []})


# --- a file's names ------------------------------------------------------------------


def test_every_name_of_a_file_is_listed(project, tmp_path):
    names = {os.path.normcase(name) for name in names_of(project / "notes.txt")}
    assert names == {os.path.normcase(project / ".env"), os.path.normcase(project / "notes.txt")}
    outside = {os.path.normcase(name) for name in names_of(project / "src" / "readme.txt")}
    assert os.path.normcase(tmp_path / "elsewhere" / "id_rsa") in outside
    assert len(outside) == 2


def test_a_file_with_one_name_has_that_name(project):
    (project / "alone.txt").write_text("x\n")
    assert [os.path.normcase(n) for n in names_of(project / "alone.txt")] == [
        os.path.normcase(project / "alone.txt")
    ]


def test_names_longer_than_the_buffer_are_listed_whole(project, monkeypatch):
    """The buffer grows to what Windows says a name needs, for the first name
    and for a later one that is longer than those before it."""
    monkeypatch.setattr(project_fs, "FIRST_NAME_CHARS", 8)
    folder = project / "many"
    folder.mkdir()
    wanted = [f"a{'x' * 30}.txt", "b.txt", f"c{'x' * 60}.txt", "d.txt", f"e{'x' * 90}.txt"]
    (folder / wanted[0]).write_text("x\n")
    for name in wanted[1:]:
        os.link(folder / wanted[0], folder / name)
    names = names_of(folder / "b.txt")
    assert sorted(name.name for name in names) == wanted
    assert {name.parent for name in names} == {folder}


def test_listing_the_names_of_a_missing_file_is_an_error(project):
    with pytest.raises(FileNotFoundError):
        names_of(project / "missing.txt")


def test_an_error_from_windows_while_listing_is_raised_and_the_search_is_closed(
    project, monkeypatch
):
    real = project_fs._kernel32()
    closed: list = []

    def denied(*args) -> int:
        ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED
        return 0

    def close(handle) -> int:
        closed.append(handle)
        return real.FindClose(handle)

    class NoNextName:
        GetVolumePathNameW = real.GetVolumePathNameW
        FindFirstFileNameW = real.FindFirstFileNameW
        FindNextFileNameW = denied
        FindClose = close

    monkeypatch.setattr(project_fs, "_kernel32", lambda: NoNextName)
    with pytest.raises(PermissionError):
        names_of(project / "notes.txt")
    assert len(closed) == 1

    class NoVolume:
        GetVolumePathNameW = denied

    monkeypatch.setattr(project_fs, "_kernel32", lambda: NoVolume)
    with pytest.raises(PermissionError):
        names_of(project / "notes.txt")


# --- reading -------------------------------------------------------------------------


def test_another_name_of_a_secrets_file_is_not_read(project):
    files = ProjectFiles(project)
    for path in ("/notes.txt", "/src/readme.txt"):
        assert files.read(path).file_data is None
        assert files.read(path).error == f"'{path}' {OF_SECRET}"
        assert files.download_files([path])[0].content is None
        assert files.download_files([path])[0].error == "permission_denied"
        assert files.grep("hunter2", path).matches is None


def test_another_name_of_a_private_file_is_not_read(project):
    files = ProjectFiles(project, PRIVATE)
    assert files.read("/src/table.csv").file_data is None
    assert files.read("/src/table.csv").error == f"'/src/table.csv' {OF_PRIVATE}"
    assert files.download_files(["/src/table.csv"])[0].content is None
    assert files.grep("12345", "/src/table.csv").matches is None
    # Without the project's list it is an ordinary file under both names.
    assert ProjectFiles(project).read("/src/table.csv").error is None


def test_a_file_whose_other_names_are_ordinary_is_read(project):
    files = ProjectFiles(project, PRIVATE)
    for path in ("/src/plain.txt", "/src/same.txt", "/src/report.txt"):
        assert files.read(path).error is None, path
        assert files.download_files([path])[0].error is None, path
    # The project's list is about the project's paths: `report.txt` there means
    # the project's `/report.txt`, not a file of that name somewhere else.
    listed = ProjectFiles(project, Private(("report.txt",)))
    assert listed.read("/src/report.txt").error is None


@pytest.mark.parametrize("ripgrep", [True, False])
def test_a_search_returns_nothing_from_another_name_of_a_hidden_file(project, monkeypatch, ripgrep):
    if not ripgrep:
        monkeypatch.setattr("deepagents.backends.filesystem._resolve_ripgrep_path", lambda: None)
    files = ProjectFiles(project, PRIVATE)
    assert paths(files.grep("hunter2")) == []
    assert paths(files.grep("12345")) == []
    assert paths(files.grep("plain text")) == ["/src/plain.txt", "/src/report.txt", "/src/same.txt"]


def test_a_file_whose_names_cant_be_listed_is_not_read(project, monkeypatch):
    def fails(real):
        raise OSError("no")

    monkeypatch.setattr(project_fs, "names_of", fails)
    files = ProjectFiles(project)
    assert files.read("/src/same.txt").error == f"'/src/same.txt' {UNLISTED}"
    assert files.download_files(["/src/same.txt"])[0].content is None
    assert paths(files.grep("plain text")) == []
    # A file with one name needs no listing.
    (project / "alone.txt").write_text("alone\n")
    assert files.read("/alone.txt").error is None


def test_a_list_of_names_without_the_file_itself_is_not_trusted(project, monkeypatch):
    """Names are joined to the volume's root; if that went wrong, none of them
    is this file, and judging them would prove nothing."""
    monkeypatch.setattr(project_fs, "names_of", lambda real: [project / "src" / "plain.txt"])
    files = ProjectFiles(project)
    assert files.read("/src/same.txt").error == f"'/src/same.txt' {UNLISTED}"
    assert files.read("/src/plain.txt").error is None


def test_a_file_with_one_name_is_never_listed(project, monkeypatch):
    """Listing costs system calls; nearly every file has one name."""
    asked: list = []

    def listing(real):
        asked.append(real)
        return [real]

    monkeypatch.setattr(project_fs, "names_of", listing)
    (project / "alone.txt").write_text("alone\n")
    files = ProjectFiles(project)
    assert files.read("/alone.txt").error is None
    assert files.ls("/src").error is None
    assert files.read("/missing.txt").error  # Deep Agents' own "not found"
    assert asked == []


# --- changing ------------------------------------------------------------------------


def tree(root) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_another_name_of_a_hidden_file_cannot_be_changed(project, tmp_path):
    """Writing through one name changes the content under every name."""
    staged = StagedBackend(project, tmp_path / "stage", PRIVATE)
    before = tree(project)
    for path, why in [
        ("/notes.txt", OF_SECRET),
        ("/src/readme.txt", OF_SECRET),
        ("/src/table.csv", OF_PRIVATE),
    ]:
        wanted = f"Error: '{path}' {why}"
        assert staged.write(path, "x\n").error == wanted
        assert staged.edit(path, "hunter2", "x").error == wanted
        assert staged.delete(path).error == wanted
        assert staged.read(path).file_data is None
        with pytest.raises(PathRefused):
            apply_changes(project, [Change(path, None, "x\n")], PRIVATE)
    assert staged.changes() == []
    assert tree(project) == before
    assert (tmp_path / "elsewhere" / "id_rsa").read_text().endswith("hunter2\n")


def test_another_name_of_a_file_in_git_is_read_but_not_changed(project, tmp_path):
    (project / ".git" / "hooks").mkdir(parents=True)
    (project / ".git" / "hooks" / "pre-commit").write_text("echo ok\n")
    os.link(project / ".git" / "hooks" / "pre-commit", project / "hook.sh")
    staged = StagedBackend(project, tmp_path / "stage")
    wanted = (
        "Error: '/hook.sh' is another name of a file inside a .git folder; agents may not change it"
    )
    assert staged.edit("/hook.sh", "ok", "gone").error == wanted
    assert staged.write("/hook.sh", "x\n").error == wanted
    assert staged.delete("/hook.sh").error == wanted
    assert staged.read("/hook.sh").error is None
    with pytest.raises(PathRefused, match="another name of a file inside a .git folder"):
        apply_changes(project, [Change("/hook.sh", "echo ok\n", "x\n")])
    assert (project / ".git" / "hooks" / "pre-commit").read_text() == "echo ok\n"


def test_a_file_whose_other_names_are_ordinary_can_be_changed(project, tmp_path):
    staged = StagedBackend(project, tmp_path / "stage", PRIVATE)
    assert staged.edit("/src/plain.txt", "plain", "changed").error is None
    assert staged.write("/src/new.txt", "new\n").error is None
    applied, conflicts = apply_changes(project, staged.changes(), PRIVATE)
    assert (applied, conflicts) == (["/src/new.txt", "/src/plain.txt"], [])


def test_a_batch_is_not_staged_again_for_another_name_of_a_hidden_file(project, tmp_path):
    staged = StagedBackend(project, tmp_path / "stage", PRIVATE)
    batch = [
        Change("/notes.txt", (project / "notes.txt").read_bytes().decode(), "x\n"),
        Change("/src/plain.txt", (project / "src" / "plain.txt").read_bytes().decode(), "bye\n"),
    ]
    assert staged.restage(batch) == (["/src/plain.txt"], ["/notes.txt"])


# --- through an agent ----------------------------------------------------------------


def test_the_ask_agent_reads_nothing_through_another_name(project, tmp_path):
    seen: list = []

    def model():
        fake = scripted(
            tool_call("read_file", file_path="/notes.txt"),
            tool_call("grep", pattern="hunter2"),
            tool_call("read_file", file_path="/src/plain.txt"),
            final("done"),
        )
        seen.append(fake)
        return fake

    graph = ask.build(model_factory=model, projects_dir=tmp_path / "projects").compile(name="ask")
    inputs = {"request": "What is in the notes?", "project": str(project)}
    assert run_pipeline(graph, "t", inputs, open_runs_db()).status == "completed"
    read, found, plain = [m.text for m in seen[0].seen_prompts[-1] if isinstance(m, ToolMessage)]
    assert read == f"Error: '/notes.txt' {OF_SECRET}"
    assert "hunter2" not in found
    assert "plain text" in plain
