import sys

import pytest

from nexus.project_fs import PathRefused, Private
from nexus.staging import Change, StagedBackend, apply_changes, new_folders, undo_changes
from tests.paths import NOT_SECRET_FILES, SECRET_FILES, link_folder, spellings

CRLF_FILE = "class A {\r\n    int x = 1;\r\n}\r\n"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "A.cs").write_bytes(CRLF_FILE.encode())
    (root / "README.md").write_bytes(b"hello\n")
    return root


@pytest.fixture
def backend(project, tmp_path):
    return StagedBackend(project, tmp_path / "staging")


def raw(path) -> bytes:
    return path.read_bytes()


def test_edit_is_staged_and_project_is_untouched(project, backend):
    result = backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    assert result.error is None and result.occurrences == 1
    assert raw(project / "src" / "A.cs") == CRLF_FILE.encode()  # nothing on disk changed
    assert "int x = 2;" in backend.read("/src/A.cs").file_data["content"]  # agent sees its edit


def test_edit_keeps_crlf_line_endings(backend):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;\n    int y = 3;")
    (change,) = backend.changes()
    assert change.after == "class A {\r\n    int x = 2;\r\n    int y = 3;\r\n}\r\n"
    assert "\n" not in change.after.replace("\r\n", "")  # no bare LF anywhere


def test_old_string_with_crlf_still_matches(backend):
    result = backend.edit("/src/A.cs", "class A {\r\n    int x", "class B {\r\n    int x")
    assert result.error is None
    assert backend.changes()[0].after.startswith("class B {\r\n")


def test_repeated_edits_build_on_the_staged_version(backend):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    backend.edit("/src/A.cs", "int x = 2;", "int x = 3;")
    assert "int x = 3;" in backend.changes()[0].after


def test_new_file_takes_a_neighbours_line_ending(backend):
    backend.write("/src/B.cs", "class B {\n}\n")
    (change,) = backend.changes()
    assert change.before is None
    assert change.after == "class B {\r\n}\r\n"


def test_new_file_without_neighbours_uses_lf(backend):
    backend.write("/docs/new.md", "line\n")
    assert backend.changes()[0].after == "line\n"


def test_delete_is_staged(project, backend):
    assert backend.delete("/README.md").error is None
    assert (project / "README.md").exists()
    assert backend.read("/README.md").error == "File '/README.md' not found"
    assert backend.changes() == [Change("/README.md", "hello\n", None)]


def test_write_then_delete_of_a_new_file_is_no_change(backend):
    backend.write("/tmp.txt", "x")
    backend.delete("/tmp.txt")
    assert backend.changes() == []


def test_unchanged_rewrite_is_not_a_change(backend):
    backend.write("/README.md", "hello\n")
    assert backend.changes() == []


@pytest.mark.parametrize("path", ["/../outside.txt", "/src/../../outside.txt", "relative.txt"])
def test_writes_outside_the_project_are_refused(backend, path, tmp_path):
    assert backend.write(path, "x").error.startswith("Error: Path traversal not allowed")
    assert not (tmp_path / "outside.txt").exists()


def test_edit_of_missing_file_reports_not_found(backend):
    assert backend.edit("/nope.cs", "a", "b").error == "Error: File '/nope.cs' not found"


def test_listings_show_the_project_as_it_was(backend):
    backend.write("/src/B.cs", "class B {}\n")
    names = [entry["path"] for entry in backend.ls("/src").entries]
    assert any(n.endswith("A.cs") for n in names)
    assert not any(n.endswith("B.cs") for n in names)
    assert [m["path"] for m in backend.glob("**/*.cs").matches] == ["/src/A.cs"]
    assert [m["path"] for m in backend.grep("class B").matches] == []
    assert [m["path"] for m in backend.grep("int x").matches] == ["/src/A.cs"]


def test_a_search_can_ignore_case(backend):
    assert [m["path"] for m in backend.grep("INT X").matches] == []
    assert [m["path"] for m in backend.grep("INT X", ignore_case=True).matches] == ["/src/A.cs"]


def test_reads_show_the_project_until_a_file_is_staged(backend):
    assert backend.read("/README.md").file_data["content"] == "hello\n"
    backend.write("/README.md", "bye\n")
    assert backend.read("/README.md").file_data["content"] == "bye\n"


def test_downloads_follow_the_same_view_as_reads(backend):
    backend.write("/src/A.cs", "class A {}\n")
    backend.delete("/README.md")
    outside, staged, deleted = backend.download_files(["/../x", "/src/A.cs", "/README.md"])
    assert staged.content is not None and b"class A {}" in staged.content
    assert deleted.error == "file_not_found"
    assert (outside.error, outside.content) == ("invalid_path", None)


def test_uploads_are_refused(project, backend):
    (response,) = backend.upload_files([("/new.bin", b"x")])
    assert response.error == "permission_denied"
    assert backend.changes() == [] and not (project / "new.bin").exists()


def test_edit_whose_old_string_is_missing_changes_nothing(backend):
    result = backend.edit("/src/A.cs", "int z = 9;", "int z = 0;")
    assert result.error is not None and "not found" in result.error
    assert backend.changes() == []


@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("/../outside.txt", "Path traversal not allowed"),
        ("/src", "is a directory"),
        ("/nope.txt", "not found"),
    ],
)
def test_bad_deletes_are_refused(backend, path, error):
    result = backend.delete(path)
    assert result.error is not None and error in result.error
    assert backend.changes() == []


def test_edit_outside_the_project_is_refused(backend, tmp_path):
    (tmp_path / "outside.txt").write_text("a")
    assert backend.edit("/../outside.txt", "a", "b").error is not None
    assert (tmp_path / "outside.txt").read_text() == "a"
    assert backend.changes() == []


def test_deleted_file_can_be_written_again(backend):
    backend.delete("/README.md")
    assert backend.edit("/README.md", "hello", "x").error is not None  # gone for edits
    backend.write("/README.md", "back\n")
    assert backend.changes() == [Change("/README.md", "hello\n", "back\n")]


# --- files that are not UTF-8 text ---------------------------------------------

CP1251 = "привет\r\n".encode("cp1251")


@pytest.mark.parametrize("content", [CP1251, b"\x89PNG\xff\xfe\x00"])
def test_a_file_that_is_not_utf8_cannot_be_changed(project, backend, content):
    (project / "src" / "Old.cs").write_bytes(content)
    for result in (
        backend.edit("/src/Old.cs", "x", "y"),
        backend.write("/src/Old.cs", "new\n"),
        backend.delete("/src/Old.cs"),
    ):
        assert result.error == "Error: '/src/Old.cs' is not UTF-8 text, so it can't be changed"
    assert backend.changes() == []
    assert raw(project / "src" / "Old.cs") == content


def test_a_new_file_ignores_a_neighbour_that_is_not_utf8(project, backend):
    (project / "src" / "0.cs").write_bytes(CP1251)  # sorts before A.cs
    assert backend.write("/src/New.cs", "class New {}\n").error is None
    assert backend.changes() == [Change("/src/New.cs", None, "class New {}\r\n")]


def test_a_byte_order_mark_is_kept(project, backend):
    (project / "src" / "Bom.cs").write_bytes(b"\xef\xbb\xbfclass Bom { int x = 1; }\r\n")
    assert backend.edit("/src/Bom.cs", "x = 1", "x = 2").error is None
    apply_changes(project, backend.changes())
    assert raw(project / "src" / "Bom.cs") == b"\xef\xbb\xbfclass Bom { int x = 2; }\r\n"


def test_apply_treats_a_file_that_is_no_longer_utf8_as_changed(project, backend):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    batch = backend.changes()
    (project / "src" / "A.cs").write_bytes(CP1251)
    assert apply_changes(project, batch) == ([], ["/src/A.cs"])
    assert raw(project / "src" / "A.cs") == CP1251


# --- applying an approved batch -----------------------------------------------


def test_apply_writes_edits_creates_and_deletes(project, backend):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    backend.write("/src/B.cs", "class B {}\n")
    backend.delete("/README.md")
    applied, conflicts = apply_changes(project, backend.changes())
    assert conflicts == []
    assert sorted(applied) == ["/README.md", "/src/A.cs", "/src/B.cs"]
    assert raw(project / "src" / "A.cs") == CRLF_FILE.replace("1", "2").encode()
    assert (project / "src" / "B.cs").exists()
    assert not (project / "README.md").exists()


def test_apply_refuses_files_changed_since_staging(project, backend):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    batch = backend.changes()
    (project / "src" / "A.cs").write_bytes(b"someone else edited this\r\n")
    applied, conflicts = apply_changes(project, batch)
    assert (applied, conflicts) == ([], ["/src/A.cs"])
    assert raw(project / "src" / "A.cs") == b"someone else edited this\r\n"


def test_apply_is_all_or_nothing(project, backend):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    backend.write("/src/B.cs", "class B {}\n")
    backend.delete("/README.md")
    batch = backend.changes()
    (project / "src" / "A.cs").write_bytes(b"someone else edited this\r\n")

    assert apply_changes(project, batch) == ([], ["/src/A.cs"])
    # The files that could have been written were left alone too.
    assert not (project / "src" / "B.cs").exists()
    assert raw(project / "README.md") == b"hello\n"


def test_a_failed_write_puts_back_what_was_already_written(project, backend, monkeypatch):
    backend.delete("/README.md")
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    backend.write("/src/B.cs", "class B {}\n")
    backend.write("/src/C.cs", "class C {}\n")
    batch = backend.changes()
    put = StagedBackend._put

    def failing_put(target, text):
        if target.name == "C.cs":
            raise PermissionError("locked")
        put(target, text)

    monkeypatch.setattr(StagedBackend, "_put", staticmethod(failing_put))
    with pytest.raises(PermissionError):
        apply_changes(project, batch)

    assert raw(project / "README.md") == b"hello\n"  # the delete was undone
    assert raw(project / "src" / "A.cs") == CRLF_FILE.encode()  # the edit was undone
    assert not (project / "src" / "B.cs").exists()  # the new file was removed


def test_apply_twice_is_safe(project, backend):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    batch = backend.changes()
    apply_changes(project, batch)
    assert apply_changes(project, batch) == (["/src/A.cs"], [])


# --- mixed line endings (found on a real Unity file) ---------------------------

MIXED = "a\r\nb\nc\r\nd\n"


def test_mixed_endings_survive_an_edit_line_by_line(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "m.cs").write_bytes(MIXED.encode())
    backend = StagedBackend(root, tmp_path / "s")
    backend.edit("/m.cs", "b", "B1\nB2")
    # Untouched lines keep their own ending; the replaced line's ending (LF)
    # goes to both lines that replace it.
    assert backend.changes()[0].after == "a\r\nB1\nB2\nc\r\nd\n"


def test_full_rewrite_keeps_endings_of_unchanged_lines(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "m.cs").write_bytes(MIXED.encode())
    backend = StagedBackend(root, tmp_path / "s")
    backend.write("/m.cs", "a\nb\nC\nd\n")
    assert backend.changes()[0].after == "a\r\nb\nC\r\nd\n"


def test_missing_final_newline_is_kept(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "m.cs").write_bytes(b"a\r\nb")
    backend = StagedBackend(root, tmp_path / "s")
    backend.edit("/m.cs", "a", "A")
    assert backend.changes()[0].after == "A\r\nb"


REAL_FILE = (
    "C:/projects/impact/Impact/Packages/athena.shared/Runtime/Components/Character/"
    "CharacterAnimationState.cs"
)


@pytest.mark.skipif(
    not __import__("pathlib").Path(REAL_FILE).exists(), reason="impact checkout not present"
)
def test_replay_of_the_real_mixed_ending_file_changes_only_the_edited_lines(tmp_path):
    import pathlib

    original = pathlib.Path(REAL_FILE).read_bytes()
    root = tmp_path / "p"
    root.mkdir()
    (root / "S.cs").write_bytes(original)
    backend = StagedBackend(root, tmp_path / "s")
    result = backend.edit(
        "/S.cs",
        "/// Is jump input active this frame?",
        "/// True on the landing frame.\n/// Not input.",
    )
    assert result.error is None
    before = original.decode().splitlines(keepends=True)
    staged = backend.changes()[0].after
    assert staged is not None
    after = staged.splitlines(keepends=True)
    changed_before = [line for line in before if line not in after]
    changed_after = [line for line in after if line not in before]
    assert [line.strip() for line in changed_before] == ["/// Is jump input active this frame?"]
    assert [line.strip() for line in changed_after] == [
        "/// True on the landing frame.",
        "/// Not input.",
    ]


# --- staging a rejected batch again ---------------------------------------------


def test_restage_brings_back_edits_new_files_and_deletes(project, backend, tmp_path):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    backend.write("/src/B.cs", "class B {}\n")
    backend.delete("/README.md")
    batch = backend.changes()

    again = StagedBackend(project, tmp_path / "staging-2")
    assert again.restage(batch) == (["/README.md", "/src/A.cs", "/src/B.cs"], [])
    assert again.changes() == batch
    shown = again.read("/src/A.cs").file_data
    assert shown is not None and "int x = 2;" in shown["content"]
    assert again.read("/README.md").error is not None
    assert raw(project / "src" / "A.cs") == CRLF_FILE.encode()  # still only staged


def test_restage_skips_a_file_the_project_no_longer_matches(project, backend, tmp_path):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    backend.edit("/README.md", "hello", "hi")
    batch = backend.changes()
    (project / "src" / "A.cs").write_bytes(b"someone else edited this\r\n")
    (project / "README.md").write_bytes("привет\n".encode("cp1251"))

    again = StagedBackend(project, tmp_path / "staging-2")
    assert again.restage(batch) == ([], ["/README.md", "/src/A.cs"])
    assert again.changes() == []


def test_a_restaged_change_is_dropped_by_writing_the_original_back(project, backend, tmp_path):
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    again = StagedBackend(project, tmp_path / "staging-2")
    again.restage(backend.changes())
    again.write("/src/A.cs", CRLF_FILE.replace("\r\n", "\n"))
    assert again.changes() == []


# --- one rule for paths: the real file decides (nexus.project_fs) ----------------


@pytest.fixture
def guarded(project):
    """A project with the two things no agent may change."""
    (project / ".env").write_bytes(b"KEY=original\n")
    (project / ".git" / "hooks").mkdir(parents=True)
    (project / ".git" / "config").write_bytes(b"[core]\n")
    return project


def tree(root) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_drive_letter_path_writes_nothing_anywhere(backend, tmp_path):
    """`/C:/x` joined to a folder is a path on drive C: it used to be written at
    once, outside the project and outside the batch."""
    target = tmp_path / "outside.txt"
    target.write_bytes(b"mine\n")
    virtual = "/" + target.as_posix()
    wanted = (
        f"Error: '{virtual}' is not a plain path: a name can't contain ':' or control characters"
    )
    assert backend.write(virtual, "x\n").error == wanted
    assert backend.edit(virtual, "mine", "x").error == wanted
    assert backend.delete(virtual).error == wanted
    assert backend.read(virtual).error == wanted.removeprefix("Error: ")
    assert target.read_bytes() == b"mine\n"
    assert backend.changes() == []
    with pytest.raises(PathRefused):
        apply_changes(backend.root, [Change(virtual, "mine\n", "x\n")])
    assert target.read_bytes() == b"mine\n"


def test_secrets_and_git_cannot_be_changed_under_any_name(guarded, backend):
    before = tree(guarded)
    env_names = [".env", *spellings(guarded / ".env")]
    git_names = [".git", *spellings(guarded / ".git")]
    paths = [f"/{name}" for name in env_names]
    paths += [f"/{name}/hooks/pre-commit" for name in git_names]
    paths += [f"/{name}/config" for name in git_names]
    paths += ["/sub/.git/hooks/pre-commit", "/sub/.env", "/sub/.env.local"]
    paths += [f"/{name}" for name in SECRET_FILES] + [f"/sub/{name}" for name in SECRET_FILES]
    for path in paths:
        assert backend.write(path, "x\n").error, path
        assert backend.edit(path, "original", "x").error, path
        assert backend.delete(path).error, path
        with pytest.raises(PathRefused):
            apply_changes(guarded, [Change(path, None, "x\n")])
    assert backend.changes() == []
    assert tree(guarded) == before
    assert backend.write("/.env", "x").error == (
        "Error: '/.env' is a secrets file; agents may not open it"
    )
    assert backend.write("/.git/config", "x").error == (
        "Error: '/.git/config' is inside a .git folder; agents may not change it"
    )


@pytest.mark.parametrize("secret", SECRET_FILES)
def test_a_secrets_file_cannot_be_read_under_any_name(guarded, backend, secret):
    (guarded / secret).write_bytes(b"KEY=original\n")
    for name in [secret, *spellings(guarded / secret)]:
        assert backend.read(f"/{name}").file_data is None, name
        assert backend.download_files([f"/{name}"])[0].content is None, name


def test_names_that_only_look_guarded_can_be_changed(guarded, backend):
    looks_guarded = ["/.gitignore", "/.github/ci.yml", "/src/app.env"]
    looks_guarded += [f"/{name}" for name in NOT_SECRET_FILES]
    for path in looks_guarded:
        assert backend.write(path, "x\n").error is None, path
    assert len(backend.changes()) == len(looks_guarded)


def test_a_link_out_of_the_project_cannot_be_written_through(project, backend, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    link_folder(project / "link", outside)
    assert backend.write("/link/new.txt", "x\n").error == (
        "Error: '/link/new.txt' leads outside the project"
    )
    with pytest.raises(PathRefused):
        apply_changes(project, [Change("/link/new.txt", None, "x\n")])
    assert list(outside.iterdir()) == []


def test_apply_refuses_the_whole_batch_before_writing_any_of_it(guarded):
    batch = [
        Change("/README.md", "hello\n", "bye\n"),
        Change("/.git/hooks/pre-commit", None, "x\n"),
    ]
    with pytest.raises(PathRefused, match="inside a .git folder"):
        apply_changes(guarded, batch)
    assert (guarded / "README.md").read_bytes() == b"hello\n"


def test_restage_skips_a_change_no_agent_may_make(guarded, backend):
    batch = [Change("/.env", "KEY=original\n", "KEY=x\n"), Change("/README.md", "hello\n", "bye\n")]
    assert backend.restage(batch) == (["/README.md"], ["/.env"])
    assert backend.changes() == [Change("/README.md", "hello\n", "bye\n")]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file names ignore case")
def test_one_file_named_two_ways_is_one_entry_with_every_edit(project, backend):
    """Each spelling used to be its own entry over the same staged file, so
    the second edit silently undid the first."""
    assert backend.edit("/src/A.cs", "class A", "class B").error is None
    assert backend.edit("/SRC/a.CS", "int x = 1;", "int x = 2;").error is None
    assert backend.write("/New.txt", "one\n").error is None
    assert backend.edit("/new.TXT", "one", "two").error is None
    # Reads find the staged file under either spelling too.
    assert backend.read("/NEW.TXT").file_data["content"] == "two\n"
    assert backend.download_files(["/NEW.TXT"])[0].content == b"two\n"
    assert backend.changes() == [
        Change("/New.txt", None, "two\n"),
        Change("/src/A.cs", CRLF_FILE, "class B {\r\n    int x = 2;\r\n}\r\n"),
    ]
    assert backend.delete("/NEW.txt").error is None
    assert [change.path for change in backend.changes()] == ["/src/A.cs"]


def test_a_sealed_batch_can_be_read_but_not_changed(project, backend):
    """The review before approval reads a batch through this backend; it must
    not be able to add to what the user is then asked to approve."""
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    batch = backend.changes()
    backend.seal()

    closed = "can't be changed: this batch is closed"
    assert backend.write("/New.cs", "x").error == f"Error: '/New.cs' {closed}"
    assert backend.edit("/src/A.cs", "int x = 2;", "int x = 3;").error == (
        f"Error: '/src/A.cs' {closed}"
    )
    assert backend.delete("/README.md").error == f"Error: '/README.md' {closed}"
    assert backend.restage([Change("/README.md", "hello\n", "bye\n")]) == ([], ["/README.md"])
    assert backend.changes() == batch
    assert "int x = 2;" in backend.read("/src/A.cs").file_data["content"]
    assert backend.read("/README.md").file_data["content"] == "hello\n"


# --- undoing a written batch ---------------------------------------------------------


def written_batch(project, backend):
    """A batch that edits, creates (in new folders and an old one) and deletes, written."""
    backend.edit("/src/A.cs", "int x = 1;", "int x = 2;")
    backend.write("/new/deep/B.cs", "class B {}\n")
    backend.write("/src/C.cs", "class C {}\n")
    backend.delete("/README.md")
    batch = backend.changes()
    folders = new_folders(project, batch)
    assert apply_changes(project, batch) == ([c.path for c in batch], [])
    return batch, folders


def test_the_folders_a_batch_will_create_are_found_before_it_is_written(project, backend):
    backend.write("/new/deep/B.cs", "class B {}\n")
    backend.write("/new/other/D.cs", "class D {}\n")
    backend.write("/src/C.cs", "class C {}\n")
    backend.delete("/README.md")

    assert new_folders(project, backend.changes()) == ["/new", "/new/deep", "/new/other"]


def test_a_batch_that_deletes_a_file_creates_no_folder(project):
    assert new_folders(project, [Change("/gone/Old.cs", "x\n", None)]) == []


def test_undo_puts_every_file_back_and_removes_the_folders_it_made(project, backend):
    before = {p: raw(p) for p in sorted(project.rglob("*")) if p.is_file()}
    batch, folders = written_batch(project, backend)
    assert folders == ["/new", "/new/deep"]
    assert (project / "new" / "deep" / "B.cs").exists() and not (project / "README.md").exists()

    restored, conflicts = undo_changes(project, batch, folders)

    assert (restored, conflicts) == ([c.path for c in batch], [])
    assert {p: raw(p) for p in sorted(project.rglob("*")) if p.is_file()} == before
    assert not (project / "new").exists()
    assert (project / "src").is_dir()  # a folder that was there stays


def test_undo_twice_changes_nothing_more(project, backend):
    batch, folders = written_batch(project, backend)
    undo_changes(project, batch, folders)
    state = {p: raw(p) for p in sorted(project.rglob("*")) if p.is_file()}

    assert undo_changes(project, batch, folders) == ([c.path for c in batch], [])
    assert {p: raw(p) for p in sorted(project.rglob("*")) if p.is_file()} == state


def test_undo_is_all_or_nothing_when_a_file_changed_since(project, backend):
    batch, folders = written_batch(project, backend)
    (project / "src" / "C.cs").write_bytes(b"edited by a tool\n")
    (project / "new" / "deep" / "B.cs").unlink()  # leaves a folder the batch made empty
    state = {p: raw(p) for p in sorted(project.rglob("*")) if p.is_file()}

    assert undo_changes(project, batch, folders) == ([], ["/src/C.cs"])
    assert {p: raw(p) for p in sorted(project.rglob("*")) if p.is_file()} == state
    assert (project / "new" / "deep").is_dir()  # nothing was put back, folders included


def test_undo_leaves_a_folder_that_holds_something_else(project, backend):
    batch, folders = written_batch(project, backend)
    (project / "new" / "notes.txt").write_bytes(b"mine\n")

    assert undo_changes(project, batch, folders)[1] == []
    assert not (project / "new" / "deep").exists()  # empty, so removed
    assert raw(project / "new" / "notes.txt") == b"mine\n"


def test_undo_refuses_what_apply_refuses(project, backend):
    batch, folders = written_batch(project, backend)

    with pytest.raises(PathRefused, match="private in this project"):
        undo_changes(project, batch, folders, Private(("src",)))
    assert (project / "new" / "deep" / "B.cs").exists()  # nothing was put back
