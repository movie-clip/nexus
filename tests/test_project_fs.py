"""The one path rule (``locate``) and the read-only project backend on it."""

import sys

import pytest
from deepagents.backends.protocol import GlobResult, GrepResult, LsResult

from nexus.project_fs import PathRefused, ProjectFiles, in_git, is_secret, locate, real_root
from tests.paths import NOT_SECRET_FILES, SECRET_FILES, link_folder, short_name, spellings


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "Jump.cs").write_bytes(b"class Jump {}\n")
    (root / ".env").write_text("SECRET=hunter2\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    return root


# --- locate -------------------------------------------------------------------


def test_a_plain_path_is_the_file_and_its_own_name(project):
    root = real_root(project)
    assert locate(root, "/src/Jump.cs") == (root / "src" / "Jump.cs", "/src/Jump.cs")
    assert locate(root, "/") == (root, "/")
    # Extra slashes, dots and backslashes are the same path.
    assert locate(root, "//src/./Jump.cs")[1] == "/src/Jump.cs"
    assert locate(root, "\\src\\Jump.cs")[1] == "/src/Jump.cs"


def test_a_file_that_does_not_exist_yet_keeps_its_name_as_written(project):
    root = real_root(project)
    assert locate(root, "/src/New.cs") == (root / "src" / "New.cs", "/src/New.cs")
    assert locate(root, "/new/deep/File.cs")[1] == "/new/deep/File.cs"


@pytest.mark.parametrize(
    ("path", "why"),
    [
        ("/C:/Windows/win.ini", "a name can't contain ':' or control characters"),
        ("/src/Jump.cs::$DATA", "a name can't contain ':' or control characters"),
        ("/.git::$INDEX_ALLOCATION/config", "a name can't contain ':' or control characters"),
        ("/src/a\tb", "a name can't contain ':' or control characters"),
        ("/.env ", "a name can't end with a dot or a space"),
        ("/.git./config", "a name can't end with a dot or a space"),
        ("/src /Jump.cs", "a name can't end with a dot or a space"),
        ("/...", "a name can't end with a dot or a space"),
    ],
)
def test_a_spelling_windows_would_rewrite_is_refused(project, path, why):
    with pytest.raises(PathRefused) as refused:
        locate(real_root(project), path)
    assert str(refused.value) == f"'{path}' is not a plain path: {why}"


@pytest.mark.parametrize("path", ["/../outside.txt", "/src/../../x", "/~/x", "src/Jump.cs", "C:/x"])
def test_traversal_and_paths_that_do_not_start_at_the_root_are_refused(project, path):
    with pytest.raises(PathRefused, match="Path traversal not allowed"):
        locate(real_root(project), path)


def test_a_path_through_a_link_out_of_the_project_is_refused(project, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    link_folder(project / "link", outside)
    with pytest.raises(PathRefused, match="'/link/new.txt' leads outside the project"):
        locate(real_root(project), "/link/new.txt")


def test_a_link_that_stays_inside_the_project_is_the_folder_it_points_to(project):
    link_folder(project / "alias", project / "src")
    assert locate(real_root(project), "/alias/Jump.cs")[1] == "/src/Jump.cs"


def test_a_null_character_never_reaches_the_file_system(project):
    with pytest.raises(PathRefused, match="control characters"):
        locate(real_root(project), "/src/a\0b")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows opens one file under many names")
def test_every_name_windows_opens_a_file_by_is_one_canonical_path(project):
    root = real_root(project)
    assert locate(root, "/.ENV")[1] == "/.env"
    assert locate(root, "/SRC/jump.CS")[1] == "/src/Jump.cs"
    short = short_name(project / ".env")
    if short:  # 8.3 names can be turned off for a drive
        assert locate(root, f"/{short}")[1] == "/.env"


def test_the_project_folder_itself_may_be_given_by_another_name(project):
    short = short_name(project)
    if short:
        assert real_root(project.with_name(short)) == real_root(project)


# --- is_secret, in_git ----------------------------------------------------------


@pytest.mark.parametrize("path", ["/.env", "/.ENV", "/sub/.env", "/sub/.env.local", "/.Env.Prod"])
def test_env_files_are_secrets(path):
    assert is_secret(path)


@pytest.mark.parametrize("name", SECRET_FILES)
def test_a_secrets_file_is_one_in_any_folder_and_in_any_case(name):
    """Before, only `.env` and `.env.*` were: `.envrc` and key files were read
    like any other file."""
    for path in (f"/{name}", f"/sub/dir/{name}", f"/{name.upper()}", f"/sub/{name.title()}"):
        assert is_secret(path), path


@pytest.mark.parametrize("path", ["/.env/lib/site.py", "/server.pem/readme.txt", "/id_rsa/x", "/"])
def test_a_folder_named_like_a_secrets_file_doesnt_make_its_files_secret(path):
    assert not is_secret(path)


@pytest.mark.parametrize("name", NOT_SECRET_FILES)
def test_other_names_are_not(name):
    assert not is_secret(f"/{name}")
    assert not is_secret(f"/src/{name}")


@pytest.mark.parametrize("path", ["/.git", "/.git/config", "/.GIT/hooks/x", "/sub/.git/hooks/x"])
def test_git_folders_at_any_depth(path):
    assert in_git(path)


@pytest.mark.parametrize("path", ["/.gitignore", "/.github/workflows/ci.yml", "/src/git/x", "/"])
def test_names_that_only_look_like_git(path):
    assert not in_git(path)


# --- ProjectFiles ---------------------------------------------------------------


def paths(result: LsResult | GlobResult | GrepResult) -> list[str]:
    found = result.entries if isinstance(result, LsResult) else result.matches
    assert found is not None, result.error
    return [item["path"].rstrip("/") for item in found]


def test_reads_go_through(project):
    files = ProjectFiles(project)
    data = files.read("/src/Jump.cs").file_data
    assert data is not None and "class Jump" in data["content"]
    assert set(paths(files.ls("/"))) == {"/src", "/.git"}  # not `/.env`: a secrets file
    assert paths(files.glob("**/*.cs")) == ["/src/Jump.cs"]
    assert paths(files.glob("*.cs", "/src")) == ["/src/Jump.cs"]
    assert paths(files.grep("Jump", "/src")) == ["/src/Jump.cs"]
    assert files.download_files(["/src/Jump.cs"])[0].content == b"class Jump {}\n"


@pytest.mark.parametrize("secret", SECRET_FILES)
def test_a_secrets_file_is_never_read_whatever_it_is_called(project, secret):
    (project / secret).write_text("SECRET=hunter2\n")
    files = ProjectFiles(project)
    for name in [secret, *spellings(project / secret)]:
        path = f"/{name}"
        assert files.read(path).file_data is None, name
        assert files.read(path).error, name
        assert files.grep("hunter2", path).matches is None, name
        assert files.download_files([path])[0].content is None, name
        assert files.download_files([path])[0].error in ("permission_denied", "invalid_path")
    wanted = f"'/{secret}' is a secrets file; agents may not open it"
    assert files.read(f"/{secret}").error == wanted
    assert files.download_files([f"/{secret}"])[0].error == "permission_denied"


@pytest.mark.parametrize("name", NOT_SECRET_FILES)
def test_a_file_that_only_looks_like_a_secrets_file_is_read(project, name):
    (project / name).write_text("plain\n")
    assert ProjectFiles(project).read(f"/{name}").error is None


@pytest.mark.parametrize("ripgrep", [True, False])
def test_a_search_of_the_project_never_returns_a_secrets_file(project, monkeypatch, ripgrep):
    """ripgrep skips dot files by itself; Deep Agents' search without ripgrep
    reads them, so the backend drops those matches."""
    if not ripgrep:
        monkeypatch.setattr("deepagents.backends.filesystem._resolve_ripgrep_path", lambda: None)
    files = ProjectFiles(project)
    (project / "notes.txt").write_text("the password is not hunter2\n")
    for secret in SECRET_FILES:
        (project / secret).write_text("SECRET=hunter2\n")
    assert paths(files.grep("hunter2")) == ["/notes.txt"]


@pytest.mark.parametrize("ripgrep", [True, False])
def test_a_search_can_ignore_case(project, monkeypatch, ripgrep):
    """Deep Agents' ``grep`` tool offers ``ignore_case``; a backend that doesn't
    take it is searched case-sensitively without the agent being told."""
    if not ripgrep:
        monkeypatch.setattr("deepagents.backends.filesystem._resolve_ripgrep_path", lambda: None)
    files = ProjectFiles(project)
    assert paths(files.grep("CLASS jump", "/src")) == []
    assert paths(files.grep("CLASS jump", "/src", ignore_case=True)) == ["/src/Jump.cs"]
    # The secrets file stays out of the results either way.
    (project / "notes.txt").write_text("the password is not hunter2\n")
    assert paths(files.grep("HUNTER2", ignore_case=True)) == ["/notes.txt"]


def test_a_search_that_fails_reports_its_error(project):
    assert ProjectFiles(project).grep("x", "/src/../..").error == (
        "Path traversal not allowed: /src/../.."
    )


def test_paths_out_of_the_project_are_errors_not_exceptions(project, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "private.txt").write_text("hunter2\n")
    link_folder(project / "link", outside)
    files = ProjectFiles(project)
    wanted = "'/link' leads outside the project"
    assert files.read("/link/private.txt").error == "'/link/private.txt' leads outside the project"
    assert files.ls("/link").error == wanted
    assert files.glob("*", "/link").error == wanted
    assert files.grep("hunter2", "/link").error == wanted
    assert files.download_files(["/link/private.txt"])[0].error == "invalid_path"


def test_nothing_can_be_written_through_it(project):
    files = ProjectFiles(project)
    refused = "Error: this agent can read the project but not change it"
    assert files.write("/new.txt", "x").error == refused
    assert files.edit("/src/Jump.cs", "Jump", "Hop").error == refused
    assert files.delete("/src/Jump.cs").error == refused
    assert files.upload_files([("/new.bin", b"x")])[0].error == "permission_denied"
    assert not (project / "new.txt").exists()
    assert (project / "src" / "Jump.cs").read_bytes() == b"class Jump {}\n"


@pytest.mark.parametrize("ripgrep", [True, False])
def test_a_search_returns_text_outside_the_windows_code_page(project, monkeypatch, ripgrep):
    """ripgrep prints UTF-8, and Deep Agents reads it with Python's default
    encoding. Before UTF-8 mode that was cp1252 on Windows: the warning sign
    has a byte cp1252 gives no character (the search raised and a real run
    failed, 2026-12-20), a dash came back as three other characters, and a
    file with such a letter in its name lost its matches."""
    if not ripgrep:
        monkeypatch.setattr("deepagents.backends.filesystem._resolve_ripgrep_path", lambda: None)
    (project / "docs").mkdir()
    status = "| core | \u26a0\ufe0f Fragile |\n| shared | \u274c Split \u2014 later |\n"
    (project / "docs" / "status.md").write_bytes(status.encode())
    (project / "docs" / "caf\u00e9.md").write_bytes(b"| plain |\n")
    found = ProjectFiles(project).grep("|", "/docs")
    assert found.error is None
    assert found.matches is not None
    assert sorted((m["path"], m["line"], m["text"]) for m in found.matches) == [
        ("/docs/caf\u00e9.md", 1, "| plain |"),
        ("/docs/status.md", 1, "| core | \u26a0\ufe0f Fragile |"),
        ("/docs/status.md", 2, "| shared | \u274c Split \u2014 later |"),
    ]
