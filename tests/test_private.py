"""A project's own private files: ``private`` in ``projects/<name>.toml``.

Secrets files are the same in every project. A project can also hold files of
its own that no agent should open (bank statements, exported data): what an
agent reads goes to the model's API and into the traces. The project's config
lists them as glob patterns, and they are treated as secrets files are: no
agent can read, change, list or search them, under any name that opens them.
Scripted models: no API calls.
"""

import sys

import pytest
import wcmatch.glob as wcglob
from deepagents.backends.protocol import GlobResult, GrepResult, LsResult
from deepagents.middleware.filesystem import _FS_WCMATCH_FLAGS
from langchain_core.messages import ToolMessage

from nexus import commands
from nexus.errors import InputError
from nexus.pipelines import ask, team
from nexus.project_fs import PathRefused, Private, ProjectFiles
from nexus.run import open_runs_db, resume_pipeline, run_pipeline
from nexus.staging import Change, StagedBackend, apply_changes
from tests.fakes import ScriptedOrchestrator, decide, final, reviewing, scripted, tool_call
from tests.paths import link_folder
from tests.test_commands import toml_str

PATTERNS = ("docs/statements", "data/raw/**", "**/*.ledger", "notes/{a,b}.txt")
PRIVATE = [
    "/docs/statements/summary.txt",
    "/docs/statements/2026/q1.csv",
    "/data/raw/trades.csv",
    "/top.ledger",
    "/src/deep/x.ledger",
    "/notes/a.txt",
]
PUBLIC = ["/README.md", "/docs/contracts/fields.md", "/data/readme.md", "/notes/c.txt"]


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    for path in PRIVATE:
        file = root / path.lstrip("/")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("account 12345: hunter2\n")
    for path in PUBLIC:
        file = root / path.lstrip("/")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("nothing to hide; the word hunter2 is public here\n")
    (root / ".env").write_text("SECRET=hunter2\n")
    return root


@pytest.fixture
def private():
    return Private(PATTERNS)


def paths(result: LsResult | GlobResult | GrepResult) -> list[str]:
    items = result.entries if isinstance(result, LsResult) else result.matches
    return sorted({item["path"].rstrip("/") for item in items or []})


# --- what a pattern covers --------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        *PRIVATE,
        "/docs/statements",  # the folder a pattern names
        "/DOCS/Statements/Summary.TXT",  # in any case
        "/data/raw/deep/er/x.bin",
        "/x.ledger",
        "/notes/b.txt",
        "/.hidden.ledger",
        "/data/raw/.hidden",
    ],
)
def test_a_pattern_covers_what_it_matches_and_everything_in_a_folder_it_matches(private, path):
    assert private.marked(path)
    assert private.hidden(path)


@pytest.mark.parametrize(
    "path",
    [
        *PUBLIC,
        "/",
        "/docs",
        "/docs/statements.md",
        "/docs/statementsold/x.csv",
        "/data/raw",  # `data/raw/**` is what the folder holds, not the folder
        "/data/rawer/x.csv",
        "/src/ledger",
        "/src/x.ledger.txt",
        "/sub/notes/a.txt",  # a pattern starts at the project root
    ],
)
def test_a_pattern_covers_nothing_else(private, path):
    assert not private.marked(path)
    assert not private.hidden(path)


def test_one_star_stays_in_its_folder_and_two_cross_folders():
    assert Private(("*.csv",)).marked("/a.csv")
    assert not Private(("*.csv",)).marked("/sub/a.csv")
    assert Private(("**/*.csv",)).marked("/a.csv")
    assert Private(("**/*.csv",)).marked("/sub/deep/a.csv")


def test_a_secrets_file_is_hidden_in_every_project(private):
    assert Private().hidden("/sub/.env")
    assert private.hidden("/sub/.env")
    assert not private.marked("/sub/.env")
    assert not Private().hidden("/docs/statements/summary.txt")


@pytest.mark.parametrize(
    "pattern",
    ["", " ", " docs", "docs ", "/docs", "C:/docs", "docs\\statements", "docs/../x", "..", "~/x"]
    + ["docs//x", "./docs", "docs/", "docs/./x"],
)
def test_a_pattern_that_isnt_a_plain_path_from_the_project_root_is_refused(pattern):
    with pytest.raises(ValueError, match="private"):
        Private((pattern,))


def test_the_permission_rules_cover_what_the_patterns_cover(private):
    """Deep Agents' permission rules run first, on the path as the agent wrote
    it, with the patterns ``globs`` gives them. They must refuse what the
    real-file rule refuses, or an agent would see two different answers."""
    globs = private.globs()
    samples = [*PRIVATE, *PUBLIC, "/docs/statements", "/data/raw", "/docs", "/sub/notes/a.txt"]
    samples += ["/.env", "/sub/id_rsa", "/x.pem"]
    for path in samples:
        by_permission_rule = any(wcglob.globmatch(path, g, flags=_FS_WCMATCH_FLAGS) for g in globs)
        assert by_permission_rule == private.hidden(path), path


# --- the read-only backend -----------------------------------------------------------


@pytest.mark.parametrize("path", PRIVATE)
def test_a_private_file_is_never_read(project, private, path):
    files = ProjectFiles(project, private)
    assert files.read(path).file_data is None
    assert files.read(path).error == f"'{path}' is private in this project; agents may not open it"
    assert files.download_files([path])[0].content is None
    assert files.download_files([path])[0].error == "permission_denied"
    assert files.grep("hunter2", path).matches is None
    if sys.platform == "win32":  # one file under many names
        assert files.read(path.upper()).file_data is None
        assert files.download_files([path.upper()])[0].content is None


@pytest.mark.parametrize("path", PUBLIC)
def test_other_files_are_read(project, private, path):
    assert ProjectFiles(project, private).read(path).error is None


def test_without_patterns_nothing_but_secrets_files_is_hidden(project):
    files = ProjectFiles(project)
    assert files.read("/docs/statements/summary.txt").error is None
    assert files.read("/.env").error == "'/.env' is a secrets file; agents may not open it"


def test_a_listing_never_shows_a_private_file_or_a_secrets_file(project, private):
    files = ProjectFiles(project, private)
    assert paths(files.ls("/")) == ["/README.md", "/data", "/docs", "/notes", "/src"]
    assert paths(files.ls("/docs")) == ["/docs/contracts"]
    assert paths(files.ls("/notes")) == ["/notes/c.txt"]
    assert paths(files.ls("/data")) == ["/data/raw", "/data/readme.md"]
    assert paths(files.ls("/data/raw")) == []  # the folder is there; what it holds is hidden
    assert files.ls("/docs/statements").entries is None
    assert files.ls("/docs/statements").error == (
        "'/docs/statements' is private in this project; agents may not open it"
    )


def test_a_file_search_never_shows_one(project, private):
    files = ProjectFiles(project, private)
    assert paths(files.glob("**/*.csv")) == []
    assert paths(files.glob("**/*.ledger")) == []
    assert paths(files.glob("*", "/notes")) == ["/notes/c.txt"]
    found = paths(files.glob("**/*"))
    assert set(PUBLIC) <= set(found)
    assert not set(found) & {*PRIVATE, "/.env", "/docs/statements"}
    assert files.glob("*", "/docs/statements").error
    nothing = files.glob("**/*.nothing")
    assert (nothing.error, nothing.matches) == (None, [])


@pytest.mark.parametrize("ripgrep", [True, False])
def test_a_text_search_never_returns_one(project, private, monkeypatch, ripgrep):
    if not ripgrep:
        monkeypatch.setattr("deepagents.backends.filesystem._resolve_ripgrep_path", lambda: None)
    files = ProjectFiles(project, private)
    assert paths(files.grep("hunter2")) == sorted(PUBLIC)
    assert paths(files.grep("hunter2", "/data")) == ["/data/readme.md"]
    assert files.grep("hunter2", "/docs/statements").matches is None


@pytest.mark.parametrize("ripgrep", [True, False])
def test_a_link_to_a_private_folder_opens_nothing(project, private, monkeypatch, ripgrep):
    """A folder inside the project can be a link to another one inside it:
    `/shortcut/summary.txt` is `/docs/statements/summary.txt`."""
    if not ripgrep:
        monkeypatch.setattr("deepagents.backends.filesystem._resolve_ripgrep_path", lambda: None)
    link_folder(project / "shortcut", project / "docs" / "statements")
    files = ProjectFiles(project, private)
    wanted = "'/docs/statements/summary.txt' is private in this project; agents may not open it"
    assert files.read("/shortcut/summary.txt").error == wanted
    assert files.download_files(["/shortcut/summary.txt"])[0].content is None
    assert files.ls("/shortcut").entries is None
    assert files.glob("*", "/shortcut").matches is None
    assert files.grep("hunter2", "/shortcut").matches is None
    for found in (files.glob("**/*"), files.glob("**/*.txt"), files.grep("hunter2")):
        assert not [p for p in paths(found) if "summary" in p or "q1" in p], paths(found)


def test_a_result_that_leads_out_of_the_project_is_dropped(project, private, tmp_path):
    """Deep Agents' own listing and search skip a folder link that leads out
    of the project. This layer doesn't count on that: a result it can't place
    inside the project is not shown."""
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "taken.txt").write_text("hunter2\n")
    link_folder(project / "link", outside)
    files = ProjectFiles(project, private)
    assert "/link" not in paths(files.ls("/"))
    assert not [p for p in paths(files.glob("**/*")) if "taken" in p]

    class FollowsLinks:
        def ls(self, path):
            return LsResult(entries=[{"path": "/link/taken.txt"}, {"path": "/README.md"}])

        def glob(self, pattern, path=None):
            return GlobResult(matches=[{"path": "/link/taken.txt"}, {"path": "/README.md"}])

        def grep(self, pattern, path=None, glob=None, **options):
            return GrepResult(
                matches=[
                    {"path": "/link/taken.txt", "line": 1, "text": "hunter2"},
                    {"path": "/a", "line": 1, "text": "hunter2"},
                ]
            )

    files.files = FollowsLinks()  # type: ignore[assignment]
    assert paths(files.ls("/")) == ["/README.md"]
    assert paths(files.glob("**/*")) == ["/README.md"]
    assert paths(files.grep("hunter2")) == ["/a"]


# --- the engineer's backend ------------------------------------------------------------


@pytest.fixture
def staged(project, private, tmp_path):
    return StagedBackend(project, tmp_path / "stage", private)


def tree(root) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_private_file_cannot_be_changed_or_read_by_the_engineer(project, private, staged):
    before = tree(project)
    for path in [*PRIVATE, "/docs/statements/new.csv", "/data/raw/new/x.csv", "/new.ledger"]:
        wanted = f"Error: '{path}' is private in this project; agents may not open it"
        assert staged.write(path, "x\n").error == wanted
        assert staged.edit(path, "hunter2", "x").error == wanted
        assert staged.delete(path).error == wanted
        assert staged.read(path).file_data is None
        assert staged.download_files([path])[0].content is None
        with pytest.raises(PathRefused):
            apply_changes(project, [Change(path, None, "x\n")], private)
    assert staged.changes() == []
    assert tree(project) == before
    assert paths(staged.ls("/docs")) == ["/docs/contracts"]
    assert paths(staged.grep("hunter2")) == sorted(PUBLIC)
    assert paths(staged.glob("**/*.csv")) == []


def test_other_files_can_be_changed(project, private, staged):
    assert staged.write("/docs/contracts/new.md", "x\n").error is None
    assert staged.edit("/README.md", "hunter2", "x").error is None
    applied, conflicts = apply_changes(project, staged.changes(), private)
    assert (applied, conflicts) == (["/README.md", "/docs/contracts/new.md"], [])


def test_a_batch_is_not_staged_again_where_it_names_a_private_file(project, private, staged):
    batch = [
        Change("/top.ledger", (project / "top.ledger").read_bytes().decode(), "x\n"),
        Change("/README.md", (project / "README.md").read_bytes().decode(), "bye\n"),
    ]
    assert staged.restage(batch) == (["/README.md"], ["/top.ledger"])


# --- the project's config ---------------------------------------------------------------


def write_config(tmp_path, project, body: str) -> None:
    folder = tmp_path / "projects"
    folder.mkdir(exist_ok=True)
    (folder / "p.toml").write_text(f"path = {toml_str(project.as_posix())}\n{body}")


def configured(tmp_path, project) -> None:
    write_config(tmp_path, project, f"private = {list(PATTERNS)!r}\n")


def test_a_project_lists_its_private_files_in_its_config(tmp_path, project):
    configured(tmp_path, project)
    config = commands.find_config(project, tmp_path / "projects")
    assert config is not None and tuple(config.private) == PATTERNS
    assert commands.private_of(project, tmp_path / "projects") == Private(PATTERNS)


def test_a_project_without_the_list_or_without_a_config_has_none(tmp_path, project):
    assert commands.private_of(project, tmp_path / "projects") == Private()
    write_config(tmp_path, project, "")
    assert commands.private_of(project, tmp_path / "projects") == Private()


@pytest.mark.parametrize("pattern", ["/docs", "docs/../x", "docs\\\\x", ""])
def test_a_bad_pattern_stops_the_run_and_names_it(tmp_path, project, pattern):
    write_config(tmp_path, project, f'private = ["docs/ok", "{pattern}"]\n')
    with pytest.raises(InputError, match="private"):
        commands.find_config(project, tmp_path / "projects")


def test_a_bad_pattern_stops_either_pipeline_before_its_first_model_call(tmp_path, project):
    write_config(tmp_path, project, 'private = ["/docs"]\n')
    asked: list = []
    graph = ask.build(
        model_factory=lambda: asked.append(1),  # type: ignore[arg-type,return-value]
        projects_dir=tmp_path / "projects",
    ).compile(name="ask")
    inputs = {"request": "What is here?", "project": str(project)}
    wanted = "private pattern '/docs' must start at the project folder, like docs/statements"
    result = run_pipeline(graph, "a", inputs, open_runs_db())
    assert (result.status, result.failed_node) == ("failed", "answer")
    assert wanted in (result.error or "")
    assert asked == []

    orch = ScriptedOrchestrator(decide("finish", answer="Nothing."))
    result = run_pipeline(team_graph(tmp_path, orch, []), "t", inputs, open_runs_db())
    assert (result.status, result.failed_node) == ("failed", "orchestrator")
    assert wanted in (result.error or "")
    assert orch.calls == []


# --- through the agents -------------------------------------------------------------------


def tool_results(messages) -> list[str]:
    return [m.text for m in messages if isinstance(m, ToolMessage)]


def ask_with(tmp_path, project, *calls) -> list[str]:
    """What the ask agent's tool calls returned."""
    seen: list = []

    def model():
        fake = scripted(*calls, final("done"))
        seen.append(fake)
        return fake

    graph = ask.build(model_factory=model, projects_dir=tmp_path / "projects").compile(name="ask")
    inputs = {"request": "What do the statements say?", "project": str(project)}
    result = run_pipeline(graph, "t", inputs, open_runs_db())
    assert result.status == "completed"
    return tool_results(seen[0].seen_prompts[-1])


@pytest.mark.parametrize("path", PRIVATE)
def test_the_ask_agent_cannot_read_a_private_file(tmp_path, project, path):
    configured(tmp_path, project)
    (result,) = ask_with(tmp_path, project, tool_call("read_file", file_path=path))
    assert result == f"Error: permission denied for read on {path}"


def test_the_ask_agent_reads_it_when_the_project_doesnt_list_it(tmp_path, project):
    (result,) = ask_with(
        tmp_path, project, tool_call("read_file", file_path="/docs/statements/summary.txt")
    )
    assert "hunter2" in result


def test_the_ask_agent_finds_no_private_file_by_listing_or_searching(tmp_path, project):
    configured(tmp_path, project)
    link_folder(project / "shortcut", project / "docs" / "statements")
    results = ask_with(
        tmp_path,
        project,
        tool_call("ls", path="/docs"),
        tool_call("ls", path="/shortcut"),
        tool_call("glob", pattern="**/*"),
        tool_call("grep", pattern="hunter2"),
        tool_call("grep", pattern="hunter2", path="/shortcut"),
        tool_call("read_file", file_path="/shortcut/summary.txt"),
    )
    *found, read = results
    assert len(found) == 5
    for result in found:
        assert "12345" not in result
        for name in ("summary.txt", "q1.csv", "trades.csv", "top.ledger", "x.ledger", "a.txt"):
            assert name not in result, result
    assert "/docs/contracts" in found[0]
    assert "/README.md" in found[3]
    # The permission rule sees `/shortcut/...`; the real file is what refuses it.
    assert read == (
        "Error: '/docs/statements/summary.txt' is private in this project; agents may not open it"
    )


def team_graph(tmp_path, orchestrator, specialists):
    queue = list(specialists)

    def model_for(role):
        if role == "review":
            return reviewing()  # every batch is reviewed (tests/test_team_review.py)
        return orchestrator if role == "orchestrator" else queue.pop(0)

    return team.build(model_for=model_for, projects_dir=tmp_path / "projects").compile(name="team")


@pytest.mark.parametrize("role", ["scout", "reviewer"])
def test_a_read_only_specialist_cannot_read_a_private_file(tmp_path, project, role):
    configured(tmp_path, project)
    specialist = scripted(
        tool_call("read_file", file_path="/data/raw/trades.csv"), final("Could not read it.")
    )
    orch = ScriptedOrchestrator(decide(role, brief="Read it."), decide("finish", answer="No."))
    graph = team_graph(tmp_path, orch, [specialist])
    inputs = {"request": "Read the trades", "project": str(project)}
    assert run_pipeline(graph, "t", inputs, open_runs_db()).status == "completed"
    assert tool_results(specialist.seen_prompts[-1]) == [
        "Error: permission denied for read on /data/raw/trades.csv"
    ]


def test_the_engineer_cannot_read_or_change_a_private_file(tmp_path, project):
    configured(tmp_path, project)
    link_folder(project / "shortcut", project / "docs" / "statements")
    engineer = scripted(
        tool_call("read_file", file_path="/top.ledger"),
        tool_call("write_file", file_path="/data/raw/new.csv", content="x\n"),
        tool_call("write_file", file_path="/shortcut/new.csv", content="x\n"),
        tool_call("read_file", file_path="/shortcut/summary.txt"),
        tool_call("edit_file", file_path="/README.md", old_string="hunter2", new_string="x"),
        final("Changed the README only."),
    )
    orch = ScriptedOrchestrator(decide("engineer", brief="Change them."))
    graph = team_graph(tmp_path, orch, [engineer])
    inputs = {"request": "Change them", "project": str(project)}
    result = run_pipeline(graph, "t", inputs, open_runs_db())
    assert result.status == "waiting"
    assert result.waiting_for["files"] == ["/README.md"]
    private = "is private in this project; agents may not open it"
    assert tool_results(engineer.seen_prompts[-1])[:4] == [
        "Error: permission denied for read on /top.ledger",
        "Error: permission denied for write on /data/raw/new.csv",
        # Through a link the permission rule sees another name; the real file refuses.
        f"Error: '/docs/statements/new.csv' {private}",
        f"Error: '/docs/statements/summary.txt' {private}",
    ]
    assert not (project / "docs" / "statements" / "new.csv").exists()


def test_a_file_made_private_while_its_batch_waits_is_not_written(tmp_path, project):
    """The list is read again when the batch is applied: approving a batch
    doesn't open a file the user has marked private since."""
    write_config(tmp_path, project, "")
    engineer = scripted(
        tool_call("edit_file", file_path="/README.md", old_string="hunter2", new_string="x"),
        final("Changed the README."),
    )
    orch = ScriptedOrchestrator(decide("engineer", brief="Change it."))
    graph = team_graph(tmp_path, orch, [engineer])
    inputs = {"request": "Change it", "project": str(project)}
    assert run_pipeline(graph, "t", inputs, open_runs_db()).status == "waiting"
    before = (project / "README.md").read_text()
    write_config(tmp_path, project, 'private = ["README.md"]\n')
    result = resume_pipeline("t", {"decision": "approve"}, open_runs_db(), graph=graph)

    assert (result.status, result.failed_node) == ("failed", "apply")
    assert "'/README.md' is private in this project" in (result.error or "")
    assert (project / "README.md").read_text() == before
