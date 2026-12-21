"""The tester's command layer: config, checking values, running, summarizing."""

import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from nexus import commands
from nexus.commands import CommandError, Outcome, Prepared
from nexus.errors import InputError

# A stand-in for a build or test tool. Its first argument picks the behaviour.
FAKE_TOOL = textwrap.dedent(
    """\
    import os, subprocess, sys, time
    mode = sys.argv[1]
    if mode == "ok":
        print("build ok")
    elif mode == "fail":
        for _ in range(2):
            print("Assets/A.cs(3,5): error CS0103: The name 'x' does not exist")
        print("warning CS0168: unused")
        sys.exit(1)
    elif mode == "results":
        open(sys.argv[2], "w").write(sys.argv[3])
        sys.exit(2)
    elif mode == "touch":
        with open("tracked.txt", "a") as f:
            f.write("changed\\n")
    elif mode == "env":
        print("KEY=" + os.environ.get("ANTHROPIC_API_KEY", "<unset>"))
        print("VENV=" + os.environ.get("VIRTUAL_ENV", "<unset>"))
        print("PROMPT=" + os.environ.get("VIRTUAL_ENV_PROMPT", "<unset>"))
        print("PATH=" + ascii(os.environ.get("PATH", "")))
    elif mode == "hang":
        # A grandchild that would write a marker after 2 s, unless it is killed.
        subprocess.Popen([sys.executable, "-c",
            "import time; time.sleep(2); open('marker.txt', 'w').write('alive')"])
        time.sleep(30)
    """
)

NUNIT = """<?xml version="1.0" encoding="utf-8"?>
<test-run total="3" passed="1" failed="2" skipped="0">
  <test-suite>
    <test-case fullname="A.Tests.Passes" result="Passed" />
    <test-case fullname="A.Tests.Breaks" result="Failed">
      <failure><message><![CDATA[Expected 2
  But was 3]]></message></failure>
    </test-case>
    <test-case fullname="A.Tests.Throws" result="Failed">
      <failure><message>NullReferenceException</message></failure>
    </test-case>
  </test-suite>
</test-run>
"""


def toml_str(path) -> str:
    return "'" + str(path) + "'"  # TOML literal string: backslashes stay as they are


def write_config(projects_dir: Path, project: Path, body: str) -> None:
    projects_dir.mkdir(exist_ok=True)
    text = f"path = {toml_str(project.as_posix())}\n\n" + textwrap.dedent(body)
    (projects_dir / "p.toml").write_text(text.replace("PYTHON", toml_str(sys.executable)))


TOOL_CONFIG = """\
    [commands.tool]
    description = "Fake tool."
    run = [PYTHON, "tool.py", "{mode}", ["{extra}"]]
    timeout = 60
    approval = "auto"

    [commands.tool.params]
    mode = { pattern = "ok|fail|results|touch|env|hang", default = "ok" }
    extra = { pattern = "[a-z]+" }
"""


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "tool.py").write_text(FAKE_TOOL)
    return root


@pytest.fixture
def config(tmp_path, project):
    write_config(tmp_path / "projects", project, TOOL_CONFIG)
    return commands.find_config(project, tmp_path / "projects")


def prep(config, project, tmp_path, name="tool", **args) -> Prepared:
    return commands.prepare(config, project, name, args, tmp_path / "logs" / "1-tool")


# --- config ---------------------------------------------------------------------


def test_find_config_matches_the_project_folder(tmp_path, project, config):
    assert config is not None and "tool" in config.commands
    other = tmp_path / "other"
    other.mkdir()
    assert commands.find_config(other, tmp_path / "projects") is None
    if sys.platform == "win32":
        assert commands.find_config(str(project).upper(), tmp_path / "projects") is not None


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ('[commands.x]\ndescription="d"\nrun=["a", "{nope}"]', "not a declared param"),
        ('[commands.x]\ndescription="d"', "exactly one of run or steps"),
        ('[commands.x]\ndescription="d"\nrun=["a"]\ncwd="../up"', "cwd must be inside"),
        ('[commands.x]\ndescription="d"\nrun=["{p}"]\nparams.p={pattern="a"}', "fixed program"),
        ('[commands.x]\ndescription="d"\nrun=["a"]\nparams.p={pattern="a",default="b"}', "default"),
        ('[commands.Bad_Name]\ndescription="d"\nrun=["a"]', "command name"),
        ('[commands.x]\ndescription="d"\nrun=["a"]\nshell=true', "Extra inputs"),
        ('[commands.x]\ndescription="d"\nrun=["a"]\napproval="never"', "approval"),
        ('[commands.x]\ndescription="d"\nrun=["a"]\nparams.p={pattern="("}', "bad pattern"),
        ('verify=["nope"]\n[commands.x]\ndescription="d"\nrun=["a"]', "verify: unknown command"),
        (
            'verify=["x", "x"]\n[commands.x]\ndescription="d"\nrun=["a"]',
            "verify: x is listed twice",
        ),
        (
            'verify=["x"]\n[commands.x]\ndescription="d"\nrun=["a", "{p}"]\nparams.p={pattern="a"}',
            "verify: x needs a value for p",
        ),
    ],
)
def test_bad_configs_are_refused(tmp_path, project, body, error):
    write_config(tmp_path / "projects", project, body)
    with pytest.raises(InputError, match=error):
        commands.find_config(project, tmp_path / "projects")


def test_the_impact_config_is_valid():
    from nexus.run import NEXUS_ROOT

    config = commands.load_config(NEXUS_ROOT / "projects" / "impact.toml")
    assert set(config.commands) == {"compile", "core-tests", "unity-tests"}
    # The check after every batch is Unity itself. `dotnet build` reads project
    # files that only Unity regenerates: it passed without compiling the 55
    # files a batch had added (2026-12-20).
    assert config.verify == ["core-tests"]
    gate = config.commands["core-tests"]
    assert gate.params == {}  # a fixed command: nothing for a model to choose
    assert gate.approval == "auto"
    assert gate.cwd == "Impact"
    [step] = gate.all_steps
    assert step[step.index("-File") + 1] == "Tools/Run-UnityTests.ps1"
    assert step[step.index("-Platform") + 1] == "EditMode"
    # With the results file, a run that wrote no results counts as failed.
    assert step[step.index("-ResultsFile") + 1] == "{results_file}"
    assert step[-1] == "-CoreOnly"
    assert "-Filter" not in step
    assert "by itself after every" in " ".join(gate.description.split())
    # The user's choice (2026-12-19): a reviewed batch is written without asking.
    assert config.changes == "auto"
    tests = config.commands["unity-tests"]
    assert tests.approval == "auto"
    pattern = tests.params["filter"].pattern
    for ok in ["A.B", "Impact.EditModeTests.Core.X;Impact.EditModeTests.Core.Y"]:
        assert re.fullmatch(pattern, ok)
    for bad in ["A;", ";A", "A; B", "A;-quit", "A;;B"]:
        assert not re.fullmatch(pattern, bad)
    # The project's own test gate is its Core category: the script's -CoreOnly
    # switch. A request for it (2026-12-20) got the whole suite instead.
    assert ["{only}"] in tests.all_steps[0]
    only = tests.params["only"]
    assert only.default is None  # left out unless the orchestrator asks for it
    assert re.fullmatch(only.pattern, "-CoreOnly")
    for bad in ["-quit", "-CoreOnly -quit", "CoreOnly", "-coreonly;x", ""]:
        assert not re.fullmatch(only.pattern, bad)


def test_the_portfolio_config_is_valid():
    from nexus.run import NEXUS_ROOT

    config = commands.load_config(NEXUS_ROOT / "projects" / "portfolio.toml")
    assert set(config.commands) == {"typecheck", "frontend-tests", "backend-tests"}
    # The user's choice (2026-12-19): the type check runs without asking, after
    # every approved change too; the test suites still pause for an OK.
    assert config.verify == ["typecheck"]
    # The user's choice (2026-12-19): it holds personal data, so every batch waits.
    assert config.changes == "ask"
    assert {name: spec.approval for name, spec in config.commands.items()} == {
        "typecheck": "auto",
        "frontend-tests": "ask",
        "backend-tests": "ask",
    }
    assert config.commands["typecheck"].all_steps == [["npx", "tsc", "--noEmit"]]
    # The Python the project's packages are installed in, whatever PATH has first.
    assert config.commands["backend-tests"].all_steps[0][:2] == ["py", "-3.12"]
    tests = config.commands["backend-tests"].params["tests"].pattern
    file = config.commands["frontend-tests"].params["file"].pattern
    for ok in [
        "app/tests",
        "app/tests/test_x.py",
        "app/tests/test_x.py::test_a",
        "t.py::C::test_a",
    ]:
        assert re.fullmatch(tests, ok)
    for bad in ["-x", "--collect-only", "a.py -x", "a.py::", "a.py::t::u::v", "a;b", "a b"]:
        assert not re.fullmatch(tests, bad)
    for ok in ["src/app", "src/app/App.test.tsx", "src/my-feature/x.test.ts"]:
        assert re.fullmatch(file, ok)
    for bad in ["--watch", "-u", "src/a b", "src/a;b", "src/a&b"]:
        assert not re.fullmatch(file, bad)


def test_the_los_tres_client_config_is_valid():
    from nexus.run import NEXUS_ROOT

    config = commands.load_config(NEXUS_ROOT / "projects" / "los-tres-client.toml")
    assert config.path == "C:/projects/investments/los-tres/client"
    # The user's choice (2026-12-19): the two checks that need nothing run after
    # every approved change; the test suites pause for an OK.
    assert config.verify == ["typecheck", "lint"]
    # The user's choice (2026-12-19): a public repository, so every batch waits.
    assert config.changes == "ask"
    assert {name: spec.approval for name, spec in config.commands.items()} == {
        "typecheck": "auto",
        "lint": "auto",
        "unit-tests": "ask",
        "integration-tests": "ask",
    }
    # The project's own scripts, so nexus checks what the project's gate checks.
    assert config.commands["typecheck"].all_steps == [["npm", "run", "typecheck"]]
    assert config.commands["lint"].all_steps == [["npm", "run", "lint"]]
    # Data that must stay on this machine, and another tool's run records. Not
    # node_modules: the project's AGENTS.md sends agents to the Next.js docs there.
    assert config.private == ["collected-files", "catalogue-files", "agentic/runs"]
    for name, folder in (("unit-tests", "tests/unit"), ("integration-tests", "tests/integration")):
        spec = config.commands[name]
        assert spec.all_steps[0][:5] == ["npx", "vitest", "run", "--project", name.split("-")[0]]
        pattern = spec.params["file"].pattern
        for ok in [f"{folder}/best-price.test.ts", f"{folder}/feeds", f"{folder}/a_b/c-d.test.ts"]:
            assert re.fullmatch(pattern, ok), ok
        for bad in [
            "--watch",
            "-u",
            "src/server/x.ts",
            f"{folder}/../../x.test.ts",
            f"{folder}/a b",
            f"{folder}/a;b",
            f"{folder}/",
            folder,
        ]:
            assert not re.fullmatch(pattern, bad), bad


def test_verify_is_empty_unless_listed(config):
    assert config.verify == []


def test_a_verify_command_may_have_optional_params(tmp_path, project):
    body = """\
        verify = ["x"]
        [commands.x]
        description = "d"
        run = ["a", "{mode}", ["{extra}"]]
        params.mode = { pattern = "a", default = "a" }
        params.extra = { pattern = "b" }
    """
    write_config(tmp_path / "projects", project, body)
    config = commands.find_config(project, tmp_path / "projects")
    assert config is not None and config.verify == ["x"]


def test_describe_lists_commands_and_params(config):
    text = commands.describe(config)
    assert "- tool: Fake tool." in text
    assert "mode (must match 'ok|fail|results|touch|env|hang', default 'ok')" in text
    assert "can't run anything" in commands.describe(None)


# --- preparing ------------------------------------------------------------------


def test_prepare_fills_defaults_and_drops_unfilled_optional_groups(config, project, tmp_path):
    cmd = prep(config, project, tmp_path)
    assert cmd.steps == [[sys.executable, "tool.py", "ok"]]
    assert cmd.cwd == str(project.resolve())
    assert cmd.log_file.endswith("1-tool.log")
    assert cmd.results_file.endswith("1-tool-results.xml")


def test_prepare_includes_an_optional_group_with_a_value(config, project, tmp_path):
    assert prep(config, project, tmp_path, extra="abc").steps[0][-1] == "abc"


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("tool", {"mode": "ok; del *"}, "doesn't match"),
        ("tool", {"mode": "ok --evil"}, "doesn't match"),
        ("tool", {"extra": "a b"}, "doesn't match"),
        ("tool", {"other": "x"}, "has no param other"),
        ("nope", {}, "unknown command 'nope'; available: tool"),
    ],
)
def test_prepare_refuses_bad_requests(config, project, tmp_path, name, args, error):
    with pytest.raises(CommandError, match=error):
        commands.prepare(config, project, name, args, tmp_path / "1-x")


def test_prepare_needs_values_for_required_params(tmp_path, project):
    body = '[commands.x]\ndescription="d"\nrun=[PYTHON, "{p}"]\nparams.p={pattern="a"}'
    write_config(tmp_path / "projects", project, body)
    config = commands.find_config(project, tmp_path / "projects")
    with pytest.raises(CommandError, match="needs a value for p"):
        commands.prepare(config, project, "x", {}, tmp_path / "1-x")


def test_missing_programs_are_refused(tmp_path, project):
    body = '[commands.missing]\ndescription = "d"\nrun = ["no-such-program-xyz"]'
    write_config(tmp_path / "projects", project, body)
    config = commands.find_config(project, tmp_path / "projects")
    with pytest.raises(CommandError, match="not found"):
        commands.prepare(config, project, "missing", {}, tmp_path / "1-x")


# --- batch files (npm, npx and the like are .cmd files on Windows) ---------------

SHIM_CONFIG = """\
    [commands.shim]
    description = "d"
    run = ["./shim.cmd", "run", "--out={out}", ["{extra}"]]
    approval = "auto"

    [commands.shim.params]
    out = { pattern = ".+", default = "dist" }
    extra = { pattern = ".+" }

    [commands.spaced]
    description = "d"
    run = ["./shim.cmd", "two words"]

    [commands.plain]
    description = "d"
    run = [PYTHON, "tool.py", "{extra}"]
    params.extra = { pattern = ".+" }
"""


@pytest.fixture
def shim_config(tmp_path, project):
    (project / "shim.cmd").write_text("@echo off\necho got %*\n")
    write_config(tmp_path / "projects", project, SHIM_CONFIG)
    return commands.find_config(project, tmp_path / "projects")


@pytest.mark.skipif(sys.platform != "win32", reason="batch files only run on Windows")
def test_a_batch_file_runs_with_plain_arguments(shim_config, project, tmp_path):
    value = r"C:\a_B-1\x.y,z@1+2/3"  # every allowed kind of character
    prepared = commands.prepare(shim_config, project, "shim", {"extra": value}, tmp_path / "1")
    outcome = commands.run_prepared(prepared)
    assert outcome.exit_code == 0
    assert f"got run --out=dist {value}" in Path(prepared.log_file).read_text()


@pytest.mark.parametrize(
    "value", ["a b", "a&calc", "%PATH%", 'a"b', "a^b", "a|b", "(a)", "a;b", "a!b", "a>b", "a<b"]
)
def test_a_batch_file_refuses_an_argument_cmd_would_read_as_a_shell_line(
    shim_config, project, tmp_path, value
):
    with pytest.raises(CommandError) as refused:
        commands.prepare(shim_config, project, "shim", {"extra": value}, tmp_path / "1")
    assert f"argument {value!r} can't be passed to the batch file" in str(refused.value)
    assert "shim.cmd" in str(refused.value)


def test_a_batch_file_refuses_such_an_argument_from_the_config_too(shim_config, project, tmp_path):
    with pytest.raises(CommandError, match="argument 'two words' can't be passed"):
        commands.prepare(shim_config, project, "spaced", {}, tmp_path / "1")


def test_other_programs_take_any_argument(shim_config, project, tmp_path):
    prepared = commands.prepare(shim_config, project, "plain", {"extra": "a b&c"}, tmp_path / "1")
    assert prepared.steps[0][-1] == "a b&c"


def test_no_config_means_no_commands(project, tmp_path):
    with pytest.raises(CommandError, match="no commands are configured"):
        commands.prepare(None, project, "tool", {}, tmp_path / "1-x")


# --- other projects' files ------------------------------------------------------

BAD_COMMAND = '[commands.x]\ndescription="d"\n'  # neither run nor steps

# Files that can't say whose they are: one that isn't TOML, one without a
# path, and four whose path is no folder's name.
OWNERLESS = [
    'path = "unclosed',
    "verify = []\n",
    "path = 3\n",
    'path = ""\n',
    'path = " "\n',
    'path = "a\\u0000b"\n',
]


def write_file(projects_dir: Path, name: str, text: str) -> Path:
    projects_dir.mkdir(exist_ok=True)
    file = projects_dir / name
    file.write_text(text)
    return file


def warnings_of(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "nexus.commands"]


def test_a_mistake_in_another_projects_file_is_skipped_with_a_warning(
    tmp_path, project, config, caplog
):
    """Before, it stopped every project's run: the files were read in name
    order, and the first bad one raised."""
    other = tmp_path / "other"
    other.mkdir()
    text = f"path = {toml_str(other.as_posix())}\n{BAD_COMMAND}"
    file = write_file(tmp_path / "projects", "a-other.toml", text)
    with caplog.at_level(logging.WARNING, logger="nexus.commands"):
        found = commands.find_config(project, tmp_path / "projects")
        again = commands.find_config(project, tmp_path / "projects")
    assert found is not None and "tool" in found.commands
    assert again == found
    (warning,) = warnings_of(caplog)  # once a process, not once a round
    assert str(file) in warning
    assert "exactly one of run or steps" in warning


def test_a_mistake_in_another_projects_file_still_stops_that_project(tmp_path, project, config):
    other = tmp_path / "other"
    other.mkdir()
    text = f"path = {toml_str(other.as_posix())}\n{BAD_COMMAND}"
    write_file(tmp_path / "projects", "a-other.toml", text)
    with pytest.raises(InputError, match="exactly one of run or steps"):
        commands.find_config(other, tmp_path / "projects")


@pytest.mark.parametrize("text", OWNERLESS)
def test_a_file_that_cant_say_whose_it_is_is_skipped_when_another_is_this_projects(
    tmp_path, project, config, caplog, text
):
    file = write_file(tmp_path / "projects", "a-broken.toml", text)
    with caplog.at_level(logging.WARNING, logger="nexus.commands"):
        found = commands.find_config(project, tmp_path / "projects")
        commands.find_config(project, tmp_path / "projects")
    assert found is not None and "tool" in found.commands
    (warning,) = warnings_of(caplog)
    assert str(file) in warning


@pytest.mark.parametrize("text", OWNERLESS)
def test_a_file_that_cant_say_whose_it_is_stops_a_project_no_other_file_is_for(
    tmp_path, project, text
):
    """It may hold this project's commands. Going on without them would skip
    the checks that run after every approved change, and say nothing."""
    other = tmp_path / "other"
    other.mkdir()
    write_file(tmp_path / "projects", "other.toml", f"path = {toml_str(other.as_posix())}\n")
    file = write_file(tmp_path / "projects", "broken.toml", text)
    with pytest.raises(InputError, match="one may hold this project's commands") as raised:
        commands.find_config(project, tmp_path / "projects")
    assert str(file) in str(raised.value)


def test_every_file_that_cant_say_whose_it_is_is_named(tmp_path, project):
    files = [
        write_file(tmp_path / "projects", f"broken{i}.toml", text)
        for i, text in enumerate(OWNERLESS)
    ]
    with pytest.raises(InputError) as raised:
        commands.find_config(project, tmp_path / "projects")
    assert all(str(file) in str(raised.value) for file in files)


# --- running --------------------------------------------------------------------


def test_success_is_logged(config, project, tmp_path):
    cmd = prep(config, project, tmp_path)
    outcome = commands.run_prepared(cmd)
    assert outcome.exit_code == 0
    log = Path(cmd.log_file).read_text()
    assert log.startswith("$ ") and "build ok" in log


def test_failure_report_has_unique_errors_and_the_tail(config, project, tmp_path):
    cmd = prep(config, project, tmp_path, mode="fail")
    outcome = commands.run_prepared(cmd)
    report = commands.summarize(cmd, outcome, [])
    assert "Result: FAILED, exit code 1" in report
    assert "Errors (1 unique):" in report  # printed twice, reported once
    assert "error CS0103" in report
    assert "warning CS0168" in report  # the output tail
    assert "Files git reports as changed by this command: none" in report
    assert f"Full log: {cmd.log_file}" in report


def test_nunit_results_are_summarized(config, project, tmp_path):
    cmd = prep(config, project, tmp_path, mode="results")
    cmd = Prepared(**{**cmd.__dict__, "steps": [[*cmd.steps[0], cmd.results_file, NUNIT]]})
    report = commands.summarize(cmd, commands.run_prepared(cmd), [])
    assert "Tests: 3 run, 1 passed, 2 failed, 0 skipped" in report
    assert "FAILED A.Tests.Breaks: Expected 2 | But was 3" in report
    assert "FAILED A.Tests.Throws: NullReferenceException" in report
    summary = commands.nunit_summary(Path(cmd.results_file))
    assert summary is not None and "Passes" not in summary


def test_a_stale_results_file_is_never_reported(config, project, tmp_path):
    cmd = prep(config, project, tmp_path)
    Path(cmd.results_file).parent.mkdir(parents=True, exist_ok=True)
    Path(cmd.results_file).write_text(NUNIT)  # left over from an earlier run
    report = commands.summarize(cmd, commands.run_prepared(cmd), [])
    assert "Tests:" not in report


def test_timeout_kills_the_whole_process_tree(config, project, tmp_path):
    cmd = prep(config, project, tmp_path, mode="hang")
    # A second, for this test alone: on a busy PC a child Python can take longer
    # than that to start, which made the other tests of the fake tool time out
    # now and then while it was the tool's own limit (seen 2026-12-20).
    cmd = Prepared(**{**cmd.__dict__, "timeout": 1})
    start = time.monotonic()
    outcome = commands.run_prepared(cmd)
    assert outcome.exit_code is None
    assert time.monotonic() - start < 10
    time.sleep(2.5)  # the grandchild would have written its marker by now
    assert not (project / "marker.txt").exists()
    assert "TIMED OUT after 1 s" in commands.summarize(cmd, outcome, [])


def test_ctrl_c_gets_through_at_once_and_stops_the_whole_process_tree(config, project, tmp_path):
    """Ctrl+C used to wait until the command ended by itself, and the command,
    started in its own process group, never got it at all."""
    import _thread
    import threading

    cmd = prep(config, project, tmp_path, mode="hang")
    cmd = Prepared(**{**cmd.__dict__, "timeout": 8})
    ctrl_c = threading.Timer(0.5, _thread.interrupt_main)  # what Ctrl+C does to Python
    start = time.monotonic()
    ctrl_c.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            commands.run_prepared(cmd)
    finally:
        ctrl_c.cancel()
    assert time.monotonic() - start < 4
    time.sleep(2.5)  # the grandchild would have written its marker by now
    assert not (project / "marker.txt").exists()


def test_steps_stop_at_the_first_failure(tmp_path, project):
    body = """\
        [commands.two]
        description = "d"
        steps = [[PYTHON, "tool.py", "fail"], [PYTHON, "tool.py", "touch"]]
    """
    write_config(tmp_path / "projects", project, body)
    config = commands.find_config(project, tmp_path / "projects")
    cmd = commands.prepare(config, project, "two", {}, tmp_path / "1-two")
    outcome = commands.run_prepared(cmd)
    assert (outcome.exit_code, outcome.steps_run) == (1, 1)
    assert not (project / "tracked.txt").exists()
    assert "Steps run: 1 of 2" in commands.summarize(cmd, outcome, [])


def test_commands_never_see_nexus_secrets(config, project, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    cmd = prep(config, project, tmp_path, mode="env")
    commands.run_prepared(cmd)
    assert "KEY=<unset>" in Path(cmd.log_file).read_text()


# --- nexus's own virtual environment stays out of a command ----------------------

BIN = "Scripts" if sys.platform == "win32" else "bin"


@pytest.fixture
def own_venv(tmp_path, monkeypatch):
    """Make this process look as nexus does when started with `uv run` or from
    an activated environment: running in a virtual environment whose programs
    folder is first on PATH and which VIRTUAL_ENV names."""
    venv = tmp_path / "nexus" / ".venv"
    (venv / BIN).mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "python"))
    monkeypatch.setenv("VIRTUAL_ENV", str(venv))
    monkeypatch.setenv("VIRTUAL_ENV_PROMPT", "(nexus) ")
    monkeypatch.setenv("PATH", os.pathsep.join([str(venv / BIN), os.environ["PATH"]]))
    return venv


def put_program(folder: Path, name: str) -> Path:
    """A program that does nothing, found by its bare name when `folder` is on PATH."""
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        file = folder / f"{name}.cmd"
        file.write_text("@echo off\n")
    else:
        file = folder / name
        file.write_text("#!/bin/sh\n")
        file.chmod(0o755)
    return file


def named(tmp_path, project, program: str):
    body = f'[commands.x]\ndescription = "d"\nrun = ["{program}"]'
    write_config(tmp_path / "projects", project, body)
    return commands.find_config(project, tmp_path / "projects")


def test_a_command_runs_outside_nexus_own_environment(config, project, tmp_path, own_venv):
    outside = os.environ["PATH"].split(os.pathsep, 1)[1]  # PATH before nexus's folder led it
    cmd = prep(config, project, tmp_path, mode="env")
    commands.run_prepared(cmd)
    log = Path(cmd.log_file).read_text()
    assert "VENV=<unset>" in log
    assert "PROMPT=<unset>" in log
    assert f"PATH={ascii(outside)}" in log


def test_a_program_is_looked_up_outside_nexus_own_environment(
    tmp_path, project, own_venv, monkeypatch
):
    # The defect of 2026-12-18: `python` in a command was nexus's own interpreter,
    # because its environment's folder came first on PATH.
    put_program(own_venv / BIN, "nexus-test-tool")
    theirs = put_program(tmp_path / "tools", "nexus-test-tool")
    path = [str(own_venv / BIN), str(tmp_path / "tools"), os.environ["PATH"]]
    monkeypatch.setenv("PATH", os.pathsep.join(path))
    config = named(tmp_path, project, "nexus-test-tool")
    cmd = commands.prepare(config, project, "x", {}, tmp_path / "1-x")
    assert os.path.normcase(cmd.steps[0][0]) == os.path.normcase(str(theirs))
    assert commands.run_prepared(cmd).exit_code == 0


def test_a_program_only_nexus_own_environment_has_is_not_found(tmp_path, project, own_venv):
    put_program(own_venv / BIN, "nexus-only-tool")
    config = named(tmp_path, project, "nexus-only-tool")
    with pytest.raises(CommandError, match="program 'nexus-only-tool' not found"):
        commands.prepare(config, project, "x", {}, tmp_path / "1-x")


def test_nexus_own_folder_leaves_the_path_however_it_is_spelled(own_venv, monkeypatch):
    spelled, named_as = str(own_venv / BIN) + os.sep, str(own_venv) + os.sep
    if sys.platform == "win32":  # Windows paths ignore case
        spelled, named_as = spelled.upper(), named_as.swapcase()
    inside = str(own_venv / "Lib" / "tools")
    monkeypatch.setenv("PATH", os.pathsep.join([spelled, "keep-a", "", inside, "keep-b"]))
    monkeypatch.setenv("VIRTUAL_ENV", named_as)
    env = commands.child_env()
    assert env["PATH"] == os.pathsep.join(["keep-a", "", "keep-b"])
    assert "VIRTUAL_ENV" not in env
    assert "VIRTUAL_ENV_PROMPT" not in env


def test_another_virtual_environment_is_left_alone(tmp_path, own_venv, monkeypatch):
    # One the user activated for the project is theirs, and a folder whose name
    # only starts like nexus's is not nexus's.
    other = tmp_path / "nexus" / ".venv-project"
    path = os.pathsep.join([str(other / BIN), "keep"])
    monkeypatch.setenv("PATH", path)
    monkeypatch.setenv("VIRTUAL_ENV", str(other))
    env = commands.child_env()
    assert env["PATH"] == path
    assert env["VIRTUAL_ENV"] == str(other)
    assert env["VIRTUAL_ENV_PROMPT"] == "(nexus) "


def test_without_an_environment_of_its_own_nexus_changes_nothing(own_venv, monkeypatch):
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)  # not in a virtual environment
    env = commands.child_env()
    assert env["PATH"] == os.environ["PATH"]
    assert env["VIRTUAL_ENV"] == str(own_venv)


# --- git check ------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_check_reports_files_a_command_changed(config, project, tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=project, check=True, capture_output=True)

    git("init", "-q")
    (project / "tracked.txt").write_text("v1\n")
    (project / "other.txt").write_text("v1\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    (project / "tracked.txt").write_text("modified before the command\n")

    before = commands.git_snapshot(project)
    commands.run_prepared(prep(config, project, tmp_path, mode="touch"))
    after = commands.git_snapshot(project)
    # tracked.txt was already modified; the command changed it again.
    assert commands.changed_between(before, after) == ["tracked.txt"]


def test_git_check_is_skipped_outside_a_repository(tmp_path):
    folder = tmp_path / "not-a-repo"
    folder.mkdir()
    assert commands.changed_between(commands.git_snapshot(folder), {}) == []


def test_outcome_without_a_log_line_still_summarizes(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("")
    cmd = Prepared("x", [["x"]], str(tmp_path), 5, "ask", str(tmp_path / "r.xml"), str(log))
    assert "Result: succeeded, exit code 0, after 0 s" in commands.summarize(
        cmd, Outcome(0, 0.2, 1), []
    )


def test_output_tail_is_short_on_success_and_long_on_failure(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("\n".join(f"line {i}" for i in range(100)))
    cmd = Prepared("x", [["x"]], str(tmp_path), 5, "ask", str(tmp_path / "r.xml"), str(log))
    ok = commands.summarize(cmd, Outcome(0, 1, 1), [])
    failed = commands.summarize(cmd, Outcome(1, 1, 1), [])
    assert "Last 10 lines of output:" in ok and "line 89" not in ok and "line 90" in ok
    assert "Last 40 lines of output:" in failed and "line 60" in failed


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_check_reads_renames_as_one_entry(project):
    # With -z, a rename is "R  new" followed by the old path as its own field.
    def git(*args):
        subprocess.run(["git", *args], cwd=project, check=True, capture_output=True)

    git("init", "-q")
    (project / "old name.txt").write_text("v1\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    git("mv", "old name.txt", "new name.txt")
    snapshot = commands.git_snapshot(project)
    assert snapshot is not None
    assert list(snapshot) == ["new name.txt"]
    assert snapshot["new name.txt"].startswith("R ")


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_check_reads_a_repository_folder_named_outside_the_windows_code_page(tmp_path):
    """git prints the repository's folder in UTF-8. Read as cp1252 it named a
    folder that doesn't exist, and every file's content counted as missing."""
    repo = tmp_path / "caf\u00e9 \u2014 game"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    (repo / "tracked.txt").write_bytes(b"v1\n")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    (repo / "tracked.txt").write_bytes(b"v2\n")
    digest = hashlib.sha1(b"v2\n").hexdigest()
    assert commands.git_snapshot(repo) == {"tracked.txt": f" M:{digest}"}


def test_a_step_with_no_time_left_never_starts(project, tmp_path):
    with open(tmp_path / "x.log", "wb") as log:
        argv = [sys.executable, "tool.py", "touch"]
        assert commands._run_one(argv, str(project), {}, log, remaining=0) is None
    assert not (project / "tracked.txt").exists()


def test_long_error_and_failure_lists_are_cut(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("\n".join(f"A.cs({i},1): error CS{1000 + i}: e{i}" for i in range(25)))
    cases = "".join(
        f'<test-case fullname="T{i}" result="Failed"><failure><message>m</message></failure>'
        "</test-case>"
        for i in range(23)
    )
    results = tmp_path / "r.xml"
    results.write_text(
        f'<test-run total="23" passed="0" failed="23" skipped="0">{cases}</test-run>'
    )
    cmd = Prepared("x", [["x"]], str(tmp_path), 5, "ask", str(results), str(log))
    report = commands.summarize(cmd, Outcome(1, 1, 1), [])
    assert "Errors (25 unique):" in report and "... and 5 more" in report
    assert "FAILED T19: m" in report and "FAILED T20" not in report
    assert "... and 3 more failures" in report


def results_command(tmp_path, results: str | None) -> Prepared:
    """A command that passes {results_file}; ``results`` is what it left there."""
    log = tmp_path / "x.log"
    log.write_text("done\n")
    file = tmp_path / "r.xml"
    if results is not None:
        file.write_text(results)
    return Prepared("t", [["x", "-r", str(file)]], str(tmp_path), 5, "auto", str(file), str(log))


@pytest.mark.parametrize(
    ("results", "problem"),
    [
        # Unity's launcher returned before Unity had run the tests.
        (None, "no test results were written, so the tests did not run or did not finish"),
        # Unity exits 0 when the filter matches no test.
        ('<test-run total="0" passed="0" failed="0" skipped="0"/>', "no tests ran"),
        ("<test-run", "the test results file could not be read"),
    ],
)
def test_exit_0_without_test_results_is_a_failure(tmp_path, results, problem):
    report = commands.summarize(results_command(tmp_path, results), Outcome(0, 1, 1), [])
    assert f"Result: FAILED, exit code 0, after 1 s: {problem}" in report
    assert "succeeded" not in report


@pytest.mark.parametrize(
    ("results", "problem"),
    [
        (NUNIT, "2 tests failed"),
        ('<test-run total="3" passed="2" failed="1" skipped="0"/>', "1 test failed"),
        # No count on the run: the failed cases themselves are counted.
        (
            '<test-run total="1"><test-case fullname="T" result="Failed"/></test-run>',
            "1 test failed",
        ),
        # NUnit marks the run Failed when something outside a test breaks (a fixture's setup).
        (
            '<test-run total="2" passed="2" failed="0" result="Failed(Child)"/>',
            "the test run's own result is Failed(Child)",
        ),
    ],
)
def test_exit_0_with_failed_tests_is_a_failure(tmp_path, results, problem):
    """A runner or wrapper script can exit 0 after tests failed; the results file decides."""
    cmd = results_command(tmp_path, results)
    report = commands.summarize(cmd, Outcome(0, 1, 1), [])
    assert f"Result: FAILED, exit code 0, after 1 s: {problem}" in report
    assert "succeeded" not in report
    assert not commands.passed(cmd, Outcome(0, 1, 1))


def test_a_results_file_in_another_format_leaves_the_exit_code_to_decide(tmp_path):
    cmd = results_command(tmp_path, '<testsuites failed="0" result="Failed"/>')
    assert commands.results_problem(cmd) is None
    assert commands.passed(cmd, Outcome(0, 1, 1))


def test_a_nonzero_exit_is_reported_as_it_is(tmp_path):
    report = commands.summarize(results_command(tmp_path, NUNIT), Outcome(2, 1, 1), [])
    assert "Result: FAILED, exit code 2, after 1 s\n" in report


def test_exit_0_with_tests_run_succeeds(tmp_path):
    results = '<test-run total="2" passed="2" failed="0" skipped="0" result="Passed"/>'
    cmd = results_command(tmp_path, results)
    report = commands.summarize(cmd, Outcome(0, 1, 1), [])
    assert "Result: succeeded, exit code 0, after 1 s" in report
    assert commands.passed(cmd, Outcome(0, 1, 1))
    assert "Tests: 2 run, 2 passed" in report


def test_unreadable_or_foreign_results_files(tmp_path):
    broken = tmp_path / "broken.xml"
    broken.write_text("<test-run")
    summary = commands.nunit_summary(broken)
    assert summary is not None and summary.startswith("Test results file could not be read")
    other = tmp_path / "junit.xml"
    other.write_text("<testsuites/>")
    assert commands.nunit_summary(other) is None


def test_a_missing_working_folder_is_refused(tmp_path, project):
    write_config(
        tmp_path / "projects", project, '[commands.x]\ndescription="d"\nrun=["a"]\ncwd="gone"'
    )
    config = commands.find_config(project, tmp_path / "projects")
    with pytest.raises(CommandError, match="working folder .* doesn't exist"):
        commands.prepare(config, project, "x", {}, tmp_path / "1-x")


# --- shorter reports ------------------------------------------------------------------
#
# The orchestrator reads every report again on each later round. A real run
# carried eight failed compile reports of about 14,000 characters each, two
# thirds of it a tail that repeated the errors listed above it (2026-12-20).


def logged(tmp_path, name: str, text: str) -> Prepared:
    """A command whose run left ``text`` in its log."""
    log = tmp_path / f"{name}.log"
    log.write_text(text)
    return Prepared("x", [["x"]], str(tmp_path), 5, "ask", str(tmp_path / "r.xml"), str(log))


def error_log(*numbers: int) -> str:
    """Compiler errors, then enough other lines that the tail shows none of them."""
    errors = [f"A.cs({n},1): error CS{1000 + n}: e{n}" for n in numbers]
    return "\n".join([*errors, *(f"line {i}" for i in range(12))])


def without_the_batch(tmp_path, mine: str, theirs: str) -> str:
    """The report of a failed run, set against another run of the command."""
    other = logged(tmp_path, "with", theirs)
    against = commands.OtherRun(other.log_file, "without the batch", "with the batch")
    return commands.summarize(logged(tmp_path, "without", mine), Outcome(1, 1, 1), [], against)


def test_the_tail_is_short_when_the_errors_were_found(tmp_path):
    report = commands.summarize(logged(tmp_path, "x", error_log(1, 2)), Outcome(1, 1, 1), [])
    assert "Errors (2 unique):" in report
    assert "Last 10 lines of output:" in report and "line 1\n" not in report


def test_errors_that_are_the_same_as_in_the_other_run_are_not_listed_again(tmp_path):
    report = without_the_batch(tmp_path, error_log(1, 2), error_log(2, 1, 2))  # any order
    assert (
        "\nErrors (2 unique): the same as with the batch (that run's report lists them).\n"
        in report
    )
    assert "error CS1001" not in report and "Only" not in report


def test_errors_that_differ_from_the_other_run_are_named(tmp_path):
    report = without_the_batch(tmp_path, error_log(1, 2, 3), error_log(2, 3, 4))
    assert (
        "\nErrors (3 unique): 2 of them also with the batch.\n"
        "Only without the batch (1):\n"
        "  A.cs(1,1): error CS1001: e1\n"
        "Only with the batch (1):\n"
        "  A.cs(4,1): error CS1004: e4\n"
    ) in report
    assert "error CS1002" not in report  # in both runs: the other report has it


def test_only_the_side_that_has_errors_of_its_own_is_listed(tmp_path):
    more_here = without_the_batch(tmp_path, error_log(1, 2), error_log(2))
    assert "Errors (2 unique): 1 of them also with the batch.\nOnly without the batch (1):" in (
        more_here
    )
    assert "Only with the batch" not in more_here
    more_there = without_the_batch(tmp_path, error_log(2), error_log(1, 2))
    assert "Errors (1 unique): 1 of them also with the batch.\nOnly with the batch (1):" in (
        more_there
    )
    assert "Only without the batch" not in more_there


def test_nothing_is_compared_when_one_run_printed_no_errors(tmp_path):
    listed = without_the_batch(tmp_path, error_log(1, 2), "the build tool is broken\n")
    assert "Errors (2 unique):\n  A.cs(1,1): error CS1001: e1\n  A.cs(2,1)" in listed
    assert "batch" not in listed
    none = without_the_batch(tmp_path, "the build tool is broken\n", error_log(1, 2))
    assert "Errors" not in none and "batch" not in none


def test_long_lists_of_errors_that_differ_are_cut(tmp_path):
    report = without_the_batch(tmp_path, error_log(*range(25)), error_log(*range(100, 123)))
    assert "Errors (25 unique): 0 of them also with the batch." in report
    here, there = report.split("Only with the batch (23):")
    assert "Only without the batch (25):" in here
    assert "error CS1019" in here and "error CS1020" not in here and "... and 5 more" in here
    assert "error CS1119" in there and "error CS1120" not in there
    assert "... and 3 more" in there


def assembly(name: str, total: int, failed: int = 0, cases: str = "") -> str:
    return (
        f'<test-suite type="Assembly" name="{name}" total="{total}" passed="{total - failed}" '
        f'failed="{failed}" skipped="0">{cases}</test-suite>'
    )


def test_each_test_assembly_is_named_with_its_counts(tmp_path):
    """A real run spent a $0.26 scout round only to confirm which assemblies
    a test command had run."""
    failure = (
        '<test-suite type="TestFixture" name="T" total="2" passed="1" failed="1" skipped="0">'
        '<test-case fullname="B.T" result="Failed"><failure><message>m</message></failure>'
        "</test-case></test-suite>"
    )
    results = tmp_path / "r.xml"
    results.write_text(
        '<test-run total="5" passed="4" failed="1" skipped="0">'
        '<test-suite type="TestSuite" name="Game" total="5" passed="4" failed="1" skipped="0">'
        + assembly("Game.EditModeTests.dll", 3)
        + assembly("Game.Core.Tests.dll", 2, failed=1, cases=failure)
        + "</test-suite></test-run>"
    )
    assert commands.nunit_summary(results) == (
        f"Tests: 5 run, 4 passed, 1 failed, 0 skipped (results file: {results})\n"
        "  Game.EditModeTests.dll: 3 run, 3 passed, 0 failed, 0 skipped\n"
        "  Game.Core.Tests.dll: 2 run, 1 passed, 1 failed, 0 skipped\n"
        "  FAILED B.T: m"
    )


def test_a_long_list_of_assemblies_is_cut(tmp_path):
    results = tmp_path / "r.xml"
    suites = "".join(assembly(f"A{i}.dll", 1) for i in range(23))
    run = '<test-run total="23" passed="23" failed="0" skipped="0">'
    results.write_text(f"{run}{suites}</test-run>")
    summary = commands.nunit_summary(results)
    assert summary is not None
    assert "  A19.dll: 1 run" in summary and "A20.dll" not in summary
    assert summary.endswith("  ... and 3 more assemblies")
