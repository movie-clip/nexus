"""Project commands the tester may run: builds and tests the user listed, nothing else.

Each project's commands live in nexus, not in the project:
``projects/<name>.toml`` holds the project's ``path`` and its ``[commands.<name>]``
tables. ``find_config`` picks the file whose ``path`` is the ``--project`` folder.
A mistake in another project's file is logged and skipped; it stops only that
project's runs.

    [commands.compile]
    description = "What it checks, how long it takes, when to use it."
    run = ["dotnet", "build", "App.sln", ["-p:Filter={filter}"]]
    cwd = "src"          # relative to the project; default "."
    timeout = 600        # seconds for the whole command; default 600
    approval = "ask"     # "ask": the run pauses for the user's OK; "auto": runs at once

    [commands.compile.params]
    filter = { pattern = "[A-Za-z0-9_.]+", description = "..." }

A command is an argument list, never a shell line. ``{param}`` placeholders are
filled from values the orchestrator chose; each value must fully match its
param's ``pattern``, so it can't smuggle in extra arguments or commands. A
batch file (``npm`` and ``npx`` are ``.cmd`` files on Windows) may run, but only
with arguments made of letters, digits and ``_ @ . , : / \\ = + -``. A
nested list is an optional group, left out unless every placeholder in it has
a value. ``{results_file}`` is a path nexus provides outside the project for a
test-results file (NUnit XML is summarized). A command given it must write it:
exit code 0 with no results, or with 0 tests run, is reported as a failure.
Several commands in order, stopping at the first that fails, take ``steps``
instead of ``run``:

    [commands.check]
    description = "Restore, then build."
    steps = [["dotnet", "restore"], ["dotnet", "build", "--no-restore"]]

A project's ``verify = ["compile", ...]`` lists commands that run, in order and
without asking, after every engineer batch written to the project; each must
run without values from a model (every required param has a default).

A project's ``changes`` says whether the user is asked before an engineer
batch is written (``nexus.pipelines.team``):

    changes = "auto"     # "ask" (the default): every batch waits for the user's OK

With "auto", a batch whose review found no problems is written at once, unless
a tool call failed during that review, the batch deletes a file, the project
is not a git repository, or it changes a file
where git could not show the change by itself (the file had uncommitted
changes when the run started, git ignores it, or it is in a repository inside
the project); then the user is asked, and told why.

Commands run with nexus's own secrets (the names in nexus's ``.env`` and any
``ANTHROPIC_*`` variable) removed from their environment, with no input, and
with the whole process tree killed when the time limit is reached. They also
run outside nexus's own virtual environment (see ``child_env``), so a program
named in a command, ``python`` included, is the project's and not nexus's.
The full output goes to a log file under ``runs/logs/``; the tester's report
carries a short summary.

The same file may list the project's private files, which no agent may open:

    private = ["docs/statements", "data/**/*.csv"]

Each is a glob from the project folder (``nexus.project_fs.Private``).
"""

import contextlib
import hashlib
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nexus.errors import InputError
from nexus.project_fs import Private
from nexus.run import NEXUS_ROOT, logs_dir

log = logging.getLogger("nexus.commands")

PROJECTS_DIR = NEXUS_ROOT / "projects"
BUILTINS = frozenset({"results_file"})
PLACEHOLDER = re.compile(r"\{(\w+)\}")
COMMAND_NAME = r"[a-z0-9][a-z0-9-]*"
BATCH_SUFFIXES = (".bat", ".cmd")
BATCH_SAFE = re.compile(r"[A-Za-z0-9_@.,:/\\=+-]+")  # see _check_batch_args
WAIT_SLICE = 0.2  # seconds between looks for Ctrl+C while a command runs

Arg = str | list[str]


class CommandError(ValueError):
    """A command can't be prepared: unknown name, bad value, missing program."""


# --- the config file ----------------------------------------------------------


class ParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str
    default: str | None = None
    description: str = ""

    @model_validator(mode="after")
    def _check(self) -> ParamSpec:
        try:
            compiled = re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"bad pattern {self.pattern!r}: {exc}") from exc
        if self.default is not None and not compiled.fullmatch(self.default):
            raise ValueError(f"default {self.default!r} doesn't match {self.pattern!r}")
        return self


class CommandSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    run: list[Arg] | None = None
    steps: list[list[Arg]] | None = None
    cwd: str = "."
    timeout: int = Field(600, gt=0, le=4 * 3600)
    approval: Literal["ask", "auto"] = "ask"
    params: dict[str, ParamSpec] = {}

    @model_validator(mode="after")
    def _check(self) -> CommandSpec:
        if (self.run is None) == (self.steps is None):
            raise ValueError("give exactly one of run or steps")
        for step in self.all_steps:
            if not step or not isinstance(step[0], str) or PLACEHOLDER.search(step[0]):
                raise ValueError("each step must start with a fixed program name")
            for arg in step:
                for part in [arg] if isinstance(arg, str) else arg:
                    for name in PLACEHOLDER.findall(part):
                        if name not in self.params and name not in BUILTINS:
                            raise ValueError(f"placeholder {{{name}}} is not a declared param")
        rel = PurePosixPath(self.cwd.replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"cwd must be inside the project, got {self.cwd!r}")
        return self

    @property
    def all_steps(self) -> list[list[Arg]]:
        return [self.run] if self.run is not None else list(self.steps or [])

    @property
    def required_params(self) -> list[str]:
        """Params the command can't run without: used outside an optional group, no default."""
        used = {
            n
            for step in self.all_steps
            for a in step
            if isinstance(a, str)
            for n in PLACEHOLDER.findall(a)
        }
        return sorted(n for n in used - BUILTINS if self.params[n].default is None)


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    verify: list[str] = []  # run in order after every engineer batch written to the project
    # "auto": a reviewed batch may be written without asking the user (pipelines.team)
    changes: Literal["ask", "auto"] = "ask"
    private: list[str] = []  # globs for files no agent may open (project_fs.Private)
    commands: dict[str, CommandSpec] = {}

    @model_validator(mode="after")
    def _check(self) -> ProjectConfig:
        Private(tuple(self.private))  # raises ValueError for a pattern it can't use
        for name in self.commands:
            if not re.fullmatch(COMMAND_NAME, name):
                raise ValueError(f"command name {name!r} must match {COMMAND_NAME}")
        for name in self.verify:
            if name not in self.commands:
                raise ValueError(f"verify: unknown command {name!r}")
            if self.verify.count(name) > 1:
                raise ValueError(f"verify: {name} is listed twice")
            missing = self.commands[name].required_params
            if missing:
                raise ValueError(f"verify: {name} needs a value for {', '.join(missing)}")
        return self


def _read_toml(file: Path) -> dict:
    try:
        with open(file, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise InputError(f"{file}: {exc}") from exc


def _checked(file: Path, data: dict) -> ProjectConfig:
    try:
        return ProjectConfig.model_validate(data)
    except ValidationError as exc:
        raise InputError(f"{file}: {exc}") from exc


def load_config(file: Path) -> ProjectConfig:
    return _checked(file, _read_toml(file))


def _folder_of(data: dict) -> str | None:
    """The project folder a config's ``path`` names, as ``find_config`` compares
    it (case-insensitive on Windows); None if it names none."""
    path = data.get("path")
    # A null character is in no folder's name; Python 3.15 resolves such a path
    # instead of refusing it, as it resolves every other string.
    if not isinstance(path, str) or not path.strip() or "\0" in path:
        return None
    return os.path.normcase(Path(path).resolve())


_warned: set[str] = set()


def _warn_once(problem: str) -> None:
    """Log a skipped file's problem once a process: a run looks the config up every round."""
    if problem not in _warned:
        _warned.add(problem)
        log.warning("skipped a file that isn't this project's: %s", problem)


def find_config(project: str | Path, projects_dir: Path = PROJECTS_DIR) -> ProjectConfig | None:
    """The config whose ``path`` is this project folder, or None.

    Only this project's file can stop the run (``InputError``). A mistake in
    another project's file is logged and skipped. A file that can't say whose
    it is (it isn't TOML, or its ``path`` names no folder) is skipped too when
    another file is this project's; when none is, it stops the run, because it
    may hold this project's commands, and going on without them would skip the
    ``verify`` checks without a word.
    """
    target = os.path.normcase(Path(project).resolve())
    found: ProjectConfig | None = None
    ownerless: list[str] = []
    for file in sorted(Path(projects_dir).glob("*.toml")):
        try:
            data = _read_toml(file)
        except InputError as exc:
            ownerless.append(str(exc))
            continue
        folder = _folder_of(data)
        if folder is None:
            ownerless.append(f"{file}: its path names no folder")
        elif folder != target:
            try:
                _checked(file, data)
            except InputError as exc:
                _warn_once(str(exc))
        elif found is None:  # the first of two files for one project, as before
            found = _checked(file, data)
    if found is None and ownerless:
        problems = "\n".join(ownerless)
        raise InputError(
            f"no file in {projects_dir} names this project, and nexus can't tell whose "
            "these are, so one may hold this project's commands. Fix each, or move it "
            f"out of that folder:\n{problems}"
        )
    for problem in ownerless:
        _warn_once(problem)
    return found


def private_of(project: str | Path, projects_dir: Path = PROJECTS_DIR) -> Private:
    """What no agent may open in this project: secrets files, and what its
    config lists as ``private``. Read anew at each use, like the commands."""
    config = find_config(project, projects_dir)
    return Private(tuple(config.private)) if config else Private()


def describe(config: ProjectConfig | None) -> str:
    """The command list as the orchestrator sees it."""
    if config is None or not config.commands:
        return "No commands are configured for this project, so the tester can't run anything."
    lines = []
    if config.verify:
        lines.append(f"Run automatically after each applied change: {', '.join(config.verify)}")
    for name, spec in config.commands.items():
        lines.append(f"- {name}: {spec.description}")
        for pname, p in spec.params.items():
            default = f", default {p.default!r}" if p.default is not None else ""
            lines.append(f"    {pname} (must match {p.pattern!r}{default}): {p.description}")
    return "\n".join(lines)


# --- preparing a run ------------------------------------------------------------


@dataclass(frozen=True)
class Prepared:
    """A command ready to run: every value filled in and checked."""

    name: str
    steps: list[list[str]]
    cwd: str
    timeout: int
    approval: str
    results_file: str
    log_file: str

    def display(self) -> str:
        return "\n".join(_join(step) for step in self.steps)


def prepare(
    config: ProjectConfig | None,
    project: str | Path,
    name: str,
    args: dict[str, str],
    log_stem: Path,
) -> Prepared:
    if config is None or not config.commands:
        raise CommandError("no commands are configured for this project")
    spec = config.commands.get(name)
    if spec is None:
        raise CommandError(f"unknown command {name!r}; available: {', '.join(config.commands)}")
    unknown = sorted(set(args) - set(spec.params))
    if unknown:
        raise CommandError(f"{name} has no param {', '.join(unknown)}")
    values = {k: p.default for k, p in spec.params.items() if p.default is not None}
    for key, value in args.items():
        if not re.fullmatch(spec.params[key].pattern, value):
            raise CommandError(
                f"value {value!r} for {key} doesn't match {spec.params[key].pattern!r}"
            )
        values[key] = value
    values["results_file"] = str(log_stem.with_name(log_stem.name + "-results.xml"))

    cwd = (Path(project).resolve() / spec.cwd).resolve()
    if not cwd.is_dir():
        raise CommandError(f"working folder {cwd} doesn't exist")
    steps: list[list[str]] = []
    for step in spec.all_steps:
        argv: list[str] = []
        for arg in step:
            if isinstance(arg, list):  # optional group
                if all(n in values for part in arg for n in PLACEHOLDER.findall(part)):
                    argv.extend(_fill(part, values) for part in arg)
            else:
                missing = [n for n in PLACEHOLDER.findall(arg) if n not in values]
                if missing:
                    raise CommandError(f"{name} needs a value for {', '.join(missing)}")
                argv.append(_fill(arg, values))
        argv[0] = _program(argv[0], cwd)
        if Path(argv[0]).suffix.lower() in BATCH_SUFFIXES:
            _check_batch_args(argv)
        steps.append(argv)
    return Prepared(
        name=name,
        steps=steps,
        cwd=str(cwd),
        timeout=spec.timeout,
        approval=spec.approval,
        results_file=values["results_file"],
        log_file=str(log_stem.with_name(log_stem.name + ".log")),
    )


def log_stem(thread_id: str, n: int, name: str) -> Path:
    """runs/logs/<thread>/<n>-<command>; next to the runs database."""
    return logs_dir(thread_id) / f"{n}-{name}"


def _fill(arg: str, values: dict[str, str]) -> str:
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], arg)


def _program(program: str, cwd: Path) -> str:
    """The full path of the program, looked up on the PATH the command will get."""
    if "/" in program or "\\" in program:
        found = str((cwd / program).resolve()) if (cwd / program).is_file() else None
    else:
        found = shutil.which(program, path=child_env().get("PATH"))
    if found is None:
        raise CommandError(f"program {program!r} not found")
    return found


def _check_batch_args(argv: list[str]) -> None:
    """Refuse a batch file any argument cmd.exe could read as more than a word.

    Windows runs .bat/.cmd files (npm, npx and other shims are such files)
    through cmd.exe, which re-parses the arguments as a shell line; that would
    undo the protection of passing a list. So every argument, whether the
    config wrote it or a model chose its value, may hold only characters that
    mean nothing to cmd.exe.
    """
    for arg in argv[1:]:
        if not BATCH_SAFE.fullmatch(arg):
            raise CommandError(
                f"argument {arg!r} can't be passed to the batch file {argv[0]}: only letters, "
                "digits and _ @ . , : / \\ = + - are allowed (no spaces)"
            )


def _join(argv: list[str]) -> str:
    return subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv)


# --- running -------------------------------------------------------------------


@dataclass
class Outcome:
    exit_code: int | None  # None when it timed out
    seconds: float
    steps_run: int


def run_prepared(cmd: Prepared) -> Outcome:
    log_path = Path(cmd.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    Path(cmd.results_file).unlink(missing_ok=True)  # never summarize a stale file
    env = child_env()
    start = time.monotonic()
    exit_code: int | None = 0
    steps_run = 0
    with open(log_path, "wb") as log:
        for argv in cmd.steps:
            log.write(f"$ {_join(argv)}\n".encode())
            log.flush()
            steps_run += 1
            exit_code = _run_one(argv, cmd.cwd, env, log, cmd.timeout - (time.monotonic() - start))
            if exit_code != 0:
                break
    return Outcome(exit_code, time.monotonic() - start, steps_run)


def _run_one(argv: list[str], cwd: str, env: dict, log, remaining: float) -> int | None:
    if remaining <= 0:
        return None
    windows = sys.platform == "win32"
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0,
        start_new_session=not windows,
    )
    # Wait in short slices: on Windows one long wait holds Ctrl+C back until the
    # command ends. And the command, in its own process group, never gets the
    # Ctrl+C itself, so whatever ends the wait early stops its whole tree.
    deadline = time.monotonic() + remaining
    try:
        while (left := deadline - time.monotonic()) > 0:
            try:
                return proc.wait(timeout=min(left, WAIT_SLICE))
            except subprocess.TimeoutExpired:
                continue
    except BaseException:  # Ctrl+C included
        _kill_tree(proc)
        raise
    _kill_tree(proc)  # out of time
    return None


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop the command and everything it started. Safe if it has already ended."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        import signal

        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def child_env() -> dict[str, str]:
    """This process's environment as a command gets it: without nexus's own
    secrets and without nexus's own virtual environment.

    nexus runs in a virtual environment (``uv run``, or an activated one), which
    puts that environment's programs first on PATH and names it in VIRTUAL_ENV.
    A command that inherited both would get nexus's ``python``, which has none
    of the project's packages. So the command gets what ``deactivate`` would
    leave: PATH without the folders of nexus's environment, and no VIRTUAL_ENV
    or VIRTUAL_ENV_PROMPT. Another environment, one the user activated for the
    project, is left as it is.
    """
    secret = {name.upper() for name in dotenv_values(NEXUS_ROOT / ".env")}
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in secret and not k.upper().startswith("ANTHROPIC_")
    }
    if sys.prefix == sys.base_prefix:  # nexus isn't running in a virtual environment
        return env
    if "PATH" in env:
        kept = [e for e in env["PATH"].split(os.pathsep) if not _inside(e, sys.prefix)]
        env["PATH"] = os.pathsep.join(kept)
    if _inside(env.get("VIRTUAL_ENV", ""), sys.prefix):
        del env["VIRTUAL_ENV"]
        env.pop("VIRTUAL_ENV_PROMPT", None)
    return env


def _inside(path: str, folder: str) -> bool:
    """Whether ``path`` is ``folder`` or under it, however either is spelled."""
    if not path:  # an empty PATH entry is not a folder of ours
        return False
    path, folder = (os.path.normcase(os.path.realpath(p)) for p in (path, folder))
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


# --- did the command change the project? --------------------------------------


def git_snapshot(project: str | Path) -> dict[str, str] | None:
    """Each changed or untracked file git reports, with a hash of its content.

    None when the project isn't a git repository (or git isn't installed).
    Comparing a snapshot from before and after a command shows which files it
    changed, even ones that were already modified before it ran.
    """
    git = shutil.which("git")
    if git is None:
        return None
    result = subprocess.run(
        [git, "status", "--porcelain=v1", "-z", "-uall"],
        cwd=project,
        capture_output=True,
        stdin=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        return None
    root = Path(project).resolve()
    top = subprocess.run([git, "rev-parse", "--show-toplevel"], cwd=project, capture_output=True)
    if top.returncode == 0:
        # git prints paths in UTF-8, whatever the Windows code page is.
        root = Path(top.stdout.decode("utf-8", "replace").strip()).resolve()
    snapshot = {}
    entries = result.stdout.decode("utf-8", "replace").split("\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if status[0] in "RC":
            i += 1  # the original path of a rename/copy follows
        file = root / path
        digest = hashlib.sha1(file.read_bytes()).hexdigest() if file.is_file() else "missing"
        snapshot[path] = f"{status}:{digest}"
    return snapshot


def changed_between(before: dict[str, str] | None, after: dict[str, str] | None) -> list[str]:
    if before is None or after is None:
        return []
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def git_revision(folder: str | Path) -> tuple[str | None, bool]:
    """The commit a folder's git repository is at, and whether git reports
    changes there (modified, staged or untracked files).

    The commit is None when the folder isn't in a git repository, git isn't
    installed, or the repository has no commit yet. Reads only: git is asked
    not to refresh the repository's index while it looks.
    """
    git = shutil.which("git")
    if git is None:
        return None, False

    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [git, "--no-optional-locks", *args],
            cwd=folder,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )

    status = run("status", "--porcelain=v1")
    if status.returncode != 0:
        return None, False
    head = run("rev-parse", "--verify", "--quiet", "HEAD")
    commit = head.stdout.decode("ascii", "replace").strip() if head.returncode == 0 else ""
    return commit or None, bool(status.stdout.strip())


def uncommitted_files(folder: str | Path) -> list[str] | None:
    """The files under a folder that git reports as holding changes that were
    not committed: changed, staged, deleted, new to git, or renamed (then
    under both names). Paths from the folder, with forward slashes, sorted.

    Files elsewhere in the repository are left out, and so are files git
    ignores. None when git can't say: the folder isn't in a git repository,
    git isn't installed, or the command failed. That is not an empty list,
    which says no file holds such changes. Reads only, as ``git_revision``.
    """
    git = shutil.which("git")
    if git is None:
        return None

    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [git, "--no-optional-locks", *args],
            cwd=folder,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )

    # -z: paths as they are, unquoted; -uall: each new file, not just its folder.
    status = run("status", "--porcelain=v1", "-z", "-uall")
    # The folder's place in its repository: "" at the top, else "game/src/".
    prefix = run("rev-parse", "--show-prefix")
    if status.returncode != 0 or prefix.returncode != 0:
        return None
    under = prefix.stdout.decode("utf-8", "replace").rstrip("\r\n")
    entries = status.stdout.decode("utf-8", "replace").split("\0")
    files: set[str] = set()
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        paths = [entry[3:]]
        if entry[0] in "RC":
            paths.append(entries[i])  # the name it was renamed or copied from
            i += 1
        # Git names files from the top of the repository. Compared as the file
        # system does: the folder may be given in another case than git has it.
        files.update(
            path[len(under) :]
            for path in paths
            if os.path.normcase(path).startswith(os.path.normcase(under))
        )
    return sorted(files)


IGNORED_BY_GIT = "ignored by git"
IN_ANOTHER_REPOSITORY = "inside another git repository"


def unseen_by_git(folder: str | Path, paths: list[str]) -> dict[str, str] | None:
    """Of these files under a folder (paths from it, with forward slashes),
    the ones a change to which the folder's git repository would not show,
    each with why.

    A file is ``IN_ANOTHER_REPOSITORY`` when a folder between it and
    ``folder`` is a repository of its own or a submodule (it holds a
    ``.git``): the outer repository then shows that folder at most, never
    what changed in the file. A file is ``IGNORED_BY_GIT`` when git's ignore
    rules match it and git doesn't track it; it need not exist yet.

    None when git can't be asked: it isn't installed, the folder isn't in a
    repository, or git refused a path. Reads only.
    """
    git = shutil.which("git")
    if git is None:
        return None
    unseen = {}
    for path in paths:
        parts = PurePosixPath(path).parts
        if any((Path(folder, *parts[:i]) / ".git").exists() for i in range(1, len(parts))):
            unseen[path] = IN_ANOTHER_REPOSITORY
    # Git refuses to judge a path inside a submodule, so those are left out.
    rest = [path for path in paths if path not in unseen]
    # -z: paths as they are, in and out, each ended by a NUL.
    asked = subprocess.run(
        [git, "--no-optional-locks", "check-ignore", "-z", "--stdin"],
        cwd=folder,
        input="".join(f"{path}\0" for path in rest).encode(),
        capture_output=True,
    )
    if asked.returncode not in (0, 1):  # 0: some are ignored; 1: none is
        return None
    for path in asked.stdout.decode("utf-8", "replace").split("\0"):
        if path:
            unseen[path] = IGNORED_BY_GIT
    return {path: unseen[path] for path in paths if path in unseen}


# --- the tester's report ---------------------------------------------------------

# MSBuild/C# style, as dotnet and Unity print it: "file(1,2): error CS0103: ..."
ERROR_LINE = re.compile(r"\berror [A-Z]+\d+\s*:")
# The output tail: enough to diagnose a failure that named no error; only the
# closing lines on success, and when the errors are listed above it: there the
# long tail repeated them (two thirds of a real report, 2026-12-20).
MAX_ERRORS, MAX_FAILURES, MAX_ASSEMBLIES, TAIL_LINES, TAIL_LINES_SHORT, MAX_LINE = (
    20,
    20,
    20,
    40,
    10,
    400,
)


@dataclass(frozen=True)
class OtherRun:
    """Another run of the same command, to set a run's error lines against:
    its log, and what tells the two runs apart (``this`` run is "without the
    batch", the ``other`` one "with the batch")."""

    log_file: str
    this: str
    other: str


def summarize(
    cmd: Prepared, outcome: Outcome, changed: list[str], against: OtherRun | None = None
) -> str:
    """The report of a command that ran. With ``against``, errors that both
    runs printed are counted, not listed again: only those that differ are."""
    lines = _log_lines(cmd.log_file)
    out = [f"Command: {cmd.name}", f"Ran in: {cmd.cwd}", cmd.display()]
    problem = results_problem(cmd) if outcome.exit_code == 0 else None
    ok = passed(cmd, outcome)
    if outcome.exit_code is None:
        out.append(f"Result: TIMED OUT after {cmd.timeout} s (process tree killed)")
    else:
        verdict = "succeeded" if ok else "FAILED"
        result = f"Result: {verdict}, exit code {outcome.exit_code}, after {outcome.seconds:.0f} s"
        out.append(f"{result}: {problem}" if problem else result)
    if len(cmd.steps) > 1:
        out.append(f"Steps run: {outcome.steps_run} of {len(cmd.steps)}")

    errors = _error_lines(lines)
    theirs = _error_lines(_log_lines(against.log_file)) if against else []
    if errors and against and theirs:
        out.extend(_compared(errors, theirs, against))
    elif errors:
        out.append(f"\nErrors ({len(errors)} unique):")
        out.extend(_listed(errors))

    tests = nunit_summary(Path(cmd.results_file))
    if tests:
        out.append(f"\n{tests}")

    out.append(
        "\nFiles git reports as changed by this command: "
        + (", ".join(changed) if changed else "none")
    )
    tail = lines[-(TAIL_LINES_SHORT if ok or errors else TAIL_LINES) :]
    out.append(f"\nLast {len(tail)} lines of output:")
    out.extend(_cut(line) for line in tail)
    out.append(f"\nFull log: {cmd.log_file}")
    return "\n".join(out)


def _log_lines(log_file: str) -> list[str]:
    return Path(log_file).read_bytes().decode("utf-8", "replace").splitlines()


def _error_lines(lines: list[str]) -> list[str]:
    """The compiler's error lines, each once, in the order printed."""
    return list(dict.fromkeys(line.strip() for line in lines if ERROR_LINE.search(line)))


def _listed(errors: list[str]) -> list[str]:
    out = [f"  {_cut(e)}" for e in errors[:MAX_ERRORS]]
    if len(errors) > MAX_ERRORS:
        out.append(f"  ... and {len(errors) - MAX_ERRORS} more")
    return out


def _compared(errors: list[str], theirs: list[str], against: OtherRun) -> list[str]:
    """This run's error lines set against another run's. Whole lines are
    compared: an error whose line number moved shows on both sides."""
    here = [e for e in errors if e not in theirs]
    there = [e for e in theirs if e not in errors]
    head = f"\nErrors ({len(errors)} unique):"
    if not here and not there:
        return [f"{head} the same as {against.other} (that run's report lists them)."]
    out = [f"{head} {len(errors) - len(here)} of them also {against.other}."]
    if here:
        out.append(f"Only {against.this} ({len(here)}):")
        out.extend(_listed(here))
    if there:
        out.append(f"Only {against.other} ({len(there)}):")
        out.extend(_listed(there))
    return out


def passed(cmd: Prepared, outcome: Outcome) -> bool:
    return outcome.exit_code == 0 and results_problem(cmd) is None


def results_problem(cmd: Prepared) -> str | None:
    """Why a command that exited 0 still didn't show its tests passed, or None.

    Only for commands given ``{results_file}``: the file decides, not the exit
    code alone.

    * A test run that finishes writes it, so a missing, unreadable or empty
      one means the tests never really ran (e.g. a launcher returned before
      the test runner did, or the filter matched nothing; Unity exits 0 for
      both).
    * A file that lists failed tests means they failed, whatever the exit
      code says (a wrapper script can lose the runner's code).
    """
    if not any(cmd.results_file in arg for step in cmd.steps for arg in step):
        return None
    file = Path(cmd.results_file)
    if not file.is_file():
        return "no test results were written, so the tests did not run or did not finish"
    try:
        root = ET.parse(file).getroot()
    except ET.ParseError:
        return "the test results file could not be read"
    if root.tag != "test-run":
        return None
    if root.get("total") == "0":
        return "no tests ran; does the filter match any test?"
    counted = root.get("failed", "")
    cases = sum(1 for case in root.iter("test-case") if case.get("result") == "Failed")
    failed = max(int(counted) if counted.isdigit() else 0, cases)
    if failed:
        return "1 test failed" if failed == 1 else f"{failed} tests failed"
    result = root.get("result", "")
    if result.startswith("Failed"):
        return f"the test run's own result is {result}"
    return None


def nunit_summary(file: Path) -> str | None:
    """Counts and failures from an NUnit 3 results file (Unity, dotnet test)."""
    if not file.is_file():
        return None
    try:
        root = ET.parse(file).getroot()
    except ET.ParseError as exc:
        return f"Test results file could not be read: {exc}"
    if root.tag != "test-run":
        return None
    a = root.attrib
    head = (
        f"Tests: {a.get('total', '?')} run, {a.get('passed', '?')} passed, "
        f"{a.get('failed', '?')} failed, {a.get('skipped', '?')} skipped"
        f" (results file: {file})"
    )
    failed = [c for c in root.iter("test-case") if c.get("result") == "Failed"]
    out = [head]
    # Which assemblies ran is not in the totals, and a test command can run
    # fewer than it seems to (one filter, one platform).
    assemblies = [s for s in root.iter("test-suite") if s.get("type") == "Assembly"]
    for suite in assemblies[:MAX_ASSEMBLIES]:
        s = suite.attrib
        out.append(
            f"  {s.get('name', '?')}: {s.get('total', '?')} run, {s.get('passed', '?')} passed, "
            f"{s.get('failed', '?')} failed, {s.get('skipped', '?')} skipped"
        )
    if len(assemblies) > MAX_ASSEMBLIES:
        out.append(f"  ... and {len(assemblies) - MAX_ASSEMBLIES} more assemblies")
    for case in failed[:MAX_FAILURES]:
        message = (case.findtext("failure/message") or "").strip().splitlines()
        first = " | ".join(line.strip() for line in message[:5])
        out.append(f"  FAILED {case.get('fullname')}: {_cut(first)}")
    if len(failed) > MAX_FAILURES:
        out.append(f"  ... and {len(failed) - MAX_FAILURES} more failures")
    return "\n".join(out)


def _cut(line: str) -> str:
    return line if len(line) <= MAX_LINE else line[:MAX_LINE] + " ..."
