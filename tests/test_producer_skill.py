"""The producer skill for Claude Code (``.claude/skills/nexus-request``) and the
permission rules beside it.

The skill is a set of instructions for a Claude Code session, so what that
session then does can't be tested here. What is pinned: the header Claude Code
reads, that every nexus command, flag, exit code and constant the skill names
is real, the rules that keep the producer out of nexus's own job, and the
rules that make Claude Code ask before any nexus command."""

import json
import re
import subprocess
import typing

import pytest

from nexus import __main__ as nexus_cli
from nexus import commands, run
from nexus import resume as resume_cli
from nexus.pipelines import team
from tests.conftest import ROOT
from tests.test_revision import needs_git

SKILL = ROOT / ".claude" / "skills" / "nexus-request" / "SKILL.md"
SETTINGS = ROOT / ".claude" / "settings.json"
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z-]*")


def settings() -> dict:
    return json.loads(SETTINGS.read_text(encoding="utf-8"))


def skill() -> tuple[dict[str, str], str]:
    """The header's fields and the body."""
    text = SKILL.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    header, body = text[4:].split("\n---\n", 1)
    return dict(line.split(": ", 1) for line in header.splitlines()), body


def help_of(cli, capsys) -> str:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    return capsys.readouterr().out


def test_the_header_is_what_claude_code_reads():
    fields, _ = skill()
    assert set(fields) == {"name", "description", "argument-hint", "disable-model-invocation"}
    assert fields["name"] == SKILL.parent.name == "nexus-request"
    # Claude Code cuts a description off at 1,536 characters in its skill list.
    assert 0 < len(fields["description"]) <= 1536
    assert fields["argument-hint"].startswith("[") and fields["argument-hint"].endswith("]")


def test_only_the_user_can_start_it():
    """A run costs money, so the session must not start the skill on its own."""
    fields, _ = skill()
    assert fields["disable-model-invocation"] == "true"


def test_the_body_takes_the_users_text_and_stays_short():
    _, body = skill()
    assert body.count("$ARGUMENTS") == 1
    assert len(body.splitlines()) < 500  # Claude Code's guidance for a SKILL.md


def test_every_flag_it_names_is_a_real_one(capsys):
    _, body = skill()
    helps = {"nexus": help_of(nexus_cli, capsys), "nexus.resume": help_of(resume_cli, capsys)}
    named: dict[str, set[str]] = {"nexus": set(), "nexus.resume": set()}
    for line in body.splitlines():
        if "-m nexus.resume" in line:
            named["nexus.resume"] |= set(FLAG.findall(line))
        elif re.search(r"-m nexus(?![\w.])", line):
            named["nexus"] |= set(FLAG.findall(line))
    assert named["nexus"] >= {"--project", "--thread", "--budget", "--max-rounds"}
    assert named["nexus.resume"] == {"--thread", "--decision", "--note", "--message", "--show"}
    for command, flags in named.items():
        known = set(FLAG.findall(helps[command]))
        assert flags <= known, (command, flags - known)


def test_every_exit_code_is_explained_as_the_code_means_it():
    _, body = skill()
    meaning = {
        run.EXIT_OK: "finished",
        run.EXIT_RUN_ERRORS: "errors",
        2: "refused",  # argparse's code for bad arguments
        run.EXIT_FAILED: "failed",
        run.EXIT_WAITING: "waiting",
    }
    lines = [line for line in body.splitlines() if line.startswith("- exit ")]
    assert len(lines) == len(meaning)
    for code, word in meaning.items():
        (line,) = [line for line in lines if line.startswith(f"- exit {code}: ")]
        assert word in line


def test_the_limits_come_from_the_code_not_from_memory():
    _, body = skill()
    names = set(re.findall(r"`([A-Z][A-Z_]+)`", body))
    assert names == {
        "DEFAULT_MAX_ROUNDS",
        "MAX_ROUNDS_LIMIT",
        "DEFAULT_BUDGET_USD",
        "BUDGET_LIMIT_USD",
    }
    assert all(hasattr(team, name) for name in names)
    assert "src/nexus/pipelines/team.py" in body
    assert (ROOT / "src/nexus/pipelines/team.py").is_file()


RULES = [
    "- Never change a file of the target project yourself.",
    "- Never start or continue a run without the user's go for that exact command.",
    "- Never send an approve decision unless the user approved that batch or command",
    "- Never commit, push or open a pull request unless the user asks for it this time.",
    "- Never print a secret,",
    "- Never put the project's name, its code or text from its files into a web search",
    "- Never change nexus itself",
    "- Never use a skill or an agent that comes from a plugin.",
]


def test_the_rules_that_keep_the_producer_out_of_nexuss_job_are_there():
    _, body = skill()
    section = body.split("## Rules that always hold\n", 1)[1].split("\n## ", 1)[0]
    rules = [line for line in section.splitlines() if line.startswith("- ")]
    assert len(rules) == len(RULES)
    for rule, start in zip(rules, RULES, strict=True):
        assert rule.startswith(start)


def section(body: str, title: str) -> str:
    return body.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_what_the_first_real_run_showed_is_in_the_skill():
    """The trial run of 2026-12-19 (thread impact-editmode-tests-1219): the
    producer printed a program's command line, which held a token; it checked
    again, unasked, that the user had done their part before it started the
    run; and it closed a gap nexus left by opening a results file under
    runs/logs, which nexus's agents can't reach."""
    _, body = skill()
    (secrets,) = [
        line for line in section(body, "Rules that always hold").splitlines() if "secret" in line
    ]
    assert "by name and id only" in secrets and "command line" in secrets
    assert "Check again" in section(body, "6. Run it").splitlines()[1]
    (check,) = [
        line
        for line in section(body, "7. After the run").splitlines()
        if line.startswith("- **Check the result yourself.**")
    ]
    assert "`runs/logs/`" in check


def test_verdicts_go_to_a_file_git_ignores():
    _, body = skill()
    named = re.findall(r"`([^`]*verdicts\.jsonl)`", body)
    assert len(named) == 2 and set(named) == {"runs/verdicts.jsonl"}  # read in step 5, written in 7
    assert "runs/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_claude_code_asks_before_any_nexus_command():
    """Ask rules only restrict, and an ask rule wins over an allow rule (Claude
    Code's permissions docs). Both shells are listed: the docs don't say a Bash
    rule covers the PowerShell tool. No allow rule: this file grants nothing."""
    permissions = settings()["permissions"]
    assert set(permissions) == {"ask"}
    assert sorted(permissions["ask"]) == [
        "Bash(* -m nexus *)",
        "Bash(* -m nexus.resume *)",
        "PowerShell(* -m nexus *)",
        "PowerShell(* -m nexus.resume *)",
    ]


# --- the producer stays inside this project ---------------------------------------


def test_the_settings_file_does_nothing_but_ask_and_keep_one_plugin_out():
    """The file is read by every Claude Code session started in this folder. It
    must grant nothing and run nothing: no allow rule, no hook, no environment,
    no plugin switched on."""
    assert set(settings()) == {"permissions", "enabledPlugins"}
    assert settings()["enabledPlugins"] == {"agentic-core@agentic": False}


def test_the_users_other_agent_network_is_switched_off_here():
    """`agentic-core` is the user's own agent network for other projects, with
    agents named producer, scout and reviewer too. A project's settings rank
    above the user's (Claude Code's settings docs), so it stays off in this
    folder even if the user switches it on for themselves."""
    assert settings()["enabledPlugins"]["agentic-core@agentic"] is False
    assert not any(settings()["enabledPlugins"].values())


@needs_git
def test_the_skill_and_the_settings_are_the_only_claude_code_files_nexus_ships():
    """Nothing here reaches outside this repository: no hook, command, agent or
    second skill that a session would pick up."""
    listed = subprocess.run(
        ["git", "ls-files", ".claude"], cwd=ROOT, capture_output=True, check=True
    )
    assert listed.stdout.decode().split() == [
        ".claude/settings.json",
        ".claude/skills/nexus-request/SKILL.md",
    ]


# --- the skill describes nexus as it is now ----------------------------------------


def source(module: str) -> str:
    return (ROOT / "src" / "nexus" / module).read_text(encoding="utf-8")


def test_a_batch_written_without_asking_is_shown_to_the_user_afterwards():
    """On a project set to `changes = "auto"` no pause may come, so the producer
    has nothing to pass on; what it owes the user is the diff, after the run."""
    _, body = skill()
    assert typing.get_args(commands.ProjectConfig.model_fields["changes"].annotation) == (
        "ask",
        "auto",
    )
    assert '`changes = "auto"`' in section(body, "1. Find the project")
    printed = "Written without asking"
    assert printed in source("__main__.py")
    (after,) = [
        line
        for line in section(body, "7. After the run").splitlines()
        if line.startswith("- **Show what was written without asking.**")
    ]
    assert f'"{printed}"' in after and "`git diff`" in after and "in full" in after
    assert "no pause" in section(body, "6. Run it")


def test_the_reason_a_batch_still_asked_is_passed_on():
    _, body = skill()
    printed = "Asked although the project sets"
    assert printed in source("__main__.py")
    assert f'"{printed}' in section(body, "6. Run it")


def test_a_question_from_nexus_is_one_of_the_pauses():
    """Since 2026-12-19 a run can wait for an answer in words, which only
    `--message` gives; `--decision` is refused for it."""
    _, body = skill()
    (waiting,) = [
        line for line in section(body, "6. Run it").splitlines() if line.startswith("- exit 4: ")
    ]
    assert "a question" in waiting and "three" in waiting
    assert "Answer: " in source("__main__.py")  # how nexus prints the way to reply
    assert "--message '<the answer>'" in section(body, "6. Run it")


def test_the_run_log_is_where_the_producer_reads_a_runs_lines():
    _, body = skill()
    assert run.run_log_path("some-thread").as_posix().endswith("logs/some-thread/run.log")
    assert "`runs/logs/<thread>/run.log`" in section(body, "6. Run it")
    assert "`runs/logs/<thread>/run.log`" in section(body, "7. After the run")
    (failed,) = [
        line for line in section(body, "6. Run it").splitlines() if line.startswith("- exit 3: ")
    ]
    assert "log file" in failed and "Log: " in source("__main__.py")


def test_a_specialist_that_was_cut_short_is_reported():
    """Both show only in the log: the lines the skill quotes are the ones
    nexus writes."""
    _, body = skill()
    (notes,) = [
        line
        for line in section(body, "7. After the run").splitlines()
        if line.startswith("- **Say what a specialist missed.**")
    ]
    # The report's own note also says "step limit of", so the log call is pinned.
    for call, phrase in (
        ('log.info("step limit of %d model calls reached', "step limit of"),
        (
            'log.warning("%s failed (%s); the agent was told and goes on"',
            "the agent was told and goes on",
        ),
    ):
        assert call in source("agents.py")
        assert phrase in call and f'"{phrase}"' in notes


def test_uncommitted_work_is_named_before_a_run_on_an_auto_project():
    _, body = skill()
    (git_state,) = [
        line
        for line in section(body, "2. Look before you write").splitlines()
        if line.startswith("- **The project's git state:**")
    ]
    assert '`changes = "auto"`' in git_state and "asks" in git_state
