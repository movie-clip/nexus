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
    assert named["nexus.resume"] == {
        "--thread",
        "--decision",
        "--note",
        "--message",
        "--show",
        "--json",
    }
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
    "- Never answer a question of nexus's from your own opinion.",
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
        for line in section(body, "8. After the run").splitlines()
        if line.startswith("- **Check the result yourself.**")
    ]
    assert "`runs/logs/`" in check


def test_verdicts_go_to_a_file_git_ignores():
    _, body = skill()
    named = re.findall(r"`([^`]*verdicts\.jsonl)`", body)
    assert len(named) == 2 and set(named) == {"runs/verdicts.jsonl"}  # read in step 5, written in 8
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
        for line in section(body, "8. After the run").splitlines()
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
    assert "`runs/logs/<thread>/run.log`" in section(body, "8. After the run")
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
        for line in section(body, "8. After the run").splitlines()
        if line.startswith("- **Say what a specialist missed.**")
    ]
    # The report's own note also says "step limit of", so the log call is pinned.
    for file, call, phrase in (
        ("agents.py", 'log.info("step limit of %d model calls reached', "step limit of"),
        (
            "agents.py",
            'log.warning("%s failed (%s); the agent was told and goes on"',
            "the agent was told and goes on",
        ),
        (
            "models.py",
            '"model call %d (%s) was cut off at the output limit after %d output tokens"',
            "was cut off at the output limit",
        ),
        (
            "agents.py",
            '"it was dropped and the agent was told (%d of %d)"',
            "it was dropped and the agent was told",
        ),
    ):
        assert call in source(file)
        assert phrase in call and f'"{phrase}"' in notes


def test_uncommitted_work_is_named_before_a_run_on_an_auto_project():
    _, body = skill()
    (git_state,) = [
        line
        for line in section(body, "2. Look before you write").splitlines()
        if line.startswith("- **The project's git state:**")
    ]
    assert '`changes = "auto"`' in git_state and "asks" in git_state


# --- when nexus stops with questions -----------------------------------------------

QUESTIONS = "7. When nexus has questions"


def steps(text: str) -> list[str]:
    """The numbered steps of a section, each with the lines under it."""
    return re.split(r"\n(?=\d+\. \*\*)", text.strip())[1:]


def test_the_sections_come_in_the_order_the_work_does():
    _, body = skill()
    assert re.findall(r"^## (.+)$", body, flags=re.M) == [
        "Rules that always hold",
        "1. Find the project",
        "2. Look before you write",
        "3. Split the work",
        "4. Write the request",
        "5. Show the user, then wait",
        "6. Run it",
        QUESTIONS,
        "8. After the run",
    ]


def test_the_questions_stage_covers_both_ways_nexus_stops():
    """A run that waits with a question, and one that finished without doing
    the work because something is undecided (the real run impact-definitions,
    2026-12-20: nine decisions, each with nexus's own recommendation)."""
    _, body = skill()
    opening = section(body, QUESTIONS).split("\n1. ", 1)[0]
    assert "waits with a question" in opening
    assert "finished" in opening and "until something is decided" in opening
    assert f"section {QUESTIONS[0]}" in section(body, "6. Run it")


def test_every_question_is_one_of_three_kinds():
    _, body = skill()
    (sort,) = [step for step in steps(section(body, QUESTIONS)) if "**Sort each one.**" in step]
    kinds = re.findall(r"^   - \*\*(.+?):\*\*", sort, flags=re.M)
    assert kinds == ["Checkable", "Settled", "The user's"]
    assert "exactly one" in sort


def test_the_producer_answers_only_with_a_source():
    """The stop means something only while the producer can't wave a question
    through: no source, or two that disagree, and the question is the user's;
    nexus's recommendation is not a source."""
    _, body = skill()
    (sort,) = [step for step in steps(section(body, QUESTIONS)) if "**Sort each one.**" in step]
    assert "found no source, the question is the user's" in sort
    assert "two sources disagree, it is the user's" in sort
    assert "recommendation is not a source" in sort
    (rule,) = [
        line
        for line in section(body, "Rules that always hold").splitlines()
        if line.startswith("- Never answer a question of nexus's")
    ]
    assert "a source you can name" in rule and "the user's to decide" in rule


def test_the_user_sees_one_sheet_and_is_asked_only_what_is_theirs():
    _, body = skill()
    (sheet,) = [step for step in steps(section(body, QUESTIONS)) if "**Show one sheet.**" in step]
    for part in ("the question", "nexus's recommendation", "the kind", "its source", "overrule"):
        assert part in sheet, part
    assert "only the questions that are theirs" in sheet and "one message" in sheet


def test_the_git_check_before_a_follow_up_says_what_nexus_does_with_such_a_file():
    """Until 2026-12-20 nexus wrote into a file the user had changed between
    two requests, and the skill had to warn of it. Now nexus asks; the skill
    says so in the words of the reason nexus gives."""
    reason = "which holds uncommitted changes this run did not make"
    assert reason in source("pipelines/team.py")
    _, body = skill()
    (git_state,) = [
        step for step in steps(section(body, QUESTIONS)) if "**Look at the project's git" in step
    ]
    assert reason.removeprefix("which ").replace("this run", "the run") in git_state
    assert "asks instead of being written" in git_state
    assert "Committing those files" in git_state and "let the user choose" in git_state
    assert "since the run" in git_state and "sort it again" in git_state


def test_the_reply_is_one_message_that_says_who_settled_what():
    _, body = skill()
    (reply,) = [step for step in steps(section(body, QUESTIONS)) if "**Write the reply.**" in step]
    assert "one message" in reply and "who settled it" in reply
    assert "write the answers into" in reply  # nexus records them; the producer changes nothing
    assert "single quotes" in reply


def test_one_go_covers_one_continuation_and_the_cost_is_said_first():
    _, body = skill()
    (go,) = [step for step in steps(section(body, QUESTIONS)) if "**Show the command" in step]
    assert "uv run python -m nexus.resume --thread <name> --message '<the reply>'" in go
    assert "One go covers one continuation" in go
    # What a follow-up may spend is what the run was started with, again.
    fields = set(typing.get_type_hints(team.TeamInput))
    named = set(re.findall(r"`(max_[a-z_]+)`", go))
    assert named == {"max_rounds", "max_cost_usd"} <= fields
    assert "--show --json" in go
    assert "`DEFAULT_MAX_ROUNDS`" not in go  # the defaults are named once, in step 5


def test_a_question_that_comes_back_is_not_answered_a_third_time():
    _, body = skill()
    (again,) = [step for step in steps(section(body, QUESTIONS)) if "**When nexus stops" in step]
    assert "comes back" in again and "stop" in again


def test_the_stage_has_its_seven_steps_in_order():
    _, body = skill()
    titles = re.findall(r"^\d+\. \*\*(.+?)\*\*", section(body, QUESTIONS), flags=re.M)
    assert titles == [
        "List every question.",
        "Sort each one.",
        "Show one sheet.",
        "Look at the project's git state again.",
        "Write the reply.",
        "Show the command, then wait.",
        "When nexus stops with questions again,",
    ]


VERDICT = "- **Propose a verdict, then ask for theirs:**"


def test_who_answered_what_is_kept_with_the_verdict():
    """So a run stays usable as a test case of nexus: which of its questions a
    source could answer, and whether its own recommendation held."""
    _, body = skill()
    (verdict,) = [
        line for line in section(body, "8. After the run").splitlines() if line.startswith(VERDICT)
    ]
    assert "`answers`" in verdict
    assert re.findall(r"`(checked|settled|user)`", verdict) == ["checked", "settled", "user"]
    assert "`as_nexus_recommended`" in verdict


def test_the_header_says_what_the_skill_now_does():
    fields, _ = skill()
    assert "questions" in fields["description"]


def test_a_run_that_already_exists_is_picked_up_where_it_stands():
    """The user may have started the run by hand and call the producer only
    when it stopped; no new request is written for it."""
    _, body = skill()
    (existing,) = [
        line
        for line in section(body, "1. Find the project").splitlines()
        if line.startswith("- **A run that already exists:**")
    ]
    assert "uv run python -m nexus.resume --thread <name> --show" in existing
    assert "don't write a new request" in existing
    for place in ("section 6", "section 7", "section 8"):
        assert place in existing


def test_the_split_names_who_answers_what():
    _, body = skill()
    split = {
        line.split(":**", 1)[0].removeprefix("- **"): line
        for line in section(body, "3. Split the work").splitlines()
        if line.startswith("- **")
    }
    assert "a source can settle" in split["You, as agreed with the user"]
    assert "every decision no source settles" in split["The user"]


def test_both_ways_into_the_questions_stage_are_signposted_in_the_run_section():
    """A finished run that left decisions open, and a pause with a question:
    neither is passed straight to the user, nor answered straight away."""
    _, body = skill()
    lines = section(body, "6. Run it").splitlines()
    (finished,) = [line for line in lines if line.startswith("- exit 0: ")]
    assert "decisions open" in finished and "section 7" in finished
    (asked,) = [line for line in lines if line.startswith("At a pause for a question")]
    assert "Don't pass the question straight on" in asked
    assert "don't answer it straight away" in asked and "section 7" in asked


# --- what the producer's run of 2026-12-20 showed -----------------------------------
# Thread impact-definitions, three goes: the producer told the user what share of
# the cost had been wasted, a figure nothing had measured; it asked for a verdict
# without saying what it had found itself; and the user gave their go, then met
# Claude Code's own prompt, which they did not expect.


def test_a_number_the_producer_gives_has_a_place_it_came_from():
    _, body = skill()
    (numbers,) = [
        line
        for line in section(body, "8. After the run").splitlines()
        if line.startswith("- **Give a number only with where it is from.**")
    ]
    # The two places nexus states a cost: its last output line, and the log.
    assert "cost=$" in source("__main__.py") and "`cost=`" in numbers
    call = 'log.info("model call %d (%s): $%.4f, run so far $%.4f"'
    assert call in source("models.py") and '"run so far"' in numbers
    assert "`runs/logs/<thread>/run.log`" in numbers
    # Each start and each resume counts from zero: it makes its own meter.
    assert "meter = CostMeter()" in source("run.py")
    assert "starts again at each start and each resume" in numbers
    assert "name the calls or the rounds you counted" in numbers
    assert "Don't give a number for what a run wasted" in numbers


def test_the_producer_proposes_a_verdict_and_the_users_is_the_one_recorded():
    _, body = skill()
    lines = section(body, "8. After the run").splitlines()
    (verdict,) = [line for line in lines if line.startswith(VERDICT)]
    assert lines[-1] == verdict  # the last thing it does
    proposal, asking = verdict.index("you would give"), verdict.index("Did this run do")
    assert proposal < verdict.index("marked as your opinion") < asking
    assert "Their answer is the verdict" in verdict
    # Both are kept, each under its own key, so the user's stay tellable from the producer's.
    keys = re.findall(r"`([a-z_]+)` \(", verdict)
    assert keys[:7] == [
        "request",
        "cost_usd",
        "verdict",
        "note",
        "proposed",
        "proposed_why",
        "question",
    ]
    assert "`verdict` (theirs:" in verdict and "`proposed` (yours" in verdict
    assert verdict.endswith("If they don't answer, write nothing.")
    fields, _ = skill()
    assert "propose a verdict and record theirs" in fields["description"]


def test_the_user_is_told_that_claude_code_asks_once_more():
    _, body = skill()
    start = section(body, "6. Run it").splitlines()[1]
    assert "Claude Code asks the user to confirm each nexus command" in start
    assert "Before each one, tell the user in one line" in start
    assert "starts only when they approve it there" in start
    # The prompt stays (the user's choice, 2026-12-21); see the settings tests above.


def test_what_a_check_needs_from_the_user_is_read_from_the_project_file():
    """impact's check is Unity itself since 2026-12-21, and Unity can't open a
    project the Editor has open. The project file says so in a comment."""
    _, body = skill()
    (read,) = [
        line
        for line in section(body, "1. Find the project").splitlines()
        if line.startswith("- Read the file.")
    ]
    assert "what a check needs from the user" in read
    impact = (ROOT / "projects" / "impact.toml").read_text(encoding="utf-8")
    assert "The Unity Editor must be closed" in impact
    (first,) = [
        line
        for line in section(body, "5. Show the user, then wait").splitlines()
        if line.startswith("- anything the user should do first")
    ]
    assert "closing a program" in first


def test_the_text_has_no_dollar_sign_but_the_one_for_the_users_words():
    """Claude Code fills in placeholders that start with a dollar sign, as it
    does `$ARGUMENTS`. A price written with one could be taken for one."""
    _, body = skill()
    assert body.count("$") == 1 and "\n$ARGUMENTS\n" in body
