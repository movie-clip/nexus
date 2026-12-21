"""Answer an engineering request with an orchestrator and specialist roles.

    START -> begin -> orchestrator, then round after round:

    orchestrator -+- scout ---------------------------------------------------------------------+
      ^           +- reviewer ------------------------------------------------------------------+
      |           +- engineer -+- (no changes) -------------------------------------------------+
      |           |            +- review [-> fix -> review] -> approve -> apply -+- (no write) -+
      |           |                                                              +- verify -----+
      |           +- tester ---+- (bad command) ------------------------------------------------+
      |           |            +- approve_command -+- (rejected) -------------------------------+
      |           |            |                   +- run_command ------------------------------+
      |           |            +- (auto) -> run_command ----------------------------------------+
      |           +- ask (pause: the user answers in words) ------------------------------------+
      +-----------+------------------------------ reports back <--------------------------------+
                  +- finish -> END

    [-> fix -> review]: once, when the review's verdict is "fix"; a fix that leaves
    no changes reports back instead.
    approve: left out where the project lets a reviewed batch be written without
    asking; see below.
    verify: when one of its commands fails, undo -> recheck -> (reapply) come before
    the report back; see below.

Each round the orchestrator (one structured Claude call, no file access) reads
the request and every report so far and picks the next step: send a
specialist a self-contained brief, or finish with the final answer. The choice
comes back as JSON enforced by the API's structured output, and LangGraph routes
on it in plain code. When no rounds are left, the only schema offered is
"finish", so the round cap holds no matter what the model would prefer.

A finished run takes follow-up messages (``nexus.resume --message``): each is
new input on the same thread, as ``follow_up``. START then goes through
``next_turn``, which keeps the finished request and its answer in ``turns`` and
makes the message the request; the orchestrator sees the earlier turns and
every report since the run began.

Every request starts at ``begin`` (``nexus.revision``), which records the
commit the project is at and whether it also holds uncommitted changes: a
request can be run again later, as a test case, only from the commit it ran on.

No specialist can open a secrets file or a file the project's config lists
as ``private`` (``nexus.project_fs.Private``).

Scout and reviewer are read-only Deep Agents (``nexus.agents.read_only_agent``).
The engineer's writes are staged (``nexus.staging``). When it is done, ``review``
checks the batch before the user sees it: a read-only agent that sees the
project as the batch would leave it (``nexus.agents.batch_reviewer``) and has
not seen the engineer's report ends with a verdict, "ok" or "fix", with its
findings. It reports as "review" and doesn't use up a round; a batch is not
reviewed when the request's budget is spent, when the project's files changed
since staging, or when the review ends without a verdict, and the user is told
which. On "fix", ``fix`` runs the engineer once more, on its batch staged again
and with the findings (a report from "fix", no round either), and the fixed
batch is reviewed again; whatever that second review says, there is no second
fix round, and no fix round at all once the request's budget is spent. This is
Anthropic's evaluator-optimizer loop, with a fixed bound. Then the run
pauses at ``approve`` and shows the whole batch as one diff, with the review. The user approves
(``apply`` writes it to the project, or none of it if a file changed on disk since) or
rejects with a note; either way the outcome goes back to the orchestrator as a
report from "user". A batch that wasn't applied (rejected, or approved when a
file had changed on disk) is kept in ``unapplied`` and staged again for the
next engineer dispatch of the same request, which starts from it instead of
from nothing; a follow-up request starts without it.

Where the project's config says ``changes = "auto"`` (``nexus.commands``), a
batch goes from ``review`` straight to ``apply``, without that pause, when all
of this holds (``why_asked``): the review's verdict is "ok", the batch deletes
no file, and the project is a git repository that shows, for each of the
batch's files, what the run changed, and can take it back: the file holds no
uncommitted changes but the run's own (``mixed_files``), git doesn't ignore
it, and it is not in a repository inside the project.
Otherwise the user is asked as above and told what stopped it. ``review``
makes the choice once and saves it with the review, so a step that is run
again can't make it differently (LangChain's human-in-the-loop docs ask the
same of a rule that decides which actions pause). The write is then a report
from "apply", and the files the request wrote this way are kept in ``unasked``,
for the user to be told at the end. This is the labs' advice: let an agent
work freely inside set boundaries on what can be undone, and ask before what
is hard to reverse.

After a batch is written, ``verify`` runs the project's ``verify`` commands (a
compile, say) in order without asking, stopping at the first failure; they
report as "verify" and don't use up rounds. When one ran and failed, the
project is not left holding a change that fails its own check: ``undo`` puts
every file of the batch back (all of them or none: a file that no longer holds
what was written is never overwritten), and ``recheck`` runs that command once
more on the restored project. If it passes there, the batch broke it: the
batch stays undone and goes to ``unapplied``, for the engineer. If it does not
pass there either, nothing shows the batch broke it, so ``reapply`` writes the
batch again. A command that could not run or timed
out undoes nothing. Each of these is its own step, so a run that stops between
them resumes at the right one. Specialists see only
their brief; the orchestrator sees every brief and report. Each specialist
also gets the skills on its ``Role`` (``nexus.agents.skill_shelf``).

The tester is not a model: the orchestrator names one of the project's
configured commands (``nexus.commands``, ``projects/<name>.toml``) and its
param values; ``tester`` checks them, the run pauses at ``approve_command``
unless the command is set to ``approval = "auto"``, and ``run_command`` runs it
and reports a summary (errors, failed tests, files it changed, output tail).

``ask`` is how the orchestrator puts one question to the user in the middle of
a request, when it can't go on without a choice that is theirs. The run pauses
there (LangGraph's ``interrupt``, as for an approval) and takes the answer in
words (``nexus.resume --message``), which comes back as a report from "ask":
the same request goes on, unlike a follow-up. A question uses up a round, which
bounds how often a run can ask; with no rounds left only "finish" is offered,
and what is still open goes in the answer.
"""

import difflib
import hashlib
import logging
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from operator import add
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import AfterValidator, BaseModel, Field

from nexus import commands
from nexus.agents import (
    CITING_LINES,
    StepLimit,
    batch_reviewer,
    existing_dir,
    read_only_agent,
    run_agent,
    run_for_verdict,
    skill_shelf,
    staged_engineer,
)
from nexus.models import DEFAULT_MODEL, cost_usd, make_model
from nexus.project_fs import PathRefused
from nexus.revision import Revision, begin
from nexus.run import QUESTION
from nexus.staging import Change, apply_changes, new_folders, undo_changes
from nexus.state import BaseState

log = logging.getLogger("nexus.team")

DEFAULT_MAX_ROUNDS = 6
# The most a request may ask for; --help states both limits.
MAX_ROUNDS_LIMIT = 10
BUDGET_LIMIT_USD = 20
# US dollars one request may spend (the user's choice: $2 on 2026-10-07, $5 on
# 2026-12-19 with the move to Opus 5.5; a follow-up is a new request,
# 2026-10-08). Checked before each round, so a request can go over by at most
# the round that crossed it, which its specialist's step limit bounds.
DEFAULT_BUDGET_USD = 5.0


@dataclass(frozen=True)
class Role:
    model: str
    effort: str
    prompt: str
    # Model calls one dispatch of a specialist may take; the last one writes the
    # report. Simple fact-finding takes 3-10 (Anthropic's guide); the cap is for
    # runaways. None for the orchestrator (see MAX_DECISION_FIXES).
    max_model_calls: int | None = None
    # Skills from nexus/skills this role may read (the agent sees their names
    # and descriptions, and reads one in full when a task matches).
    skills: tuple[str, ...] = ()


ORCHESTRATOR = Role(
    model=DEFAULT_MODEL,
    effort="medium",
    prompt="""\
You lead a small team handling an engineering request about a software \
project. You cannot read or change the project yourself; your specialists can. \
Each round you choose one step.

Steps:
- scout: explores the repo (read-only) and reports what is actually there: \
where things live and how they work today, with `path:line` citations. Use it \
to gather facts.
- reviewer: checks a draft answer, a list of claims, or a change already \
applied to the project (read-only) and returns a verdict per point with \
evidence, or for a change, a Standards pass and a Spec pass. Use it when the \
answer makes non-trivial claims. A change is checked without you asking (see \
engineer), so don't send the reviewer over the same change again unless its \
"review" report says the batch was not reviewed.
- engineer: changes the project. Use it only when the request asks for a \
change. Its edits are staged as one batch. Before the user sees it, the batch \
is checked against the request and your brief by a reviewer who has not seen \
the engineer's reasoning; the result is a report from "review". If it found \
problems, the engineer fixes its batch once (a report from "fix") and the \
batch is reviewed again. The user reads the last review beside the batch. The user \
approves (it is applied to the project) or rejects it with a note. You then \
get the outcome as a report from "user". Some projects let a batch be applied \
without asking the user when its review found no problems: you then get a \
report from "apply" instead. The user has not seen such a batch, so your final \
answer is where they learn what it changed. The engineer cannot run builds or tests.
- tester: runs one of the project's commands listed under <commands> (builds, \
tests) and reports the result: errors, failed tests, files the command changed, \
and the end of its output. Set `command` to its name and `args` to values for \
its params (each must match the param's pattern; leave out a param to use its \
default or skip it). Only the listed commands exist. The user may have to \
approve the run, and may reject it with a note. Commands listed as run \
automatically after each applied change need no tester round: their results \
arrive as reports from "verify".
- ask: pauses the run and puts one question to the user; their answer comes \
back as a report from "ask". Use it only when you cannot go on without a \
choice that is the user's to make: the request can be read in ways that lead \
to different work, nothing in the project settles which, and a wrong guess \
would waste that work; or the work needs something the request did not ask \
for, such as removing something or changing behaviour outside it. Otherwise \
go on with the most reasonable reading and say in the answer which you took. \
Don't ask what a scout can find out, don't ask the user to confirm what the \
request already says, and don't ask for permission to do what was asked. Put \
the question in `brief`, standing on its own: what you need decided, the \
options, and the one you recommend and why. One question at a time. It uses \
up a round.
- finish: you write the final answer to the user.

Follow-ups: when <earlier_turns> is present, the user is continuing a \
conversation with you: <request> is their new message and may refer to your \
earlier answers (approving a plan you proposed, say). Each report names the \
turn it was for. Reports from earlier turns are still evidence, but files \
changed by applied batches since then may differ from what those reports saw.

Limits: <rounds_left> is how many more steps you may take for this request, \
and <budget> what this request has spent and has left, in US dollars. When either runs out, only \
finish is offered, so plan to answer within them.

How to decide:
- Scale effort to the request. A narrow factual question: one scout round, then \
finish. A broad or high-stakes question: scout (again if a report leaves a \
gap), then reviewer on your draft, then finish. A change: scout first unless \
the request already names exactly what to change, then engineer.
- After an applied change, read the "verify" reports; don't run those \
commands again. If no "verify" report came, check the change with the \
tester's fastest build command when one exists. If a check fails because of \
the change, send the engineer a brief with the exact errors; if it fails for \
another reason (environment, time limit, unrelated failures), don't loop: \
report it in the answer.
- When a "verify" command fails, the batch is undone and the command runs \
once more without it; the "verify" reports say how that went. If it passed \
without the batch, the batch broke it and stays undone, so the project holds \
none of the change: send the engineer a brief with the exact errors (it starts \
from that batch, staged again, and its new batch is reviewed like any other), \
or finish and say the change was not made and why. If it did not pass without \
the batch either, the command was failing before the change, and the batch \
was written again. Compare its two reports (the second sets their error lines \
against each other): if the change added errors of its \
own, send the engineer a brief with those; otherwise don't loop, and report \
the failing command in the answer. This holds within one request.
- If the last "review" report still found problems \
and the user approved the batch anyway, or the batch was not reviewed, say so \
in the answer.
- Tests are written and run only when the request asks for them: then the \
engineer writes them (say so in its brief) and the tester runs the narrowest \
tests that cover the change. Don't run commands for a request that changes \
nothing unless it asks for that.
- After a rejection, send the engineer again with a brief that addresses the \
user's note, or finish and explain what was proposed and why it stopped. The \
engineer starts from its rejected batch, staged again, and is shown the note, \
so the brief says what to change about that batch; if the whole approach was \
wrong, tell it to undo the batch and start over. This holds within one \
request: a batch rejected in an earlier request is gone, and the engineer \
starts from the project as it is.
- If a batch was not applied because files changed on disk, send the \
engineer again, or finish and say why it stopped. The engineer starts from \
that batch, staged again except for the changed files, so the brief asks it \
to make its change to those files again as they are now. This too holds \
within one request.
- Don't repeat a step that already answered the question. If a report leaves a \
specific gap, send a narrower brief about that gap.
- Finish when every claim you will make is backed by a report. If something is \
still unverified when you finish, say so in the answer.

Writing a brief: the specialist sees only your brief, not the request or other \
reports. Make it self-contained: the objective, what is already known (with \
paths), where to start, what to return, and what is out of scope. For the \
reviewer, include the full draft or the claims to check; for a change, what \
the user asked for (quote the request or the approved plan) and every changed \
file with what changed in it, but not a list of checks or a report layout: \
the reviewer reports a change as two separate passes, Standards (the project's \
coding standards) and Spec (what was asked for). For the engineer, \
state exactly what to change, where, and any constraints.

The final answer: Markdown, the direct answer first, citing files as \
`path:line` from the reports. If changes were applied, list the files changed, \
what was built or tested and the result, and what the user should still check \
themselves. Don't mention the team, rounds or specialists.

Your answer ends this request. When the request asks for a plan or decisions \
before any change, end with the plan as numbered steps and the open decisions \
as numbered questions, each with your recommendation; do the same with a \
choice only the user can make that is still open when you finish. The user \
replies with a follow-up message, so don't say you are waiting, and don't \
promise what you will do if they agree.

Fields: `next`; `reason` (one sentence: why this step; the user sees it when \
asked to approve a command); `brief` (the task when next is scout, reviewer or \
engineer, the question when next is ask, otherwise ""); `command` and `args` \
(when next is tester, otherwise "" and []); `answer` (the final answer when \
next is finish, otherwise "").""",
)

READ_ONLY_SPECIALISTS: dict[str, Role] = {
    # When tuning per-role models, the scout can stay on Sonnet: most of its
    # work is reading.
    "scout": Role(
        model=DEFAULT_MODEL,
        effort="medium",
        max_model_calls=30,
        prompt=f"""\
You are the scout on an engineering team. Explore the project in your \
filesystem (`/` is the project root) to answer the brief you are given.

Report facts: where things are and how they work, citing `path:line`, quoting \
short code where it matters. Keep what you read separate from what you infer, \
and list what you checked but could not settle. Your report goes to a lead who \
has not seen the files, so be complete but concise.

{CITING_LINES}

You have read-only access and cannot change files.""",
    ),
    "reviewer": Role(
        model=DEFAULT_MODEL,
        effort="medium",
        max_model_calls=30,
        skills=("code-review", "codebase-design"),
        prompt=f"""\
You are the reviewer on an engineering team. You are given a draft answer, a \
list of claims, or a description of a change already applied to the project in \
your filesystem (`/` is the project root).

Check everything against the code yourself; don't trust what you were told.

For a draft or claims: start with an overall verdict (accurate, minor fixes \
needed, or significant errors), then per point: confirmed / wrong / \
unverifiable, with `path:line` evidence, and the correction when it is wrong. \
Finish with anything important that was missed.

For a change: read the code-review skill in full before you start, then \
review and report as it says, a Standards pass and a Spec pass under their own \
headings, even if your brief suggests another layout. Bugs the change \
introduces and places it should have touched but didn't belong in the Spec \
pass.

{CITING_LINES}

You have read-only access and cannot change files.""",
    ),
}

ENGINEER = Role(
    model=DEFAULT_MODEL,
    effort="medium",
    max_model_calls=60,
    skills=("tdd", "codebase-design"),
    prompt="""\
You are the engineer on an engineering team. Make the change described in \
your brief to the project in your filesystem (`/` is the project root).

- Read the relevant code first and follow the project's existing patterns; its \
AGENTS.md / CLAUDE.md, when loaded, take precedence.
- Make the smallest change that fully does the job. Don't refactor or reformat \
unrelated code.
- Your edits are staged: the user reviews them as one batch before anything \
reaches the project. `read_file` shows your staged versions; `ls`, `glob` and \
`grep` show the project as it was before your changes.
- Only batch tool calls that are independent of each other. Calls in one \
response run at the same time, so change each file at most once per response, \
and read a file to check an edit only in a later response.
- Don't write or change tests unless your brief asks for them. When it does, \
read the tdd skill in full before writing any test and follow it, even when \
the brief already lists the tests.
- You cannot run commands, builds or tests; after your batch is applied to \
the project, its checks (such as a compile) run automatically.

Report, file by file, what you changed and why; anything you were unsure \
about; and how to verify the change (what to build or test).""",
)

# The review every staged batch gets before it is applied: a fixed
# step, not one of the orchestrator's choices. Anthropic's guidance for a review
# is someone "who didn't write the code", in a fresh context that hasn't seen
# the author's reasoning, and it warns that "a reviewer that's asked to find
# problems will always find *something*" (Claude Code best practices). So this
# reviewer gets the request, the brief and the diff, not the engineer's report,
# and reports only what makes the change wrong. No skill: the code-review
# skill's Standards pass is what it must leave out.
REVIEW = Role(
    model=DEFAULT_MODEL,
    effort="medium",
    max_model_calls=30,
    prompt="""\
You are the reviewer on an engineering team. An engineer has staged a change \
to the project in your filesystem (`/` is the project root), and you check it \
before it is applied to the project. You are given what the user asked for \
(<request>; it may refer to an earlier conversation you can't see), what the \
engineer was told to do (<brief>), and the change (<diff>).

Nothing is written to the project yet. `read_file` shows a changed file as the \
change would leave it, and a file the change deletes is not found. `ls`, \
`glob` and `grep` show the project as it is now, without the change, so a new \
file appears in none of them.

Check the change against the code yourself: read each changed file in full, \
and the code the change depends on or that depends on it.

Report only what makes the change wrong:
- it doesn't do what the brief and the request ask, or does only part of it;
- it breaks something that works today, such as a caller or an implementer \
that had to change with it;
- it can't compile or load: a name that doesn't exist, a wrong signature, a \
missing import.

Leave out everything else: style, naming, other ways to write it, tests nobody \
asked for, and whatever was already wrong before the change. A suspicion is \
not a finding: check it in the code, and report it only if what you read \
shows it.

Your reply is the verdict. `verdict` is "fix" if you found at least one such \
problem, otherwise "ok". `findings`, for "fix": each problem, with its file, \
the code quoted, why it is wrong and what would be right; the engineer is \
sent this text to fix its change, so it must stand on its own. For "ok": what \
you checked, in a sentence or two. The team's lead reads your findings, and \
so does the user when they are asked about the change.

Quote code instead of citing line numbers in a changed file: `grep` numbers \
its lines as they are before the change.

You have read-only access and cannot change files.""",
)

REVIEW_BRIEF = "Review the engineer's staged batch before it is applied."

# What apply reports to the route after it: only a written batch is verified.
APPLIED, NOT_APPLIED = "applied", "not_applied"
# How a command run ended, for verify: only one that ran and failed can show
# that a batch broke something. NO_RESULT: it could not start, or timed out.
PASSED, FAILED, NO_RESULT = "passed", "failed", "no_result"
# What undo and recheck report to the routes after them.
UNDONE, NOT_UNDONE = "undone", "not_undone"
BATCH_BROKE_IT, NOT_SHOWN = "batch_broke_it", "not_shown"

SPECIALISTS = [*READ_ONLY_SPECIALISTS, "engineer"]  # the roles that run a model
Step = Literal["scout", "reviewer", "engineer", "tester", "ask", "finish"]


class CommandArg(BaseModel):
    name: str = Field(description="A param of the chosen command.")
    value: str


class Decision(BaseModel):
    next: Step
    reason: str
    brief: str = Field(
        description="The specialist's task, or the question for ask; empty for tester and finish."
    )
    command: str = Field(description="The command to run when next is tester; otherwise empty.")
    args: list[CommandArg] = Field(description="Param values for the command; otherwise empty.")
    answer: str = Field(description="The final answer; empty unless next is finish.")


class Review(BaseModel):
    """The verdict of the review of a staged batch."""

    verdict: Literal["ok", "fix"] = Field(
        description='"fix" if at least one problem makes the change wrong, otherwise "ok".'
    )
    findings: str = Field(
        description="For fix: each problem and what would be right. For ok: what was checked."
    )


class FinalDecision(BaseModel):
    """The only schema offered once no rounds are left."""

    next: Literal["finish"]
    reason: str
    brief: str = Field(description="Always empty.")
    answer: str = Field(description="The final answer.")


class Report(TypedDict):
    # A specialist; "user" for an approval outcome; "review" for the review of
    # a staged batch and "fix" for the engineer's fix round after it; "apply"
    # for a batch written without asking the user; "verify" for a command run
    # after a batch was written; "ask" for the user's answer to a question of
    # the orchestrator's.
    role: str
    brief: str
    report: str


class ChangeDict(TypedDict):
    path: str
    before: str | None
    after: str | None


class Turn(TypedDict):
    """A request the team finished, and its answer.

    The run's report count and cost when it finished are where the next turn's
    rounds and budget start: each request gets its own.
    """

    request: str
    answer: str
    reports_at_end: int
    cost_at_end: float
    revision: Revision  # where the project stood when this request began


class TeamInput(TypedDict):
    request: str
    project: Annotated[str, AfterValidator(existing_dir)]
    max_rounds: NotRequired[Annotated[int, Field(ge=0, le=MAX_ROUNDS_LIMIT)]]
    max_cost_usd: NotRequired[Annotated[float, Field(gt=0, le=BUDGET_LIMIT_USD)]]
    # The user's next message to a finished run (nexus.resume --message), sent
    # as new input on its thread; a new run can't start with one.
    follow_up: NotRequired[str]


class TeamState(BaseState, total=False):
    request: str
    project: str
    revision: Revision  # set by begin, for the current request
    max_rounds: int
    max_cost_usd: float
    reports: Annotated[list[Report], add]
    turns: Annotated[list[Turn], add]  # earlier requests and their answers, oldest first
    follow_up: str  # set by the input, moved into request by next_turn
    brief: str
    pending: list[ChangeDict]  # the engineer's staged batch, awaiting approval
    # The review of the pending batch: {"verdict": "ok" | "fix", "findings": str,
    # "fixed": bool, "fix": bool}. For a batch that was not reviewed, "verdict"
    # is "" and "findings" says why. "fixed": the batch has had its fix round;
    # "fix": a fix round follows this review. "unasked": the batch is written
    # without asking the user; "why_asked": what stopped that, in a project
    # that allows it (``why_asked``). "mixed": the batch's files that held
    # uncommitted changes the run did not make (``mixed_files``), None when
    # that was not looked up.
    review: dict
    # The last batch the user decided on that wasn't applied: rejected, or
    # approved when a file had changed on disk. With their note:
    # {"batch": [...], "note": str, "approved": bool}. Staged again for the next
    # engineer dispatch, then cleared; also cleared when a follow-up request starts.
    # A batch that was written and then undone, because a verify command failed
    # with it and passed without it, is kept here too, with "undone": that
    # command's name. "unasked": the user was not asked about it (then
    # "approved" says only that it was cleared to be written).
    unapplied: dict
    # The batch apply wrote, while its verify commands run: {"batch": [...],
    # "folders": [...], "unasked": bool}, the folders being those the batch
    # created. What undo puts back.
    applied: dict
    # The files of each batch the current request wrote without asking the user
    # and the project still holds, oldest first: what the user is told at the end.
    unasked: list[list[str]]
    # A fingerprint of every text the run wrote to a file that then held the
    # run's changes alone, by the file's path from the project folder
    # (``project_file``); kept across follow-ups. How ``mixed_files`` tells the
    # run's own uncommitted change from somebody else's.
    wrote: dict[str, list[str]]
    # A verify command that ran and failed with the batch in the project:
    # {"check": its name, "log": that run's log file}, and once it ran again
    # without the batch and did not pass, {"check": its name, "again": FAILED
    # or NO_RESULT}.
    undo: dict
    approval: dict  # {"decision": "approve" | "reject", "note": str}
    command: dict  # the orchestrator's pick for the tester: {"name": str, "args": {...}}
    prepared: dict  # that command checked and filled in (commands.Prepared), awaiting its run
    answer: str


def role_spec(role: str) -> Role:
    if role == "orchestrator":
        return ORCHESTRATOR
    if role == "engineer":
        return ENGINEER
    if role == "review":
        return REVIEW
    return READ_ONLY_SPECIALISTS[role]


def step_limit(spec: Role) -> StepLimit:
    """A fresh step limit for one dispatch of a specialist."""
    if spec.max_model_calls is None:
        raise ValueError("this role has no step limit")
    return StepLimit(spec.max_model_calls)


def default_model(role: str) -> BaseChatModel:
    spec = role_spec(role)
    return make_model(spec.model, effort=spec.effort)


def turn_start(state: TeamState) -> tuple[int, float]:
    """The run's report count and cost when the current request began."""
    turns = state.get("turns", [])
    return (turns[-1]["reports_at_end"], turns[-1]["cost_at_end"]) if turns else (0, 0.0)


def rounds_used(state: TeamState) -> int:
    """Dispatches the orchestrator chose for the current request, a question
    to the user among them; approval outcomes, reviews of a batch, their fix
    rounds, writes without asking and verify runs don't count."""
    reports = state.get("reports", [])[turn_start(state)[0] :]
    return sum(1 for r in reports if r["role"] not in ("user", "review", "fix", "apply", "verify"))


@dataclass(frozen=True)
class Limits:
    """What the current request may still do: rounds and money."""

    rounds_left: int
    spent_usd: float
    budget_usd: float

    @classmethod
    def of(cls, state: TeamState) -> Limits:
        rounds_left = max(state.get("max_rounds", DEFAULT_MAX_ROUNDS) - rounds_used(state), 0)
        budget = state.get("max_cost_usd", DEFAULT_BUDGET_USD)
        return cls(rounds_left, state.get("cost_usd", 0.0) - turn_start(state)[1], budget)

    @property
    def money_left(self) -> float:
        return max(self.budget_usd - self.spent_usd, 0.0)

    @property
    def can_dispatch(self) -> bool:
        return self.rounds_left > 0 and self.money_left > 0


# Anthropic's prompt caching: a request reuses, at a fraction of the input
# price, whatever an earlier request marked, if that reappears unchanged at the
# start of its own prompt. The mark is the explicit kind, at the end of what
# the next round sends again; the automatic kind would mark the end of the
# message, which changes every round. Entries are kept an hour, not the
# default 5 minutes (the user's choice, 2026-12-20): a round begins when the
# step before it ends, and a pause for the user's answer or a long build or
# test run can outlast 5 minutes; then everything written so far would be paid
# for again. An hour's entry costs 2x the input price to write instead of
# 1.25x, about 4 cents a run at the sizes seen; in the traced runs up to
# 2026-12-20, 2 of 29 rounds began more than 5 minutes after the round before.
# Each read restarts the hour. Only the orchestrator's own message is marked
# here: a specialist's calls follow each other at once.
CACHE_MARK = {"type": "ephemeral", "ttl": "1h"}

# A message's content as LangChain takes it: one text, or content blocks.
Content = str | list[str | dict[str, Any]]


def orchestrator_message(state: TeamState, limits: Limits, commands_text: str) -> Content:
    """The orchestrator's user message: text blocks that, joined, are the one
    text it reads, laid out so each round reuses the round before from the cache.

    The blocks are in order of how long they stay the same: the request and the
    commands, then one block a report (reports are only ever added), and last
    what changes every round, the limits. The mark goes on the last block the
    next round will send again.
    """
    parts = []
    turns = state.get("turns", [])
    if turns:
        parts.append("<earlier_turns>")
        for i, turn in enumerate(turns, 1):
            parts.append(
                f'<turn n="{i}">\n<request>\n{turn["request"]}\n</request>\n'
                f"<answer>\n{turn['answer']}\n</answer>\n</turn>"
            )
        parts.append("</earlier_turns>")
    parts += [
        f"<request>\n{state['request']}\n</request>",
        f"<commands>\n{commands_text}\n</commands>",
        "<reports>",
    ]
    texts = ["\n\n".join(parts)]
    reports = state.get("reports", [])
    for i, r in enumerate(reports, 1):
        # After a follow-up, each report names the request it was for.
        tag = f' turn="{1 + sum(t["reports_at_end"] < i for t in turns)}"' if turns else ""
        texts.append(
            f'\n\n<report n="{i}" role="{r["role"]}"{tag}>\n'
            f"<brief>\n{r['brief']}\n</brief>\n<result>\n{r['report']}\n</result>\n</report>"
        )
    content: list[dict[str, Any]] = [{"type": "text", "text": text} for text in texts]
    # A forced finish isn't marked: its answer format differs, which discards
    # the cache, and no round follows it to reuse what a mark would write.
    if limits.can_dispatch:
        content[-1]["cache_control"] = dict(CACHE_MARK)

    changing = [
        "\n\n</reports>" if reports else "none yet</reports>",
        f"<rounds_left>{limits.rounds_left}</rounds_left>",
        f"<budget>spent ${limits.spent_usd:.2f} of ${limits.budget_usd:.2f}; "
        f"${limits.money_left:.2f} left</budget>",
    ]
    if limits.rounds_left == 0:
        changing.append("No rounds are left: finish now with the best answer the reports support.")
    elif limits.money_left <= 0:
        changing.append(
            "The budget is spent: finish now with the best answer the reports support, "
            "and say what is still unchecked."
        )
    return [*content, {"type": "text", "text": "\n\n".join(changing)}]


def earlier_batch_note(unapplied: dict, staged: list[str], skipped: list[str]) -> str:
    """What the engineer is told, after its brief, about its batch that wasn't
    applied (``TeamState.unapplied``) and is staged again."""
    note = unapplied["note"]
    changed = ", ".join(skipped)
    not_staged = f"Not staged again, because the project's file changed since: {changed}."
    check = unapplied.get("undone")
    unasked = bool(unapplied.get("unasked"))
    if check:
        written = (
            "It was written without the user being asked"
            if unasked
            else "The user approved it and it was written"
        )
        lines = [
            f"You staged a batch for this work earlier. {written}, "
            f"but the project's check `{check}` then failed with it and passed without it. So "
            "the batch was undone: the project is as it was before your batch."
        ]
        if staged:
            lines.append(
                f"It is staged again: {', '.join(staged)}. `read_file` shows your earlier "
                f"versions. Fix what made `{check}` fail (the brief above says what) and keep "
                "the rest of the batch."
            )
        if skipped:
            lines.append(f"{not_staged} Read each as it is now and make your change to it again.")
    elif unapplied["approved"]:
        cleared = (
            "It was to be written without the user being asked"
            if unasked
            else "The user approved it"
        )
        lines = [
            f"You staged a batch for this work earlier. {cleared}, but none of it "
            "was written, because a file in it had changed on disk by then."
            + (f' Their note: "{note}"' if note else "")
        ]
        if staged:
            keep = "Keep them" if unasked else "The user approved them, so keep them"
            lines.append(
                f"Staged again: {', '.join(staged)}. `read_file` shows your earlier versions. "
                f"{keep} unless the brief above says otherwise."
            )
        if skipped:
            lines.append(f"{not_staged} Read each as it is now and make your change to it again.")
    else:
        lines = [
            "You staged a batch for this work earlier and the user rejected it. "
            + (f'Their note: "{note}"' if note else "They left no note.")
        ]
        if staged:
            lines.append(
                f"It is staged again: {', '.join(staged)}. `read_file` shows your earlier "
                "versions. Revise them to do what the brief above asks. To drop your change to "
                "a file, write its original text back."
            )
        if skipped:
            lines.append(not_staged)
    return "\n".join(["<earlier_batch>", *lines, "</earlier_batch>"])


def review_message(state: TeamState, batch: list[ChangeDict]) -> str:
    """What the reviewer of a staged batch is given: the request, the
    engineer's brief and the diff. Not the engineer's report (see ``REVIEW``)."""
    return (
        f"<request>\n{state['request']}\n</request>\n\n"
        f"<brief>\n{state['brief']}\n</brief>\n\n"
        f"<diff>\n{unified_diff(batch)}</diff>"
    )


def review_text(review: dict) -> str:
    """A batch's review (``TeamState.review``) as the user and the orchestrator read it."""
    verdict, findings = review["verdict"], review["findings"]
    if review["fixed"]:
        start = "The first review found problems and the engineer fixed its batch"
        if not verdict:
            return f"{start}, but the fixed batch was not reviewed: {findings}"
        if verdict == "ok":
            return f"{start}; the second review found no problems.\n\n{findings}"
        return (
            f"{start}; the second review still found problems. A batch gets one fix round, "
            f"so this is as it stands.\n\n{findings}"
        )
    if not verdict:
        return f"The batch was not reviewed: {findings}"
    if verdict == "ok":
        return f"The review found no problems.\n\n{findings}"
    if review["fix"]:
        return (
            f"The review found problems; the engineer is sent to fix its batch first.\n\n{findings}"
        )
    return (
        "The review found problems. They are not fixed: the request's budget is spent."
        f"\n\n{findings}"
    )


def review_fix_note(findings: str, staged: list[str], skipped: list[str]) -> str:
    """What the engineer is told, after its brief, when the review of its batch
    found problems and it is sent to fix them, its batch staged again.

    It is asked to check each finding before acting on it: a reviewer asked
    for problems tends to find some (see ``REVIEW``), and a fix for a mistaken
    finding makes the batch worse.
    """
    again = (
        f"Your batch is staged again: {', '.join(staged)}. `read_file` shows your versions. "
        if staged
        else ""
    )
    lines = [
        "You staged a batch for this brief. Before it is applied, a reviewer who has not "
        "seen your reasoning checked it against the brief, and found problems:",
        "",
        findings,
        "",
        f"{again}Check each finding in the code first. Fix what is wrong and leave the rest "
        "of your batch as it is; if a finding is mistaken, change nothing for it and say why "
        "in your report. Then report on the whole batch as it now stands, as you would for a "
        "new one, and say what you changed for the review.",
    ]
    if skipped:
        lines.append(
            f"Not staged again, because the project's file changed since: {', '.join(skipped)}. "
            "Read each as it is now and make your change to it again."
        )
    return "\n".join(["<review>", *lines, "</review>"])


def project_file(path: str) -> str:
    """A batch's path as the file's path from the project folder, compared as
    the file system does: on Windows the engineer may name a file in another
    case than git has it."""
    return os.path.normcase("/".join(PurePosixPath(path).parts[1:]))


def fingerprint(text: str | None) -> str:
    """Stands for one text of a file, so the run's record of what it wrote
    stays small; a file that doesn't exist has one of its own."""
    if text is None:
        return "absent"
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def mixed_files(state: TeamState, batch: list[ChangeDict]) -> list[str] | None:
    """The batch's files that hold uncommitted changes the run did not make;
    None when git can't say (it can't be asked, or the project is not in git).

    Git is asked now, not when the run began: until 2026-12-20 a file changed
    after that, between two requests or while the run worked, counted as
    clean. A file git reports is the run's own when the text the batch starts
    from is one the run wrote (``wrote``); ``apply`` writes only onto that
    text. Any other uncommitted change is somebody else's: the user's, or
    another program's. Git names a repository inside the project by its
    folder alone, which then covers every file in it.
    """
    if state["revision"]["commit"] is None:
        return None
    uncommitted = commands.uncommitted_files(state["project"])
    if uncommitted is None:
        return None
    held = [os.path.normcase(path).rstrip(os.sep) for path in uncommitted]
    wrote = state.get("wrote", {})
    mixed = []
    for change in batch:
        file = project_file(change["path"])
        reported = any(file == path or file.startswith(path + os.sep) for path in held)
        if reported and fingerprint(change["before"]) not in wrote.get(file, []):
            mixed.append(change["path"])
    return mixed


def why_asked(
    state: TeamState, verdict: str, batch: list[ChangeDict], mixed: list[str] | None
) -> list[str]:
    """What stops a batch from being written without asking the user, in a
    project whose config allows that; empty when nothing does.

    Each is something a wrong "yes" would make hard to take back or to see:
    a batch nobody checked or that its review faulted, a deleted file, and a
    file where git can't show what the run changed, because the project is
    not in git at all or the file holds changes that were not committed and
    are not the run's own (``mixed``, from ``mixed_files``; other files that
    hold such changes don't matter, git shows each file by itself). Git also
    can't show a change to a file it ignores, or to one in a repository inside
    the project (``commands.unseen_by_git``); it is asked about the files
    nothing else has stopped, and when it can't be asked, the user is.
    """
    reasons = []
    if not verdict:
        reasons.append("the batch was not reviewed")
    elif verdict != "ok":
        reasons.append("the review still found problems")
    deleted = [change["path"] for change in batch if change["after"] is None]
    if deleted:
        reasons.append(f"the batch deletes {', '.join(deleted)}")
    if state["revision"]["commit"] is None:
        reasons.append("the project is not in a git repository with a commit")
    elif mixed is None:
        reasons.append("git could not be asked about the batch's files")
    else:
        if mixed:
            reasons.append(
                f"the batch changes {', '.join(mixed)}, "
                "which holds uncommitted changes this run did not make"
            )
        rest = {
            "/".join(PurePosixPath(change["path"]).parts[1:]): change["path"]
            for change in batch
            if change["path"] not in mixed
        }
        unseen = commands.unseen_by_git(state["project"], list(rest)) if rest else {}
        if unseen is None:
            reasons.append("git could not be asked about the batch's files")
        else:
            for why in (commands.IN_ANOTHER_REPOSITORY, commands.IGNORED_BY_GIT):
                files = [rest[file] for file, found in unseen.items() if found == why]
                if files:
                    reasons.append(f"the batch changes {', '.join(files)}, {why}")
    return reasons


def unified_diff(batch: list[ChangeDict]) -> str:
    """One reviewable diff for the whole batch.

    The diff compares lines without their endings, so a line whose ending
    changed but text didn't would be invisible; such files get a warning line.
    """
    out = []
    for change in batch:
        hidden = _hidden_ending_changes(change["before"], change["after"])
        if hidden:
            out.append(f"WARNING {change['path']}: line endings change on {hidden} unchanged lines")
        before = (change["before"] or "").splitlines()
        after = (change["after"] or "").splitlines()
        old = f"a{change['path']}" if change["before"] is not None else "/dev/null"
        new = f"b{change['path']}" if change["after"] is not None else "/dev/null"
        out.extend(difflib.unified_diff(before, after, old, new, lineterm=""))
    return "\n".join(out) + "\n"


def _hidden_ending_changes(before: str | None, after: str | None) -> int:
    if before is None or after is None:
        return 0
    old = before.splitlines(keepends=True)
    new = after.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(
        a=[line.rstrip("\r\n") for line in old], b=[line.rstrip("\r\n") for line in new]
    )
    return sum(
        old[i1 + k] != new[j1 + k]
        for tag, i1, i2, j1, _ in matcher.get_opcodes()
        if tag == "equal"
        for k in range(i2 - i1)
    )


def build(
    model_for: Callable[[str], BaseChatModel] = default_model,
    projects_dir: Path = commands.PROJECTS_DIR,
) -> StateGraph:
    def orchestrator(state: TeamState) -> dict:
        limits = Limits.of(state)
        schema = Decision if limits.can_dispatch else FinalDecision
        model = model_for("orchestrator").with_structured_output(schema, method="json_schema")
        config = commands.find_config(state["project"], projects_dir)
        messages: list[tuple[str, Content]] = [
            ("system", ORCHESTRATOR.prompt),
            ("user", orchestrator_message(state, limits, commands.describe(config))),
        ]
        # An incomplete decision (a step without its brief, say) goes back to
        # the model with the problem named, a few times, before the round fails.
        with get_usage_metadata_callback() as usage:
            for _ in range(1 + MAX_DECISION_FIXES):
                decision = model.invoke(messages)
                if not isinstance(decision, Decision | FinalDecision):
                    raise TypeError(
                        f"orchestrator returned {type(decision).__name__}, not a decision"
                    )
                problem = decision_problem(decision)
                if problem is None:
                    break
                log.info("incomplete decision (%s); asking again", problem)
                messages = [
                    *messages,
                    ("assistant", decision.model_dump_json()),
                    ("user", f"That decision can't be carried out: {problem}. Decide again."),
                ]
            else:
                raise ValueError(f"orchestrator {problem}, {1 + MAX_DECISION_FIXES} times")
        cost = cost_usd(usage.usage_metadata)
        log.info(
            "round=%d next=%s spent=$%.2f reason=%s",
            rounds_used(state) + 1,
            decision.next,
            limits.spent_usd + cost,  # this request so far, the decision's own calls included
            decision.reason,
        )

        update: dict = {"verdict": decision.next, "cost_usd": cost}
        if decision.next == "finish":
            update["answer"] = decision.answer
        elif isinstance(decision, Decision) and decision.next == "tester":
            args = {a.name: a.value for a in decision.args}
            update["command"] = {"name": decision.command, "args": args}
            update["brief"] = f"Run {decision.command} with {args or 'no args'}: {decision.reason}"
        else:
            update["brief"] = decision.brief
        return update

    def next_turn(state: TeamState) -> dict:
        """Start a follow-up: the finished request and its answer become a turn."""
        if not state.get("answer"):
            raise ValueError("a follow-up needs a finished request to follow")
        turn: Turn = {
            "request": state["request"],
            "answer": state["answer"],
            "reports_at_end": len(state.get("reports", [])),
            "cost_at_end": state.get("cost_usd", 0.0),
            "revision": state["revision"],
        }
        log.info("follow-up to turn %d", len(state.get("turns", [])) + 1)
        return {
            "turns": [turn],
            "request": state["follow_up"],
            "follow_up": "",
            "answer": "",
            # A batch that wasn't applied belongs to the request it was made
            # for (the user's decision, 2026-12-18): a new request starts without it.
            "unapplied": {},
            "unasked": [],
        }

    def read_only(role: str):
        spec = READ_ONLY_SPECIALISTS[role]

        def node(state: TeamState) -> dict:
            limit = step_limit(spec)
            private = commands.private_of(state["project"], projects_dir)
            with skill_shelf(spec.skills) as skills:
                agent = read_only_agent(
                    state["project"], model_for(role), spec.prompt, role, limit, skills, private
                )
                text, cost = run_agent(agent, state["brief"], limit)
            report: Report = {"role": role, "brief": state["brief"], "report": text}
            return {"reports": [report], "cost_usd": cost}

        return node

    def engineer_run(
        state: TeamState,
        earlier: list[ChangeDict],
        note: Callable[[list[str], list[str]], str],
    ) -> tuple[str, list[ChangeDict], float]:
        """Run the engineer on the state's brief; return its report, the batch
        it staged, and the cost.

        With an ``earlier`` batch of its own, the engineer starts from that
        batch, staged again, instead of making it anew, and ``note`` (given
        the paths staged again and those that couldn't be) is added to its
        brief.
        """
        with (
            tempfile.TemporaryDirectory(prefix="nexus-staging-") as staging,
            skill_shelf(ENGINEER.skills) as skills,
        ):
            limit = step_limit(ENGINEER)
            agent, backend = staged_engineer(
                state["project"],
                staging,
                model_for("engineer"),
                ENGINEER.prompt,
                limit,
                skills,
                commands.private_of(state["project"], projects_dir),
            )
            message = state["brief"]
            if earlier:
                staged, skipped = backend.restage([Change(**c) for c in earlier])
                message += "\n\n" + note(staged, skipped)
            text, cost = run_agent(agent, message, limit)
            batch: list[ChangeDict] = [
                {"path": c.path, "before": c.before, "after": c.after} for c in backend.changes()
            ]
        files = ", ".join(c["path"] for c in batch) or "none"
        return f"{text}\n\nStaged files: {files}", batch, cost

    def engineer(state: TeamState) -> dict:
        unapplied = state.get("unapplied") or {}
        text, batch, cost = engineer_run(
            state,
            unapplied.get("batch", []),
            lambda staged, skipped: earlier_batch_note(unapplied, staged, skipped),
        )
        report: Report = {"role": "engineer", "brief": state["brief"], "report": text}
        return {
            "reports": [report],
            "pending": batch,
            "review": {},
            "unapplied": {},
            "cost_usd": cost,
        }

    def fix(state: TeamState) -> dict:
        """The engineer once more, on its batch, with what the review found."""
        findings = state["review"]["findings"]
        text, batch, cost = engineer_run(
            state,
            state["pending"],
            lambda staged, skipped: review_fix_note(findings, staged, skipped),
        )
        report: Report = {"role": "fix", "brief": findings, "report": text}
        return {
            "reports": [report],
            "pending": batch,
            "review": {**state["review"], "fixed": True, "fix": False},
            "cost_usd": cost,
        }

    def review(state: TeamState) -> dict:
        """Check the engineer's staged batch before it is applied, and settle
        whether the user is asked about it."""
        batch = state["pending"]
        fixed = bool(state.get("review", {}).get("fixed"))  # the batch has had its fix round
        limits = Limits.of(state)
        verdict, cost = "", 0.0
        failed_tools: list[str] = []
        if limits.money_left <= 0:
            findings = "the request's budget is spent."
        else:
            private = commands.private_of(state["project"], projects_dir)
            limit = step_limit(REVIEW)
            with tempfile.TemporaryDirectory(prefix="nexus-review-") as staging:
                agent, changed = batch_reviewer(
                    state["project"],
                    staging,
                    [Change(**c) for c in batch],
                    model_for("review"),
                    REVIEW.prompt,
                    limit,
                    Review,
                    private,
                )
                if changed:
                    # What the agent would read is no longer the batch.
                    findings = (
                        "these files changed in the project after the batch was staged: "
                        f"{', '.join(changed)}."
                    )
                else:
                    result, notes, cost = run_for_verdict(
                        agent, review_message(state, batch), limit
                    )
                    failed_tools = limit.failed_tools
                    if isinstance(result, Review):
                        verdict = result.verdict
                        findings = "\n\n".join(filter(None, [result.findings.strip(), notes]))
                    else:
                        findings = f"the review ended without a verdict. {notes}".strip()
        # One fix round a batch, and none the request's budget can't pay for.
        fix_next = verdict == "fix" and not fixed and limits.money_left - cost > 0
        # Settled here, once, and saved: apply and the pause only read it.
        project_config = commands.find_config(state["project"], projects_dir)
        allowed = project_config is not None and project_config.changes == "auto"
        # Asked of git here only: a project that asks anyway has no use for it.
        mixed = mixed_files(state, batch) if allowed and not fix_next else None
        reasons = why_asked(state, verdict, batch, mixed) if allowed and not fix_next else []
        if allowed and not fix_next and failed_tools:
            # The review went on without what that call would have shown it.
            reasons.append(f"a tool call failed during the review: {', '.join(failed_tools)}")
        outcome = {
            "verdict": verdict,
            "findings": findings,
            "fixed": fixed,
            "fix": fix_next,
            "unasked": allowed and not fix_next and not reasons,
            "why_asked": "; ".join(reasons),
            "mixed": mixed,
        }
        log.info(
            "review verdict=%s fix=%s unasked=%s", verdict or "none", fix_next, outcome["unasked"]
        )
        report: Report = {"role": "review", "brief": REVIEW_BRIEF, "report": review_text(outcome)}
        return {"reports": [report], "review": outcome, "cost_usd": cost}

    def ask(state: TeamState) -> dict:
        # Nothing but the question happens here, as in approve.
        question = state["brief"]
        answer = ask_answer({"kind": QUESTION, "question": question})
        log.info("the user answered the orchestrator's question")
        report: Report = {
            "role": "ask",
            "brief": question,
            "report": f"The user answered: {answer}",
        }
        return {"reports": [report]}

    def approve(state: TeamState) -> dict:
        # Nothing but the question happens here: on resume LangGraph re-runs
        # this node from the top, and interrupt() returns the user's decision.
        batch = state["pending"]
        # The engineer's own account of the batch as it stands: after a fix
        # round, the fix's report covers the whole batch (review_fix_note).
        engineer_report = next(
            r for r in reversed(state["reports"]) if r["role"] in ("engineer", "fix")
        )
        question = {
            "question": "Apply these changes to the project?",
            "summary": engineer_report["report"],
            "review": review_text(state["review"]),
            "files": [c["path"] for c in batch],
            "diff": unified_diff(batch),
        }
        if state["review"]["why_asked"]:  # the project allows writing without asking
            question["why"] = state["review"]["why_asked"]
        return {"approval": ask_decision(question)}

    def apply(state: TeamState) -> dict:
        batch = state["pending"]
        # Without asking: the saved approval, if any, was for an earlier batch.
        unasked = state["review"]["unasked"]
        approval = {"decision": "approve", "note": ""} if unasked else state["approval"]
        cleared = (
            "The batch was to be applied without asking the user"
            if unasked
            else "The user approved the batch"
        )
        written = False
        if approval["decision"] == "approve":
            # The private list as it is now: it may have grown while the batch waited.
            private = commands.private_of(state["project"], projects_dir)
            changes = [Change(**c) for c in batch]
            # Before writing: the folders this will create, so an undo can remove them.
            # (A resume of this step after a crash that had already written
            # finds them made, and an undo then leaves them, empty.)
            folders = new_folders(state["project"], changes)
            applied, conflicts = apply_changes(state["project"], changes, private)
            written = not conflicts
            if conflicts:
                text = (
                    f"{cleared}, but nothing was written to the project, "
                    f"because these files changed on disk after staging: {', '.join(conflicts)}. "
                    "A batch is applied whole or not at all. The batch is kept: an engineer "
                    "sent now starts from it, staged again except for those files."
                )
            elif unasked:
                text = (
                    'Applied without asking the user (the project sets changes = "auto" and '
                    f"the review found no problems): {', '.join(applied)}."
                )
            else:
                text = f"The user approved the batch. Applied: {', '.join(applied) or 'none'}."
            log.info("applied=%d conflicts=%d unasked=%s", len(applied), len(conflicts), unasked)
        else:
            text = "The user rejected the batch; nothing was written to the project."
            log.info("rejected batch of %d files", len(batch))
        if approval.get("note"):
            text += f" Their note: {approval['note']}"
        report: Report = {
            "role": "apply" if unasked else "user",
            "brief": (
                "Apply the reviewed batch without asking the user"
                if unasked
                else "Approve the engineer's changes?"
            ),
            "report": text,
        }
        update: dict = {"reports": [report], "pending": []}
        if written:
            update["applied"] = {"batch": batch, "folders": folders, "unasked": unasked}
            if unasked:
                update["unasked"] = [*state.get("unasked", []), [c["path"] for c in batch]]
            # The texts just written are the run's own from here on, except in a
            # file that also holds somebody else's uncommitted change: that file
            # keeps asking, approved or not. Where the review did not look that
            # up, nothing is recorded, and a later batch asks about the file.
            mixed = state["review"].get("mixed")
            if mixed is not None:
                wrote = {file: list(texts) for file, texts in state.get("wrote", {}).items()}
                for change in batch:
                    if change["path"] not in mixed:
                        texts = wrote.setdefault(project_file(change["path"]), [])
                        if fingerprint(change["after"]) not in texts:
                            texts.append(fingerprint(change["after"]))
                update["wrote"] = wrote
        else:
            update["unapplied"] = {
                "batch": batch,
                "note": approval.get("note", ""),
                "approved": approval["decision"] == "approve",
                "unasked": unasked,
            }
        return {**update, "verdict": APPLIED if written else NOT_APPLIED}

    def tester(state: TeamState, config: RunnableConfig) -> dict:
        """Check the orchestrator's command and fill it in; nothing runs yet."""
        name, args = state["command"]["name"], state["command"]["args"]
        thread_id = config.get("configurable", {}).get("thread_id", "no-thread")
        stem = commands.log_stem(thread_id, len(state.get("reports", [])) + 1, name)
        try:
            project_config = commands.find_config(state["project"], projects_dir)
            prepared = commands.prepare(project_config, state["project"], name, args, stem)
        except commands.CommandError as exc:
            log.info("command refused: %s", exc)
            report: Report = {
                "role": "tester",
                "brief": state["brief"],
                "report": f"Not run: {exc}.",
            }
            return {"reports": [report], "prepared": {}}
        return {"prepared": asdict(prepared)}

    def approve_command(state: TeamState) -> dict:
        prepared = commands.Prepared(**state["prepared"])
        question = {
            "question": "Run this command?",
            "summary": state["brief"],
            "command": (
                f"{prepared.display()}\n\n"
                f"in {prepared.cwd}, time limit {prepared.timeout} s, log {prepared.log_file}"
            ),
        }
        approval = ask_decision(question)
        if approval["decision"] == "approve":
            return {"approval": approval}
        text = f"The user rejected running {prepared.name}; it did not run."
        if approval["note"]:
            text += f" Their note: {approval['note']}"
        report: Report = {"role": "user", "brief": "Run this command?", "report": text}
        return {"approval": approval, "reports": [report], "prepared": {}}

    def run_command(state: TeamState) -> dict:
        text, _ = run_and_summarize(commands.Prepared(**state["prepared"]), state["project"])
        report: Report = {"role": "tester", "brief": state["brief"], "report": text}
        return {"reports": [report], "prepared": {}}

    def verify(state: TeamState, config: RunnableConfig) -> dict:
        """Run the project's verify commands after a batch was written.

        In order, without asking (listing them in the project's config is the
        user's approval), stopping at the first that fails or can't run. One
        that ran and failed sends the run on to ``undo``.
        """
        project_config = commands.find_config(state["project"], projects_dir)
        failed = ""
        reports: list[Report] = []
        for name in project_config.verify if project_config else []:
            n = len(state.get("reports", [])) + len(reports) + 1
            text, result, log_file = run_check(state, config, name, n)
            brief = f"Run automatically after the change was applied: {name}"
            reports.append({"role": "verify", "brief": brief, "report": text})
            if result != PASSED:
                failed = name if result == FAILED else ""
                break
        if failed:
            return {"reports": reports, "undo": {"check": failed, "log": log_file}}
        return {"reports": reports, "undo": {}, "applied": {}}

    def run_check(
        state: TeamState,
        config: RunnableConfig,
        name: str,
        n: int,
        against: commands.OtherRun | None = None,
    ) -> tuple[str, str, str]:
        """Run one verify command, as report number ``n`` of the run; return
        its report, how it ended (PASSED, FAILED or NO_RESULT) and its log
        file ("" when it never ran). ``against``: see ``commands.summarize``."""
        project_config = commands.find_config(state["project"], projects_dir)
        thread_id = config.get("configurable", {}).get("thread_id", "no-thread")
        try:
            stem = commands.log_stem(thread_id, n, name)
            prepared = commands.prepare(project_config, state["project"], name, {}, stem)
        except commands.CommandError as exc:
            return f"Not run: {exc}.", NO_RESULT, ""
        return (*run_and_summarize(prepared, state["project"], against), prepared.log_file)

    def no_longer_held(state: TeamState) -> dict:
        """The update that takes the batch in ``applied`` off the list of what
        the request wrote without asking: the project no longer holds it."""
        if not state["applied"]["unasked"]:
            return {}
        return {"unasked": state.get("unasked", [])[:-1]}

    def undo(state: TeamState) -> dict:
        """Put the written batch back, after a verify command failed with it."""
        check, applied = state["undo"]["check"], state["applied"]
        changes = [Change(**c) for c in applied["batch"]]
        start = f"`{check}` failed with the batch in the project"
        try:
            # The private list as it is now, as in apply.
            private = commands.private_of(state["project"], projects_dir)
            restored, conflicts = undo_changes(
                state["project"], changes, applied["folders"], private
            )
        except PathRefused as exc:
            restored, conflicts = [], []
            text = (
                f"{start}, but the batch was not undone: {exc}. Nothing was put back; "
                "the project holds the batch."
            )
        else:
            if conflicts:
                text = (
                    f"{start}, but the batch was not undone: these files no longer hold what "
                    "the batch wrote, and putting them back would lose what changed them: "
                    f"{', '.join(conflicts)}. Nothing was put back; the project holds the "
                    "batch and those changes."
                )
            else:
                are = "is" if len(restored) == 1 else "are"
                text = (
                    f"{start}, so the batch was undone: {', '.join(restored)} {are} as "
                    f"{'it was' if len(restored) == 1 else 'they were'} before the batch. "
                    f"`{check}` now runs again, on the project without the batch."
                )
        log.info("undo after %s: restored=%d conflicts=%d", check, len(restored), len(conflicts))
        report: Report = {
            "role": "verify",
            "brief": f"Undo the change, because {check} failed with it",
            "report": text,
        }
        if restored:
            return {"reports": [report], "verdict": UNDONE}
        return {"reports": [report], "applied": {}, "undo": {}, "verdict": NOT_UNDONE}

    def recheck(state: TeamState, config: RunnableConfig) -> dict:
        """Run the failed verify command once more, on the project without the batch."""
        check = state["undo"]["check"]
        # The report says what differs from the run that failed with the batch,
        # in place of the same errors a second time.
        with_batch = commands.OtherRun(state["undo"]["log"], "without the batch", "with the batch")
        n = len(state.get("reports", [])) + 1
        text, result, _ = run_check(state, config, check, n, with_batch)
        brief = f"Run again without the change: {check}"
        if result != PASSED:
            # Only a pass without the batch shows that the batch broke it.
            report: Report = {"role": "verify", "brief": brief, "report": text}
            return {
                "reports": [report],
                "undo": {"check": check, "again": result},
                "verdict": NOT_SHOWN,
            }
        text += (
            f"\n\n`{check}` passes without the batch, so the batch is what broke it. The "
            "batch stays undone: the project is as it was before it. The batch is kept: an "
            "engineer sent now starts from it, staged again."
        )
        report = {"role": "verify", "brief": brief, "report": text}
        applied = state["applied"]
        kept = {
            "batch": applied["batch"],
            "note": "",
            "approved": True,
            "unasked": applied["unasked"],
            "undone": check,
        }
        return {
            "reports": [report],
            "unapplied": kept,
            "applied": {},
            "undo": {},
            **no_longer_held(state),
            "verdict": BATCH_BROKE_IT,
        }

    def reapply(state: TeamState) -> dict:
        """Write the batch again: the command did not pass without it either."""
        check, again = state["undo"]["check"], state["undo"]["again"]
        batch, unasked = state["applied"]["batch"], state["applied"]["unasked"]
        if again == FAILED:
            start = (
                f"`{check}` fails without the batch too, so it was failing before this "
                "change; whether the batch adds errors of its own shows in the two reports "
                "above (the second sets their error lines against each other, where both "
                "runs printed some)."
            )
        else:
            start = (
                f"`{check}` gave no result without the batch (see the report before this "
                "one), so nothing shows that the batch broke it."
            )
        private = commands.private_of(state["project"], projects_dir)
        written, conflicts = apply_changes(state["project"], [Change(**c) for c in batch], private)
        update: dict = {"applied": {}, "undo": {}}
        if conflicts:
            text = (
                f"{start} But the batch could not be written again, because these files "
                f"changed in the meantime: {', '.join(conflicts)}. Nothing was written. The "
                "batch is kept: an engineer sent now starts from it, staged again except for "
                "those files."
            )
            update["unapplied"] = {
                "batch": batch,
                "note": "",
                "approved": True,
                "unasked": unasked,
            }
            update.update(no_longer_held(state))
        else:
            as_cleared = "" if unasked else ", as the user approved it"
            text = f"{start} The batch is written again{as_cleared}: {', '.join(written)}."
        log.info("reapply after %s: written=%d conflicts=%d", check, len(written), len(conflicts))
        report: Report = {
            "role": "verify",
            "brief": "Write the change again",
            "report": text,
        }
        return {**update, "reports": [report]}

    graph = StateGraph(TeamState, input_schema=TeamInput)
    # No graph-level retries on model-driven nodes, so a failure never silently
    # repeats paid work. The SDK retries each API call.
    graph.add_node("orchestrator", orchestrator)
    for role in READ_ONLY_SPECIALISTS:
        graph.add_node(role, read_only(role))
        graph.add_edge(role, "orchestrator")
    graph.add_node("engineer", engineer)
    graph.add_node("approve", approve)
    graph.add_node("apply", apply)
    graph.add_node("next_turn", next_turn)
    graph.add_node("begin", begin)
    graph.add_conditional_edges(
        START,
        lambda state: "next_turn" if state.get("follow_up") else "begin",
        ["next_turn", "begin"],
    )
    graph.add_edge("next_turn", "begin")
    graph.add_edge("begin", "orchestrator")
    graph.add_conditional_edges(
        "orchestrator",
        lambda state: state["verdict"],
        {**{role: role for role in SPECIALISTS}, "tester": "tester", "ask": "ask", "finish": END},
    )
    graph.add_node("ask", ask)
    graph.add_edge("ask", "orchestrator")
    # A model-driven node like the specialists: not retried.
    graph.add_node("review", review)
    graph.add_conditional_edges(
        "engineer",
        lambda state: "review" if state.get("pending") else "orchestrator",
        ["review", "orchestrator"],
    )
    graph.add_node("fix", fix)
    graph.add_conditional_edges("review", after_review, ["fix", "approve", "apply"])
    graph.add_conditional_edges(
        "fix",
        lambda state: "review" if state.get("pending") else "orchestrator",
        ["review", "orchestrator"],
    )
    graph.add_edge("approve", "apply")
    graph.add_conditional_edges(
        "apply",
        lambda state: "verify" if state["verdict"] == APPLIED else "orchestrator",
        ["verify", "orchestrator"],
    )
    # Not retried, like run_command; a resume after a crash runs it again.
    graph.add_node("verify", verify)
    graph.add_conditional_edges(
        "verify",
        lambda state: "undo" if state.get("undo") else "orchestrator",
        ["undo", "orchestrator"],
    )
    # Each its own step: what one did is saved before the next starts, and
    # each can be run again after a crash (putting back, or writing, a file
    # that is already as wanted changes nothing).
    graph.add_node("undo", undo)
    graph.add_node("recheck", recheck)
    graph.add_node("reapply", reapply)
    graph.add_conditional_edges(
        "undo",
        lambda state: "recheck" if state["verdict"] == UNDONE else "orchestrator",
        ["recheck", "orchestrator"],
    )
    graph.add_conditional_edges(
        "recheck",
        lambda state: "orchestrator" if state["verdict"] == BATCH_BROKE_IT else "reapply",
        ["orchestrator", "reapply"],
    )
    graph.add_edge("reapply", "orchestrator")
    graph.add_node("tester", tester)
    graph.add_node("approve_command", approve_command)
    # Never retried: a command's failure is its result, not an error to repeat.
    # If nexus itself dies mid-run, nexus.resume runs the approved command again.
    graph.add_node("run_command", run_command)
    graph.add_conditional_edges(
        "tester", after_tester, ["approve_command", "run_command", "orchestrator"]
    )
    graph.add_conditional_edges(
        "approve_command",
        lambda state: "run_command" if state.get("prepared") else "orchestrator",
        ["run_command", "orchestrator"],
    )
    graph.add_edge("run_command", "orchestrator")
    return graph


# Times an incomplete decision is sent back before the round fails, so a round
# makes at most 1 + MAX_DECISION_FIXES orchestrator calls.
MAX_DECISION_FIXES = 2


def decision_problem(decision: Decision | FinalDecision) -> str | None:
    """What makes a decision impossible to carry out, or None if it is complete."""
    if decision.next == "finish":
        return None if decision.answer.strip() else "finished without an answer"
    if isinstance(decision, Decision) and decision.next == "tester":
        return None if decision.command.strip() else "chose tester without a command"
    if decision.next == "ask":
        return None if decision.brief.strip() else "chose ask without a question"
    return None if decision.brief.strip() else f"chose {decision.next} without a brief"


def ask_decision(question: dict) -> dict:
    """Pause until the user answers approve or reject; ask again on anything else.

    A malformed answer must not fail the node: LangGraph would replay that same
    answer on every resume, and the run could never continue. Each repeated
    question is a new interrupt, so the next resume answers that one.
    """
    asked = question
    while True:
        answer = interrupt(asked)
        if isinstance(answer, dict) and answer.get("decision") in ("approve", "reject"):
            return {"decision": answer["decision"], "note": str(answer.get("note") or "")}
        asked = {
            **question,
            "question": f"{question['question']} (answer approve or reject; got {answer!r})",
        }


def ask_answer(question: dict) -> str:
    """Pause until the user answers in words; ask again on anything else, for
    the reason ``ask_decision`` does. ``nexus.resume --message`` sends
    ``{"answer": <the message>}``."""
    asked = question
    while True:
        answer = interrupt(asked)
        words = answer.get("answer") if isinstance(answer, dict) else None
        if isinstance(words, str) and words.strip():
            return words.strip()
        asked = {
            **question,
            "question": f"{question['question']} (answer in words; got {answer!r})",
        }


def run_and_summarize(
    prepared: commands.Prepared, project: str, against: commands.OtherRun | None = None
) -> tuple[str, str]:
    """Run a checked command; return its report and how it ended: PASSED,
    FAILED (it ran to an end and did not pass), or NO_RESULT (it could not
    start, or ran out of time). ``against``: see ``commands.summarize``."""
    log.info("running %s (time limit %d s)", prepared.name, prepared.timeout)
    before = commands.git_snapshot(project)
    try:
        outcome = commands.run_prepared(prepared)
    except OSError as exc:
        return f"Command {prepared.name} could not start: {exc}", NO_RESULT
    changed = commands.changed_between(before, commands.git_snapshot(project))
    log.info("%s exit=%s in %.0f s", prepared.name, outcome.exit_code, outcome.seconds)
    if commands.passed(prepared, outcome):
        result = PASSED
    else:
        result = NO_RESULT if outcome.exit_code is None else FAILED
    return commands.summarize(prepared, outcome, changed, against), result


def after_review(state: TeamState) -> str:
    review = state["review"]
    if review["fix"]:
        return "fix"
    return "apply" if review["unasked"] else "approve"  # settled by the review step


def after_tester(state: TeamState) -> str:
    prepared = state.get("prepared")
    if not prepared:
        return "orchestrator"  # refused; the report says why
    return "run_command" if prepared["approval"] == "auto" else "approve_command"


graph = build().compile(name="team")
