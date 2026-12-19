"""Answer an engineering request with an orchestrator and specialist roles.

    START -> begin -> orchestrator
             orchestrator -+- scout ---------------------------------------+
               ^           +- reviewer ------------------------------------+
               |           +- engineer -+- (no changes) -------------------+
               |           |            +- approve -> apply -+- (no write) +
               |           |                                 +- verify ----+
               |           +- tester ---+- (bad command) ------------------+
               |           |            +- approve_command -+- (rejected) -+
               |           |            |                   +- run_command +
               |           |            +- (auto) -> run_command ----------+
               +-----------+--------------- reports back <-----------------+
                           +- finish -> END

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

Every request starts at ``begin``, which records the commit the project is at
and whether it also holds uncommitted changes (``Revision``): a request can be
run again later, as a test case, only from the commit it ran on.

Scout and reviewer are read-only Deep Agents (``nexus.agents.read_only_agent``).
The engineer's writes are staged (``nexus.staging``): when it is done, the run
pauses at ``approve`` and shows the whole batch as one diff. The user approves
(``apply`` writes it to the project, or none of it if a file changed on disk since) or
rejects with a note; either way the outcome goes back to the orchestrator as a
report from "user". A batch that wasn't applied (rejected, or approved when a
file had changed on disk) is kept in ``unapplied`` and staged again for the
next engineer dispatch of the same request, which starts from it instead of
from nothing; a follow-up request starts without it.
After an approval, ``verify`` runs the project's ``verify`` commands (a
compile, say) in order without asking, stopping at the first failure; they
report as "verify" and don't use up rounds. Specialists see only
their brief; the orchestrator sees every brief and report. Each specialist
also gets the skills on its ``Role`` (``nexus.agents.skill_shelf``).

The tester is not a model: the orchestrator names one of the project's
configured commands (``nexus.commands``, ``projects/<name>.toml``) and its
param values; ``tester`` checks them, the run pauses at ``approve_command``
unless the command is set to ``approval = "auto"``, and ``run_command`` runs it
and reports a summary (errors, failed tests, files it changed, output tail).
"""

import difflib
import functools
import logging
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from operator import add
from pathlib import Path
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
    existing_dir,
    read_only_agent,
    run_agent,
    skill_shelf,
    staged_engineer,
)
from nexus.models import DEFAULT_MODEL, cost_usd, make_model
from nexus.run import NEXUS_ROOT
from nexus.staging import Change, apply_changes
from nexus.state import BaseState

log = logging.getLogger("nexus.team")

DEFAULT_MAX_ROUNDS = 6
# US dollars one request may spend (the user's choice, 2026-10-07; a follow-up
# is a new request, 2026-10-08). Checked before each round, so a request can go
# over by at most the round that crossed it, which its specialist's step limit
# bounds.
DEFAULT_BUDGET_USD = 2.0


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
answer makes non-trivial claims, or after a non-trivial change was applied.
- engineer: changes the project. Use it only when the request asks for a \
change. Its edits are staged and shown to the user as one batch; the user \
approves (it is applied to the project) or rejects it with a note. You then \
get the outcome as a report from "user". The engineer cannot run builds or tests.
- tester: runs one of the project's commands listed under <commands> (builds, \
tests) and reports the result: errors, failed tests, files the command changed, \
and the end of its output. Set `command` to its name and `args` to values for \
its params (each must match the param's pattern; leave out a param to use its \
default or skip it). Only the listed commands exist. The user may have to \
approve the run, and may reject it with a note. Commands listed as run \
automatically after each approved change need no tester round: their results \
arrive as reports from "verify".
- finish: you write the final answer to the user.

Follow-ups: when <earlier_turns> is present, the user is continuing a \
conversation with you: <request> is their new message and may refer to your \
earlier answers (approving a plan you proposed, say). Each report names the \
turn it was for. Reports from earlier turns are still evidence, but files \
changed by approved batches since then may differ from what those reports saw.

Limits: <rounds_left> is how many more steps you may take for this request, \
and <budget> what this request has spent and has left, in US dollars. When either runs out, only \
finish is offered, so plan to answer within them.

How to decide:
- Scale effort to the request. A narrow factual question: one scout round, then \
finish. A broad or high-stakes question: scout (again if a report leaves a \
gap), then reviewer on your draft, then finish. A change: scout first unless \
the request already names exactly what to change, then engineer.
- After an approved change, read the "verify" reports; don't run those \
commands again. If no "verify" report came, check the change with the \
tester's fastest build command when one exists. If a check fails because of \
the change, send the engineer a brief with the exact errors; if it fails for \
another reason (environment, time limit, unrelated failures), don't loop: \
report it in the answer. Send the reviewer to check a non-trivial change.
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
- If an approved batch was not applied because files changed on disk, send the \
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
before any change, or the work needs a choice only the user can make, end with \
the plan as numbered steps and the open decisions as numbered questions, each \
with your recommendation. The user replies with a follow-up message, so don't \
say you are waiting, and don't promise what you will do if they agree.

Fields: `next`; `reason` (one sentence: why this step; the user sees it when \
asked to approve a command); `brief` (the task when next is scout, reviewer or \
engineer, otherwise ""); `command` and `args` (when next is tester, otherwise \
"" and []); `answer` (the final answer when next is finish, otherwise "").""",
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
- You cannot run commands, builds or tests; after the user approves your \
batch, the project's checks (such as a compile) run automatically.

Report, file by file, what you changed and why; anything you were unsure \
about; and how to verify the change (what to build or test).""",
)

# What apply reports to the route after it: only a written batch is verified.
APPLIED, NOT_APPLIED = "applied", "not_applied"

SPECIALISTS = [*READ_ONLY_SPECIALISTS, "engineer"]  # the roles that run a model
Step = Literal["scout", "reviewer", "engineer", "tester", "finish"]


class CommandArg(BaseModel):
    name: str = Field(description="A param of the chosen command.")
    value: str


class Decision(BaseModel):
    next: Step
    reason: str
    brief: str = Field(description="The specialist's task; empty for tester and finish.")
    command: str = Field(description="The command to run when next is tester; otherwise empty.")
    args: list[CommandArg] = Field(description="Param values for the command; otherwise empty.")
    answer: str = Field(description="The final answer; empty unless next is finish.")


class FinalDecision(BaseModel):
    """The only schema offered once no rounds are left."""

    next: Literal["finish"]
    reason: str
    brief: str = Field(description="Always empty.")
    answer: str = Field(description="The final answer.")


class Report(TypedDict):
    role: str  # a specialist, or "user" for an approval outcome
    brief: str
    report: str


class ChangeDict(TypedDict):
    path: str
    before: str | None
    after: str | None


class Revision(TypedDict):
    """Where the project, and nexus itself, stood when a request began.

    A commit is None when the folder isn't a git repository (or has no commit
    yet). ``dirty``: git reported changes that were not committed, so the
    commit alone doesn't reproduce what the request ran on.
    """

    commit: str | None
    dirty: bool
    nexus_commit: str | None
    nexus_dirty: bool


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
    max_rounds: NotRequired[Annotated[int, Field(ge=0, le=10)]]
    max_cost_usd: NotRequired[Annotated[float, Field(gt=0, le=20)]]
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
    # The last batch the user decided on that wasn't applied: rejected, or
    # approved when a file had changed on disk. With their note:
    # {"batch": [...], "note": str, "approved": bool}. Staged again for the next
    # engineer dispatch, then cleared; also cleared when a follow-up request starts.
    unapplied: dict
    approval: dict  # {"decision": "approve" | "reject", "note": str}
    command: dict  # the orchestrator's pick for the tester: {"name": str, "args": {...}}
    prepared: dict  # that command checked and filled in (commands.Prepared), awaiting its run
    answer: str


def role_spec(role: str) -> Role:
    if role == "orchestrator":
        return ORCHESTRATOR
    if role == "engineer":
        return ENGINEER
    return READ_ONLY_SPECIALISTS[role]


def step_limit(spec: Role) -> StepLimit:
    """A fresh step limit for one dispatch of a specialist."""
    if spec.max_model_calls is None:
        raise ValueError("this role has no step limit")
    return StepLimit(spec.max_model_calls)


def default_model(role: str) -> BaseChatModel:
    spec = role_spec(role)
    return make_model(spec.model, effort=spec.effort)


@functools.cache
def nexus_revision() -> tuple[str | None, bool]:
    """nexus's own commit, read once: a process runs the code it loaded."""
    return commands.git_revision(NEXUS_ROOT)


def revision_of(project: str) -> Revision:
    commit, dirty = commands.git_revision(project)
    nexus_commit, nexus_dirty = nexus_revision()
    return {
        "commit": commit,
        "dirty": dirty,
        "nexus_commit": nexus_commit,
        "nexus_dirty": nexus_dirty,
    }


def turn_start(state: TeamState) -> tuple[int, float]:
    """The run's report count and cost when the current request began."""
    turns = state.get("turns", [])
    return (turns[-1]["reports_at_end"], turns[-1]["cost_at_end"]) if turns else (0, 0.0)


def rounds_used(state: TeamState) -> int:
    """Dispatches the orchestrator chose for the current request; approval
    outcomes and verify runs don't count."""
    reports = state.get("reports", [])[turn_start(state)[0] :]
    return sum(1 for r in reports if r["role"] not in ("user", "verify"))


@dataclass(frozen=True)
class Limits:
    """What the current request may still do: rounds and money."""

    rounds_left: int
    spent_usd: float
    budget_usd: float

    @classmethod
    def of(cls, state: TeamState) -> "Limits":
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
# message, which changes every round. Entries live 5 minutes, the default: in
# the traced runs up to 2026-12-19, 23 of 25 rounds began within 5 minutes of
# the round before, and the 1-hour kind costs more to write.
CACHE_MARK = {"type": "ephemeral"}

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
    if unapplied["approved"]:
        lines = [
            "You staged a batch for this work earlier. The user approved it, but none of it "
            "was written, because a file in it had changed on disk by then."
            + (f' Their note: "{note}"' if note else "")
        ]
        if staged:
            lines.append(
                f"Staged again: {', '.join(staged)}. `read_file` shows your earlier versions. "
                "The user approved them, so keep them unless the brief above says otherwise."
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
        log.info(
            "round=%d next=%s spent=$%.2f reason=%s",
            rounds_used(state) + 1,
            decision.next,
            limits.spent_usd,
            decision.reason,
        )

        update: dict = {"verdict": decision.next, "cost_usd": cost_usd(usage.usage_metadata)}
        if decision.next == "finish":
            update["answer"] = decision.answer
        elif isinstance(decision, Decision) and decision.next == "tester":
            args = {a.name: a.value for a in decision.args}
            update["command"] = {"name": decision.command, "args": args}
            update["brief"] = f"Run {decision.command} with {args or 'no args'}: {decision.reason}"
        else:
            update["brief"] = decision.brief
        return update

    def begin(state: TeamState) -> dict:
        """Record where the project stands as the request starts. Read once:
        a resume doesn't pass through here again."""
        revision = revision_of(state["project"])
        if revision["commit"] is None:
            log.info("project has no git commit; none recorded for this request")
        elif revision["dirty"]:
            log.warning(
                "project is at commit %s with uncommitted changes: "
                "the commit alone doesn't reproduce what this request runs on",
                revision["commit"],
            )
        else:
            log.info("project is at commit %s", revision["commit"])
        return {"revision": revision}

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
        }

    def read_only(role: str):
        spec = READ_ONLY_SPECIALISTS[role]

        def node(state: TeamState) -> dict:
            limit = step_limit(spec)
            with skill_shelf(spec.skills) as skills:
                agent = read_only_agent(
                    state["project"], model_for(role), spec.prompt, role, limit, skills
                )
                text, cost = run_agent(agent, state["brief"], limit)
            report: Report = {"role": role, "brief": state["brief"], "report": text}
            return {"reports": [report], "cost_usd": cost}

        return node

    def engineer(state: TeamState) -> dict:
        with (
            tempfile.TemporaryDirectory(prefix="nexus-staging-") as staging,
            skill_shelf(ENGINEER.skills) as skills,
        ):
            limit = step_limit(ENGINEER)
            agent, backend = staged_engineer(
                state["project"], staging, model_for("engineer"), ENGINEER.prompt, limit, skills
            )
            message = state["brief"]
            unapplied = state.get("unapplied")
            if unapplied:
                # The engineer starts from its earlier batch instead of making it anew.
                staged, skipped = backend.restage([Change(**c) for c in unapplied["batch"]])
                message += "\n\n" + earlier_batch_note(unapplied, staged, skipped)
            text, cost = run_agent(agent, message, limit)
            batch = [asdict(change) for change in backend.changes()]
        files = ", ".join(c["path"] for c in batch) or "none"
        report: Report = {
            "role": "engineer",
            "brief": state["brief"],
            "report": f"{text}\n\nStaged files: {files}",
        }
        return {"reports": [report], "pending": batch, "unapplied": {}, "cost_usd": cost}

    def approve(state: TeamState) -> dict:
        # Nothing but the question happens here: on resume LangGraph re-runs
        # this node from the top, and interrupt() returns the user's decision.
        batch = state["pending"]
        question = {
            "question": "Apply these changes to the project?",
            "summary": state["reports"][-1]["report"],
            "files": [c["path"] for c in batch],
            "diff": unified_diff(batch),
        }
        return {"approval": ask_decision(question)}

    def apply(state: TeamState) -> dict:
        batch = state["pending"]
        approval = state["approval"]
        written = False
        if approval["decision"] == "approve":
            applied, conflicts = apply_changes(state["project"], [Change(**c) for c in batch])
            written = not conflicts
            if conflicts:
                text = (
                    "The user approved the batch, but nothing was written to the project, "
                    f"because these files changed on disk after staging: {', '.join(conflicts)}. "
                    "A batch is applied whole or not at all. The batch is kept: an engineer "
                    "sent now starts from it, staged again except for those files."
                )
            else:
                text = f"The user approved the batch. Applied: {', '.join(applied) or 'none'}."
            log.info("applied=%d conflicts=%d", len(applied), len(conflicts))
        else:
            text = "The user rejected the batch; nothing was written to the project."
            log.info("rejected batch of %d files", len(batch))
        if approval.get("note"):
            text += f" Their note: {approval['note']}"
        report: Report = {
            "role": "user",
            "brief": "Approve the engineer's changes?",
            "report": text,
        }
        update: dict = {"reports": [report], "pending": []}
        if not written:
            update["unapplied"] = {
                "batch": batch,
                "note": approval.get("note", ""),
                "approved": approval["decision"] == "approve",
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
        """Run the project's verify commands after an approved batch.

        In order, without asking (listing them in the project's config is the
        user's approval), stopping at the first that fails or can't run.
        """
        project_config = commands.find_config(state["project"], projects_dir)
        thread_id = config.get("configurable", {}).get("thread_id", "no-thread")
        n = len(state.get("reports", []))
        reports: list[Report] = []
        for name in project_config.verify if project_config else []:
            n += 1
            try:
                stem = commands.log_stem(thread_id, n, name)
                prepared = commands.prepare(project_config, state["project"], name, {}, stem)
            except commands.CommandError as exc:
                text, ok = f"Not run: {exc}.", False
            else:
                text, ok = run_and_summarize(prepared, state["project"])
            brief = f"Run automatically after the approved change: {name}"
            reports.append({"role": "verify", "brief": brief, "report": text})
            if not ok:
                break
        return {"reports": reports}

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
        {**{role: role for role in SPECIALISTS}, "tester": "tester", "finish": END},
    )
    graph.add_conditional_edges(
        "engineer",
        lambda state: "approve" if state.get("pending") else "orchestrator",
        ["approve", "orchestrator"],
    )
    graph.add_edge("approve", "apply")
    graph.add_conditional_edges(
        "apply",
        lambda state: "verify" if state["verdict"] == APPLIED else "orchestrator",
        ["verify", "orchestrator"],
    )
    # Not retried, like run_command; a resume after a crash runs it again.
    graph.add_node("verify", verify)
    graph.add_edge("verify", "orchestrator")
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


def run_and_summarize(prepared: commands.Prepared, project: str) -> tuple[str, bool]:
    """Run a checked command; return its report and whether it passed."""
    log.info("running %s (time limit %d s)", prepared.name, prepared.timeout)
    before = commands.git_snapshot(project)
    try:
        outcome = commands.run_prepared(prepared)
    except OSError as exc:
        return f"Command {prepared.name} could not start: {exc}", False
    changed = commands.changed_between(before, commands.git_snapshot(project))
    log.info("%s exit=%s in %.0f s", prepared.name, outcome.exit_code, outcome.seconds)
    return commands.summarize(prepared, outcome, changed), commands.passed(prepared, outcome)


def after_tester(state: TeamState) -> str:
    prepared = state.get("prepared")
    if not prepared:
        return "orchestrator"  # refused; the report says why
    return "run_command" if prepared["approval"] == "auto" else "approve_command"


graph = build().compile(name="team")
