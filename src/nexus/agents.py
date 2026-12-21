"""Building blocks shared by nexus's Deep Agents."""

import logging
import shutil
import tempfile
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from deepagents import (
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware import FilesystemMiddleware
from deepagents.middleware.filesystem import FsToolName
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelCallLimitMiddleware,
    ModelRequest,
    ToolCallRequest,
    ToolErrorMiddleware,
    hook_config,
)
from langchain.agents.structured_output import ProviderStrategy, StructuredOutputValidationError
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.runtime import Runtime

from nexus.models import cost_usd
from nexus.project_fs import Private, ProjectFiles
from nexus.staging import Change, StagedBackend

log = logging.getLogger("nexus.agents")

# Deep Agents' file tools, by agent. An agent gets only the ones listed, the
# documented way: an allowlist on ``FilesystemMiddleware`` (``file_tools``).
# ``execute``, the shell, is on neither list.
READ_TOOLS: list[FsToolName] = ["ls", "read_file", "glob", "grep"]
ENGINEER_TOOLS: list[FsToolName] = [*READ_TOOLS, "write_file", "edit_file", "delete"]

# Deep Agents also gives an agent a `task` tool, which starts a sub-agent.
# nexus's orchestrator already delegates, and a second layer under a specialist
# would make model calls that no step limit counts (a sub-agent doesn't inherit
# the agent's middleware). The documented way to run without it: switch off the
# default sub-agent on the harness profile, and pass no `subagents`. A profile
# belongs to a model provider, for the whole process, not to one agent. So
# these are the providers of the models nexus's agents run on, and `built`
# checks every agent: on a model from another provider the tool would be back.
MODEL_PROVIDERS = ("anthropic",)
for _provider in MODEL_PROVIDERS:
    register_harness_profile(
        _provider,
        HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
    )

# The project's own agent instructions, loaded as memory when present, so nexus
# itself carries nothing project-specific.
MEMORY_FILES = ["/AGENTS.md", "/CLAUDE.md"]

# Deep Agents writes its own files (oversized messages and tool results,
# summarized history, binary blobs) through the backend directly, which
# permissions don't cover. They go under the backend's artifacts root, so that
# root is a folder kept in the agent's memory: nothing reaches the project, or
# the engineer's batch, and the agent can still read them back.
SCRATCH = "/.nexus-scratch/"


# A specialist doesn't save its own steps with the run (LangGraph's "stateless"
# subgraph, ``checkpointer=False``). By default an agent called inside a
# pipeline step inherits the run's checkpointer, and a step resumed after a
# failure continues the agent's saved conversation. What the agent built up
# outside that conversation is gone by then (the engineer's staged files, the
# step count), so its report would describe work that no longer exists. Without
# saved steps a resumed step runs from its brief again, and is paid for again.
NO_SAVED_STEPS = False

# Agent Skills nexus ships (see skills/README.md). An agent is given a shelf:
# a temporary folder with copies of only its own skills, shown at SKILLS_MOUNT
# and read-only. Deep Agents lists every skill in the folder it is given, so a
# shelf per agent is what keeps one role's skills from another.
SKILLS_DIR = Path(__file__).parent / "skills"
SKILLS_MOUNT = "/.nexus-skills/"


@contextmanager
def skill_shelf(names: Sequence[str]) -> Iterator[str | None]:
    """A temporary folder holding copies of the named skills, removed on exit;
    ``None`` when there are none."""
    if not names:
        yield None
        return
    for name in names:
        if not (SKILLS_DIR / name / "SKILL.md").is_file():
            raise ValueError(f"no skill {name!r} in {SKILLS_DIR}")
    with tempfile.TemporaryDirectory(prefix="nexus-skills-") as shelf:
        for name in names:
            shutil.copytree(SKILLS_DIR / name, Path(shelf) / name)
        yield shelf


def with_scratch(project_backend: BackendProtocol, skills: str | None = None) -> CompositeBackend:
    routes: dict[str, BackendProtocol] = {SCRATCH: StateBackend()}
    if skills:
        routes[SKILLS_MOUNT] = FilesystemBackend(root_dir=skills, virtual_mode=True)
    return CompositeBackend(
        default=project_backend,
        routes=routes,
        artifacts_root=SCRATCH.rstrip("/"),
    )


def skill_options(skills: str | None) -> dict[str, Any]:
    """``create_deep_agent`` arguments for an agent given a skill shelf."""
    return {"skills": [SKILLS_MOUNT]} if skills else {}


# A second layer under the tool lists: enforced inside the file tools.
READ_ONLY_PERMISSIONS = [
    FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
]


def no_reading(private: Private) -> list[FilesystemPermission]:
    """Deny reading secrets files and the project's private files. The backend
    refuses them too, by the real file (``nexus.project_fs``); this rule comes
    first and also keeps them out of what ``ls``, ``glob`` and ``grep`` return."""
    return [FilesystemPermission(operations=["read"], paths=private.globs(), mode="deny")]


def file_tools(
    backend: BackendProtocol, names: list[FsToolName], permissions: list[FilesystemPermission]
) -> AgentMiddleware[Any, Any, Any]:
    """Deep Agents' file tools for one agent: only those named. Given to
    ``create_deep_agent`` as middleware, it takes the place of the default
    one, which has every file tool. A tool that isn't named does not exist in
    the agent: a call to it gets LangGraph's "not a valid tool" error.

    Deep Agents' docs say such a replacement must be given the backend and
    the permission rules itself; 0.7.53 also hands it the agent's rules, and
    refuses to build when the two differ. So nexus gives the same rules in
    both places.
    """
    return FilesystemMiddleware(backend=backend, tools=names, permissions=permissions)


def built(agent: Any, name: str, tools: Collection[str]) -> Any:
    """The agent, once its tools are checked: it must have exactly ``tools``,
    offered to the model or not. ``RuntimeError`` otherwise, before it runs.

    Which tools Deep Agents gives an agent depends partly on a profile it
    looks up by the model's provider (``MODEL_PROVIDERS``), so the lists in
    this module alone don't prove what an agent ends up with.
    """
    try:
        has = sorted(agent.nodes["tools"].bound.tools_by_name)
    except (KeyError, AttributeError, TypeError) as exc:
        raise RuntimeError(
            f"can't read the tools of the {name} agent ({exc!r}), so it is not run"
        ) from exc
    if has != sorted(tools):
        raise RuntimeError(
            f"the {name} agent has the tools {has}, not {sorted(tools)}. Deep Agents picks "
            "some of an agent's tools by its model's provider, and nexus sets that up for "
            f"{', '.join(MODEL_PROVIDERS)} (nexus.agents.MODEL_PROVIDERS)."
        )
    return agent


# For every prompt that asks for `path:line` citations. Deep Agents' read_file
# shows a file's text without line numbers (only a header with the range it
# read), so a model that cites a line it read has counted it: four citations in
# a real run were 1 to 3 lines off (2026-12-18). grep's "content" output prints
# the number beside each matching line.
CITING_LINES = """\
Line numbers: `read_file` shows a file's text without line numbers, so a line \
number you count yourself is often a few lines off. Take every line number \
you cite from `grep` with `output_mode` "content", which prints the number \
beside each matching line. If you can't get a line's number that way, cite the \
path and quote the code instead of guessing a number."""

LAST_STEP = (
    "You have reached your step limit: this is your last turn and no tools are "
    "available. Write your report now from what you have found. Say clearly what "
    "you could not finish or check."
)

# Thinking counts toward the output limit (``nexus.models.MAX_REPLY_TOKENS``),
# so a reply can reach it before the model has written anything. Nothing of
# such a reply is kept, its thinking included, so the agent must be told.
CUT_OFF = (
    "Your last reply reached the limit on how much one reply may hold while you "
    "were still thinking. It had no text and no tool call, so it was dropped and "
    "nothing of it was kept. Go on with the task from here, in smaller steps: "
    "settle the next step and take it in this reply, and leave the rest for the "
    "replies after it."
)
# How many such replies one agent run drops before it keeps one, which ends the run.
CUT_RETRIES = 2


# What a read tool may raise over one file and the agent can work around: text
# that can't be decoded, and the file system's own errors (a locked file, a
# name too long). Deep Agents' docs: convert the errors the model can recover
# from to an error message, and let unexpected ones stop the run ("Do not
# catch what you cannot handle"). Anything else is a fault to be fixed.
RECOVERABLE = (UnicodeError, OSError)

# The agent is told the kind of error only: the error itself can carry what the
# tool was reading (LangChain's advice for ``ToolErrorMiddleware``).
TOOL_FAILED = (
    "`{tool}` failed inside the tool ({kind}). This call returned nothing, which "
    "says nothing about the files. Get what you need another way (another tool, a "
    "narrower path, one file at a time), and say in your report that this call failed."
)


class StepLimit(AgentMiddleware):
    """Cap an agent's model calls, and let its last call write the report.

    On the last allowed call the agent is told so and may not use tools
    (``tool_choice`` none), so it ends with a report of what it found instead
    of being cut off mid-search. LangChain's ``ModelCallLimitMiddleware`` stays
    underneath as the hard stop. ``reached`` says whether the limit was hit.
    Make a new one for every agent run.

    It also keeps the run going over a read tool that fails on a file
    (``RECOVERABLE``): the agent is told the call failed, the error is logged
    with its traceback, and ``failed_tools`` names each such call, for the
    report. A real run lost a scout's twelve calls to one search that raised
    (2026-12-20). Tools that change files are not covered: a write that failed
    partway stops the run, as every other error does.

    And it keeps the run going over a reply the output limit cut off before
    the model had written anything (``after_model``); ``dropped`` counts them.
    """

    def __init__(self, max_calls: int) -> None:
        super().__init__()
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        self.max_calls = max_calls
        self.calls = 0
        self.reached = False
        self.dropped = 0
        self.failed_tools: list[str] = []

    def wrap_model_call(self, request: ModelRequest, handler: Callable):
        self.calls += 1
        if self.calls >= self.max_calls:
            self.reached = True
            log.info("step limit of %d model calls reached; asking for the report", self.max_calls)
            request = request.override(
                messages=[*request.messages, HumanMessage(LAST_STEP)],
                tool_choice={"type": "none"},
            )
        return handler(request)

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """Drop a reply that reached the output limit with no text and no tool
        call, tell the agent (``CUT_OFF``) and call the model again.

        An agent whose reply calls no tool has ended, so such a reply ended
        the run with nothing: a real run lost two engineer rounds that way
        (2026-12-20). The reply is taken out of the conversation, not kept
        beside the note: the API is then sent what it was sent before plus
        one more user text. It was a model call like any other: paid for,
        and counted toward the step limit by this class (not by the hard
        stop underneath, whose count this jump skips).

        Not dropped: a cut reply on the last allowed call, or after
        ``CUT_RETRIES`` were dropped (``run_agent``'s report then says it was
        cut off); one that wrote text, which may be the report; and one that
        called a tool, whose calls run as always (one the cut left without
        an argument fails as a tool error the agent sees). An agent with a
        result format (``batch_reviewer``) never gets here with such a
        reply: LangChain has already raised it as not in the format.
        """
        last = state["messages"][-1]
        if self.reached or self.dropped >= CUT_RETRIES or not _cut_before_anything(last):
            return None
        self.dropped += 1
        log.warning(
            "a reply cut off at the output limit held no text and no tool call; "
            "it was dropped and the agent was told (%d of %d)",
            self.dropped,
            CUT_RETRIES,
        )
        # LangGraph gives every message in the conversation an id.
        gone = RemoveMessage(id=cast(str, last.id))
        return {"messages": [gone, HumanMessage(CUT_OFF)], "jump_to": "model"}

    def tool_failed(self, exc: Exception, request: ToolCallRequest) -> str | None:
        """``ToolErrorMiddleware``'s handler: what the agent is told, or None to
        let the error stop the run."""
        if not isinstance(exc, RECOVERABLE):
            return None
        tool, kind = request.tool_call["name"], type(exc).__name__
        self.failed_tools.append(f"{tool} ({kind})")
        log.warning("%s failed (%s); the agent was told and goes on", tool, kind, exc_info=exc)
        return TOOL_FAILED.format(tool=tool, kind=kind)

    def middleware(self) -> list[AgentMiddleware[Any, Any, Any]]:
        hard_stop = ModelCallLimitMiddleware(run_limit=self.max_calls, exit_behavior="end")
        read_errors = ToolErrorMiddleware(self.tool_failed, tools=list(READ_TOOLS))
        return [hard_stop, self, read_errors]


def _cut_before_anything(message: Any) -> bool:
    """Whether a reply reached the output limit with no text and no tool call."""
    return (
        isinstance(message, AIMessage)
        and message.response_metadata.get("stop_reason") == "max_tokens"
        and not message.tool_calls
        and not message.text.strip()
    )


def existing_dir(path: str) -> str:
    """Pydantic validator for a ``project`` input: an existing directory."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"project directory not found: {path}")
    return str(resolved)


def read_only_agent(
    project: str,
    model: BaseChatModel,
    system_prompt: str,
    name: str,
    limit: StepLimit,
    skills: str | None = None,
    private: Private | None = None,
):
    """A Deep Agent that can explore ``project`` but not change it, in at most
    ``limit.max_calls`` model calls.

    * the backend is ``ProjectFiles``: read-only, and it judges the real file
      a path means, so no spelling or link reaches outside the project;
    * it has the four read tools only (``READ_TOOLS``), and every write is
      denied by permission anyway;
    * it can't start sub-agents: it has no ``task`` tool (``MODEL_PROVIDERS``);
    * there is no shell tool;
    * secrets files (``nexus.project_fs.is_secret``: ``.env``, key files) and
      the project's ``private`` files are unreadable, under any name that
      opens them, and no listing or search shows them;
    * Deep Agents' own files stay in memory (``SCRATCH``);
    * ``skills``, a shelf from ``skill_shelf``, is shown at ``SKILLS_MOUNT``;
    * its steps are not saved with the run (``NO_SAVED_STEPS``): after a
      failure it starts over.
    """
    private = private or Private()
    files = ProjectFiles(project, private)
    return _reader(files, model, system_prompt, name, limit, skills, private)


def _reader(
    files: BackendProtocol,
    model: BaseChatModel,
    system_prompt: str,
    name: str,
    limit: StepLimit,
    skills: str | None,
    private: Private,
    **options: Any,
):
    """A Deep Agent with the four read tools over ``files``; ``options`` are
    more ``create_deep_agent`` arguments."""
    backend = with_scratch(files, skills)
    permissions = READ_ONLY_PERMISSIONS + no_reading(private)
    agent = create_deep_agent(
        model=model,
        system_prompt=system_prompt,
        backend=backend,
        permissions=permissions,
        middleware=[file_tools(backend, READ_TOOLS, permissions), *limit.middleware()],
        memory=MEMORY_FILES,
        name=name,
        checkpointer=NO_SAVED_STEPS,
        **skill_options(skills),
        **options,
    )
    return built(agent, name, READ_TOOLS)


def batch_reviewer(
    project: str,
    staging_dir: str,
    batch: list[Change],
    model: BaseChatModel,
    system_prompt: str,
    limit: StepLimit,
    verdict: type,
    private: Private | None = None,
):
    """A read-only Deep Agent that sees ``project`` as a staged batch would
    leave it, and ends with a ``verdict`` (a Pydantic model): the review of a
    batch before the user is asked about it.

    The batch is staged again in ``staging_dir`` and then closed
    (``StagedBackend.seal``), so ``read_file`` shows the batch's versions and
    nothing can be added to it. Otherwise it is ``read_only_agent``: the four
    read tools, every write denied, no sub-agents, no shell, secrets and
    private files unreadable.

    The verdict is the model's own structured output (LangChain's
    ``ProviderStrategy``), named outright: left to pick, LangChain falls back
    to an extra tool for a model it doesn't know to support that, and the
    agent would no longer have exactly the read tools.

    Returns ``(agent, changed)``. ``changed`` lists the batch's files that
    could not be staged because the project's file no longer holds what the
    batch was made from; the view is then not the batch, and the agent should
    not be run.
    """
    private = private or Private()
    staged = StagedBackend(project, staging_dir, private)
    _, changed = staged.restage(batch)
    staged.seal()
    agent = _reader(
        staged,
        model,
        system_prompt,
        "review",
        limit,
        None,
        private,
        response_format=ProviderStrategy(verdict),
    )
    return agent, changed


def engineer_permissions(private: Private) -> list[FilesystemPermission]:
    return [
        # Any .git folder: the project's own and those of repositories inside it.
        FilesystemPermission(operations=["write"], paths=["/**/.git/**"], mode="deny"),
        FilesystemPermission(operations=["write"], paths=private.globs(), mode="deny"),
        FilesystemPermission(operations=["write"], paths=[f"{SKILLS_MOUNT}**"], mode="deny"),
        *no_reading(private),
    ]


def staged_engineer(
    project: str,
    staging_dir: str,
    model: BaseChatModel,
    system_prompt: str,
    limit: StepLimit,
    skills: str | None = None,
    private: Private | None = None,
):
    """A Deep Agent that can change ``project``, but only through staging, in
    at most ``limit.max_calls`` model calls.

    Its writes land in ``staging_dir`` (see ``nexus.staging``), never in the
    project; the caller collects them as one batch with ``backend.changes()``.
    It cannot write inside a ``.git`` folder, cannot read or write secrets
    files (``.env``, key files) or the project's ``private`` files, and cannot
    name a file outside the project,
    under any spelling (the backend judges the real file: ``nexus.project_fs``). It has
    no shell, and can't start sub-subagents. Deep Agents' own files stay in memory
    (``SCRATCH``), so they never join the batch. ``skills``, a shelf from
    ``skill_shelf``, is shown at ``SKILLS_MOUNT``, read-only and outside the
    batch. Its steps are not saved with the run (``NO_SAVED_STEPS``): after a
    failure it starts over, with an empty staging folder. Returns
    ``(agent, backend)``.
    """
    private = private or Private()
    backend = StagedBackend(project, staging_dir, private)
    files = with_scratch(backend, skills)
    permissions = engineer_permissions(private)
    agent = create_deep_agent(
        model=model,
        system_prompt=system_prompt,
        backend=files,
        permissions=permissions,
        middleware=[file_tools(files, ENGINEER_TOOLS, permissions), *limit.middleware()],
        memory=MEMORY_FILES,
        name="engineer",
        checkpointer=NO_SAVED_STEPS,
        **skill_options(skills),
    )
    return built(agent, "engineer", ENGINEER_TOOLS), backend


def run_agent(agent, message: str, limit: StepLimit) -> tuple[str, float]:
    """Run an agent on one message; return its final text and what it cost.

    The usage callback counts every model call the agent makes. If the agent
    hit its step limit, or its last reply ended early (cut off at the output
    limit, declined by a safety classifier, or empty), the text says so: the
    report may be incomplete, and whoever reads it must know.
    """
    text, notes, _, cost = _run(agent, message, limit)
    return "\n\n".join([text, *notes]).strip(), cost


def run_for_verdict(agent, message: str, limit: StepLimit) -> tuple[Any, str, float]:
    """Run an agent built to end with a structured verdict (``batch_reviewer``);
    return the verdict, what went wrong at the end, and what it cost.

    The verdict is ``None`` when the run ended without one: the last reply was
    cut off, declined, or not in the format, or the agent was stopped at its
    step limit before it replied. The second value then says which; it can
    also be non-empty beside a verdict (one written on the last allowed step).
    """
    _, notes, verdict, cost = _run(agent, message, limit)
    return verdict, " ".join(notes), cost


def _run(agent, message: str, limit: StepLimit) -> tuple[str, list[str], Any, float]:
    """Run an agent on one message: its last reply's text, notes on how it
    ended (see ``run_agent``), its structured result if it gave one, its cost.

    A declined reply reaches here as ``ModelRefusalError``, which Deep Agents
    raises for one (its ``ModelRefusalMiddleware``). It becomes the report, so
    the run goes on (the user's decision, 2026-12-18): retrying a declined
    request is unlikely to succeed, and a failed run takes no follow-up. What
    the agent did before it was declined still counts: its cost, and for the
    engineer the files it had staged.
    """
    declined = malformed = False
    result = None
    with get_usage_metadata_callback() as usage:
        try:
            out = agent.invoke({"messages": [{"role": "user", "content": message}]})
            last, result = out["messages"][-1], out.get("structured_response")
        except ModelRefusalError as exc:
            declined, last = True, exc.raw_message
        except StructuredOutputValidationError as exc:
            # The last reply was not what the agent's result format asks for.
            malformed, last = True, exc.ai_message
    text = last.text if last is not None else ""
    metadata = getattr(last, "response_metadata", None) or {}
    notes = []
    if limit.reached:
        notes.append(
            f"(Stopped at the step limit of {limit.max_calls} model calls; "
            "this report may be incomplete.)"
        )
    if limit.failed_tools:
        calls = (
            "1 tool call"
            if len(limit.failed_tools) == 1
            else f"{len(limit.failed_tools)} tool calls"
        )
        notes.append(
            f"({calls} failed inside the tool and returned nothing: "
            f"{', '.join(limit.failed_tools)}. The agent was told. The run's log has the error.)"
        )
    if declined:
        category = (metadata.get("stop_details") or {}).get("category")
        why = f"refusal: {category}" if category else "refusal"
        log.warning("the model declined to continue (%s)", why)
        notes.append(f"(The model declined to continue ({why}); this report is incomplete.)")
    elif metadata.get("stop_reason") == "max_tokens":
        notes.append(
            "(The reply was cut off at the model's output limit; this report is incomplete.)"
        )
    elif malformed:
        notes.append("(The reply was not in the format asked for.)")
    elif not text.strip():
        notes.append("(The agent ended without a report.)")
    return text, notes, result, cost_usd(usage.usage_metadata)
