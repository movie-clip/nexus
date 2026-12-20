"""Run a pipeline from langgraph.json once, started by hand.

    python -m nexus.run --pipeline smoke --set scenario=flaky
    python -m nexus.run --pipeline smoke --set fail_node=step_b --set fail_times=1

``--set key=value`` may repeat. Keys must be in the pipeline's input schema,
and values are converted to the schema's types (``max_retries=3`` becomes an
int).

Every run is saved, step by step, to ``runs/nexus.sqlite`` under its thread
id: a run that pauses for a decision, or fails partway, is continued with
``python -m nexus.resume --thread <id>``, and a completed run of a pipeline
that takes follow-ups gets the next message the same way. A thread id can only
be started once.

Progress is logged to stderr, one line per finished node or retry; a failed
run also logs its traceback there once. The result is printed to stdout as
JSON. Exit codes:
  0  completed          1  completed but the run recorded errors
  2  bad arguments      3  failed: a node raised and its retries ran out
  4  waiting: paused for a decision; continue with nexus.resume
"""

import argparse
import importlib
import importlib.util
import io
import json
import logging
import os
import re
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, get_type_hints

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, PregelTask, StateSnapshot
from pydantic import TypeAdapter, ValidationError

from nexus import tracing
from nexus.errors import InputError
from nexus.models import CostMeter
from nexus.state import BaseState

log = logging.getLogger("nexus.run")

RESERVED = frozenset(get_type_hints(BaseState))
NEXUS_ROOT = Path(__file__).resolve().parents[2]
# nexus's own, wherever it is run from: the runs it saved name pipelines listed here.
CONFIG_FILE = NEXUS_ROOT / "langgraph.json"
RUNS_DB = NEXUS_ROOT / "runs" / "nexus.sqlite"
EXIT_OK, EXIT_RUN_ERRORS, EXIT_FAILED, EXIT_WAITING = 0, 1, 3, 4
RETRY_LOGGER = "langgraph.pregel._retry"
LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"
# How much of a step's error is printed. An error can carry what the step was
# reading: a real one held 6 KB of a project file (2026-12-20). The run's log
# file has the traceback in full.
ERROR_SHOWN = 500
FOLLOW_UP = "follow_up"  # the input field a pipeline declares to take follow-up messages
# What a paused node asks is its interrupt value. One that is a dict with
# "kind": QUESTION wants an answer in the user's own words, which resume_pipeline
# sends as {"answer": <the message>}; any other wants a decision.
QUESTION = "question"


def wants_words(asked: Any) -> bool:
    """A paused node's question (its interrupt value) takes an answer in words."""
    return isinstance(asked, dict) and asked.get("kind") == QUESTION


@dataclass
class RunResult:
    thread_id: str
    status: Literal["completed", "failed", "waiting"]
    state: dict[str, Any]
    failed_node: str | None = None
    error: str | None = None
    waiting_for: Any = None  # what the paused node asked (the interrupt value)
    # What this start or resume spent, every model call counted, including a
    # step that failed (see _save_unfinished_cost for how that reaches the state).
    spent_usd: float = 0.0
    # Completed, and the pipeline takes a follow-up message on this thread.
    follow_ups: bool = False

    @property
    def exit_code(self) -> int:
        if self.status == "failed":
            return EXIT_FAILED
        if self.status == "waiting":
            return EXIT_WAITING
        return EXIT_RUN_ERRORS if self.state.get("errors") else EXIT_OK


def runs_db_path() -> Path:
    """``runs/nexus.sqlite``; ``NEXUS_RUNS_DB`` overrides it (the tests use a temporary one).

    Logs go next to it, in ``logs/`` (``logs_dir``).
    """
    return Path(os.environ.get("NEXUS_RUNS_DB", RUNS_DB))


def logs_dir(thread_id: str) -> Path:
    """runs/logs/<thread>: a run's log and the output of its commands."""
    safe_thread = re.sub(r"[^A-Za-z0-9_.-]", "_", thread_id)
    return runs_db_path().parent / "logs" / safe_thread


def run_log_path(thread_id: str) -> Path:
    """runs/logs/<thread>/run.log: every log line of the run, as the console
    showed them, each start and resume added to the end."""
    return logs_dir(thread_id) / "run.log"


def shown_error(text: str) -> str:
    """A step's error as it is printed: whole when short, else its start and
    how much was left out (``ERROR_SHOWN``)."""
    if len(text) <= ERROR_SHOWN:
        return text
    return f"{text[:ERROR_SHOWN]}... ({len(text) - ERROR_SHOWN:,} more characters)"


def open_runs_db(path: Path | None = None) -> SqliteSaver:
    """The checkpointer that keeps every run, so it can be resumed later."""
    path = path or runs_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


# --- loading graphs from langgraph.json -------------------------------------


def graph_specs(config_file: Path = CONFIG_FILE) -> dict[str, str]:
    """Name -> "path/to/file.py:variable", as listed under "graphs"."""
    return json.loads(config_file.read_text(encoding="utf-8"))["graphs"]


def load_graph(name: str, config_file: Path = CONFIG_FILE) -> CompiledStateGraph:
    specs = graph_specs(config_file)
    if name not in specs:
        raise InputError(f"unknown pipeline {name!r} (known: {', '.join(sorted(specs))})")
    path, _, attr = specs[name].rpartition(":")
    module = _import_file(config_file.parent / path)
    return getattr(module, attr)


def _import_file(path: Path):
    # Import by dotted name when the file is on sys.path (it is, for the
    # installed nexus package), so it is the same module the tests import.
    # The deepest sys.path entry wins: with cwd on sys.path, src/nexus/x.py must
    # import as "nexus.x", not "src.nexus.x".
    path = path.resolve()
    names: list[tuple[str, ...]] = []
    for entry in map(Path, sys.path):
        try:
            names.append(path.relative_to(entry.resolve()).with_suffix("").parts)
        except ValueError, OSError:
            continue
    if names:
        shortest = min(names, key=len)
        return importlib.import_module(".".join(shortest))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise InputError(f"can't import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- running ----------------------------------------------------------------


def validate_inputs(graph: CompiledStateGraph, inputs: dict[str, Any]) -> dict[str, Any]:
    """Check run inputs against the pipeline's declared input schema.

    Rejects unknown keys (a typo must not silently fall back to defaults),
    engine-owned fields, and values of the wrong type. Raises ``InputError``.
    """
    builder = graph.builder
    if builder.input_schema is builder.state_schema:
        raise InputError("pipeline must declare input_schema= on its StateGraph")
    allowed = set(get_type_hints(builder.input_schema)) - RESERVED
    unknown = sorted(set(inputs) - allowed)
    if unknown:
        raise InputError(f"unknown input(s) {unknown}; allowed: {sorted(allowed)}")
    try:
        return TypeAdapter(builder.input_schema).validate_python(inputs)
    except ValidationError as exc:
        raise InputError(str(exc)) from None


def run_pipeline(
    graph: CompiledStateGraph,
    thread_id: str,
    inputs: dict[str, Any],
    checkpointer: BaseCheckpointSaver | None = None,
) -> RunResult:
    """Start a run on a new thread and drive it until it completes, fails or
    pauses. Bad inputs, or a thread id that already exists, raise
    ``InputError``; a failing node does not raise, it returns
    ``status="failed"``."""
    inputs = validate_inputs(graph, inputs)
    checkpointer = checkpointer or InMemorySaver()
    if checkpointer.get_tuple({"configurable": {"thread_id": thread_id}}) is not None:
        raise InputError(f"thread {thread_id!r} already exists; continue it with nexus.resume")
    graph = graph.copy(update={"checkpointer": checkpointer})
    # The pipeline name is saved with the checkpoints, so resume can find the graph.
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"pipeline": graph.get_name()},
    }
    log.info("start graph=%s thread=%s", graph.get_name(), thread_id)
    return _drive(graph, inputs, config, resumed=False)


def takes_follow_ups(graph: CompiledStateGraph) -> bool:
    return FOLLOW_UP in get_type_hints(graph.builder.input_schema)


def resume_pipeline(
    thread_id: str,
    decision: Any = None,
    checkpointer: BaseCheckpointSaver | None = None,
    graph: CompiledStateGraph | None = None,
    config_file: Path = CONFIG_FILE,
    message: str | None = None,
) -> RunResult:
    """Continue a saved run: answer the question a paused run is waiting on
    (``decision``, or ``message`` when it asked for an answer in words), re-run
    the step a failed run stopped at (nothing given), or send a completed run
    a follow-up ``message``. ``graph`` defaults to the pipeline recorded with
    the run.

    A follow-up is new input on the same thread, LangGraph's way to continue a
    conversation: the graph starts again from START with the saved state and
    ``{FOLLOW_UP: message}``. Only pipelines with that input field take one."""
    if message is not None and decision is not None:
        raise InputError("give a decision or a message, not both")
    if message is not None and not message.strip():
        raise InputError("the message is empty")
    graph, config = _saved(thread_id, checkpointer, graph, config_file)
    snapshot = graph.get_state(config)
    takes_messages = takes_follow_ups(graph)
    if snapshot.interrupts and wants_words(snapshot.interrupts[0].value):
        if message is None:
            raise InputError(
                f"thread {thread_id!r} is waiting for an answer in words: use --message"
            )
        log.info("resume graph=%s thread=%s with an answer", graph.get_name(), thread_id)
        return _drive(graph, Command(resume={"answer": message}), config, resumed=True)
    if snapshot.interrupts and decision is None:
        hint = "; answer it first" if message is not None else ""
        raise InputError(f"thread {thread_id!r} is waiting for a decision{hint}")
    if not snapshot.interrupts and decision is not None:
        raise InputError(f"thread {thread_id!r} is not waiting for a decision")
    payload: Any = Command(resume=decision) if decision is not None else None
    if message is not None:
        if snapshot.next:
            raise InputError(f"thread {thread_id!r} stopped at a failed step; retry it first")
        if not takes_messages:
            raise InputError(f"pipeline {graph.get_name()!r} doesn't take follow-up messages")
        payload = {FOLLOW_UP: message}
    elif not snapshot.next:
        hint = "; send a follow-up message instead" if takes_messages else ""
        raise InputError(f"thread {thread_id!r} has already completed{hint}")
    log.info("resume graph=%s thread=%s", graph.get_name(), thread_id)
    return _drive(graph, payload, config, resumed=True)


def _saved(
    thread_id: str,
    checkpointer: BaseCheckpointSaver | None,
    graph: CompiledStateGraph | None,
    config_file: Path,
) -> tuple[CompiledStateGraph, RunnableConfig]:
    """A saved run's graph, bound to the checkpointer, and the config that names
    the run. ``InputError`` if there is no such run."""
    checkpointer = checkpointer or open_runs_db()
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    saved = checkpointer.get_tuple(config)
    if saved is None:
        raise InputError(f"no run with thread {thread_id!r}")
    if graph is None:
        graph = load_graph(str(saved.metadata.get("pipeline", "")), config_file)
    graph = graph.copy(update={"checkpointer": checkpointer})
    # Checkpoints only keep the metadata of the call that wrote them, so the
    # resumed steps must carry the pipeline name too, or the next resume can't
    # find the graph.
    config["metadata"] = {"pipeline": graph.get_name()}
    return graph, config


def saved_run(
    thread_id: str,
    checkpointer: BaseCheckpointSaver | None = None,
    graph: CompiledStateGraph | None = None,
    config_file: Path = CONFIG_FILE,
) -> RunResult:
    """How a saved run stands, read from its checkpoint: nothing is run and
    nothing is written. For printing an answer, or the question a paused run
    is waiting on, again.

    A run that stopped partway is ``failed``, with the step it stopped at. Its
    error is the one saved with that step; a run that was cut off (Ctrl+C, a
    closed terminal) has none saved.
    """
    graph, config = _saved(thread_id, checkpointer, graph, config_file)
    snapshot = graph.get_state(config)
    if snapshot.interrupts or not snapshot.next:
        return _settled(graph, thread_id, snapshot)
    failed = _failed_task(graph, snapshot)
    return RunResult(
        thread_id,
        "failed",
        snapshot.values,
        failed_node=failed.name if failed else snapshot.next[0],
        error=(
            shown_error(str(failed.error))
            if failed
            else "the run was cut off before this step finished"
        ),
    )


def _failed_task(graph: CompiledStateGraph, snapshot: StateSnapshot) -> PregelTask | None:
    """The task a run failed at, with its error; None if it didn't fail there.

    LangGraph keeps a task's error with the save it failed after. When the
    failed step's cost was then added (``_save_unfinished_cost``), that made a
    newer save, so the error is one save back.
    """
    failed = next((task for task in snapshot.tasks if task.error), None)
    if failed is None and snapshot.metadata and snapshot.metadata.get("source") == "update":
        if snapshot.parent_config is not None:
            before = graph.get_state(snapshot.parent_config)
            failed = next((task for task in before.tasks if task.error), None)
    return failed


def _save_unfinished_cost(
    graph: CompiledStateGraph, config: RunnableConfig, meter: CostMeter
) -> None:
    """Add what the unfinished step spent to the saved run's cost.

    A step that raises, or is cut off, writes nothing to the state, so its
    model calls would be missing from the run's cost and from the request's
    budget. ``update_state`` is LangGraph's call for changing a saved run from
    outside: the amount is added as if the last finished step had written it,
    and the unfinished step is still the next one. Never raises: the attempt
    already ended some other way, and that is what the user must see.
    """
    lost = meter.unsaved
    if lost <= 0:
        return
    saved: RunnableConfig = {
        "configurable": config["configurable"],
        # Kept with the new save, or the next resume can't find the graph (see _saved).
        "metadata": {"pipeline": graph.get_name()},
    }
    try:
        before = graph.get_state(saved)
        graph.update_state(saved, {"cost_usd": lost})
        after = graph.get_state(saved)
    except Exception as exc:
        log.warning("could not add the unfinished step's $%.4f to the run's cost: %r", lost, exc)
        return
    added = after.values.get("cost_usd", 0.0) - before.values.get("cost_usd", 0.0)
    if abs(added - lost) > 1e-9 or after.next != before.next:
        log.warning(
            "adding the unfinished step's $%.4f to the run's cost went wrong: "
            "cost rose by $%.4f, next step %s (was %s)",
            lost,
            added,
            after.next,
            before.next,
        )


def _settled(graph: CompiledStateGraph, thread_id: str, snapshot: StateSnapshot) -> RunResult:
    """The result of a run that is waiting for a decision or has completed."""
    if snapshot.interrupts:
        return RunResult(
            thread_id, "waiting", snapshot.values, waiting_for=snapshot.interrupts[0].value
        )
    return RunResult(thread_id, "completed", snapshot.values, follow_ups=takes_follow_ups(graph))


def _drive(
    graph: CompiledStateGraph, payload: Any, config: RunnableConfig, resumed: bool
) -> RunResult:
    thread_id = config["configurable"]["thread_id"]
    meter = CostMeter()
    config = {**config, "callbacks": [meter]}
    trace = tracing.run_config(thread_id, graph.get_name(), resumed)
    if trace:
        config = {
            **config,
            "callbacks": [meter, *trace["callbacks"]],
            "metadata": {**config["metadata"], **trace["metadata"]},
        }
    try:
        result = _stream(graph, payload, config, meter)
        result.spent_usd = meter.total
        return result
    finally:
        # Also when the run is interrupted (Ctrl+C): what this attempt cost.
        log.info("this attempt spent $%.4f in %d model calls", meter.total, meter.calls)
        tracing.flush()


def _stream(
    graph: CompiledStateGraph, payload: Any, config: RunnableConfig, meter: CostMeter
) -> RunResult:
    thread_id = config["configurable"]["thread_id"]
    try:
        for update in graph.stream(payload, config=config, stream_mode="updates"):
            # A step finished and its writes are saved; the next hasn't started.
            meter.step_finished()
            for node, delta in update.items():
                if node == "__interrupt__":
                    continue
                # Key names only: values may hold data that shouldn't reach logs.
                log.info("node=%s wrote=%s", node, sorted(delta or {}))
    except BaseException as exc:
        _save_unfinished_cost(graph, config, meter)
        if not isinstance(exc, Exception):
            raise  # Ctrl+C: the run was cut off, not failed
        # The checkpoint keeps every finished step and names the failed task.
        snapshot = graph.get_state(config)
        failed = _failed_task(graph, snapshot)
        result = RunResult(
            thread_id,
            "failed",
            snapshot.values,
            failed_node=failed.name if failed else None,
            error=shown_error(f"{type(exc).__name__}: {exc}"),
        )
        log.error("failed node=%s error=%s", result.failed_node, result.error, exc_info=exc)
        return result

    snapshot = graph.get_state(config)
    if snapshot.interrupts:
        log.info("waiting thread=%s node=%s", thread_id, ",".join(snapshot.next))
    else:
        log.info("completed thread=%s", thread_id)
    return _settled(graph, thread_id, snapshot)


# --- CLI --------------------------------------------------------------------


def load_env() -> None:
    """Load secrets (ANTHROPIC_API_KEY, ...) from nexus's git-ignored .env.

    Variables already set in the environment win over the file.
    """
    load_dotenv(NEXUS_ROOT / ".env", override=False)


class OneLineRetries(logging.Filter):
    """LangGraph logs every retry with a full traceback; keep each to one line."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name == RETRY_LOGGER:
            record.exc_info = None
            record.exc_text = None
        return True


def utf8_output() -> None:
    """Make stdout and stderr UTF-8, so printing never fails on a character.

    When output is piped or redirected, Windows gives Python the console's
    code page (cp1252 here), and printing an answer with a character outside
    it (``→``) raises ``UnicodeEncodeError`` after the run has finished. A
    character UTF-8 can't hold either (half of a surrogate pair) prints as ``?``.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


def log_handler() -> logging.Handler:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    handler.addFilter(OneLineRetries())
    return handler


class RunLog(logging.FileHandler):
    """A run's log file, made with its folder when the first line is written:
    a command that is refused before the run starts leaves nothing behind."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, encoding="utf-8", delay=True)
        self.setFormatter(logging.Formatter(LOG_FORMAT))
        self.addFilter(OneLineRetries())

    def _open(self) -> io.TextIOWrapper:
        Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        return super()._open()


@contextmanager
def logged_to_file(thread_id: str) -> Iterator[None]:
    """While a run is started or resumed, its log lines also go to its log file
    (``run_log_path``): the console's lines are gone with the window."""
    handler = RunLog(run_log_path(thread_id))
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()


def parse_sets(pairs: list[str]) -> dict[str, str]:
    inputs: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise InputError(f"expected key=value, got {pair!r}")
        inputs[key] = value
    return inputs


def main(argv: list[str] | None = None) -> int:
    utf8_output()  # first: argparse's own messages can quote what was typed
    parser = argparse.ArgumentParser(
        prog="python -m nexus.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pipeline", required=True, help="a graph name from langgraph.json")
    parser.add_argument("--thread", help="thread id (default: <pipeline>-<timestamp>)")
    parser.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, handlers=[log_handler()])
    load_env()

    thread_id = args.thread or f"{args.pipeline}-{datetime.now():%Y%m%dT%H%M%S}"
    try:
        graph = load_graph(args.pipeline)
        with logged_to_file(thread_id):
            result = run_pipeline(graph, thread_id, parse_sets(args.sets), open_runs_db())
    except InputError as exc:
        parser.error(str(exc))

    print(json.dumps(asdict(result), indent=2, default=str))
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
