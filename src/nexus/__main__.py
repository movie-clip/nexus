"""Send nexus a request, as plain text.

    python -m nexus "how does jumping work?" --project C:\\projects\\impact

By default the ``team`` pipeline answers: an orchestrator sends specialists,
round by round, then writes the answer. The scout and the reviewer read the
project; the engineer changes it through staging; the tester runs the build and
test commands configured for it. ``--pipeline ask`` uses a single read-only
agent instead. How the team works: ``nexus.pipelines.team`` and the README.

If the team's engineer proposes changes, the run pauses (exit code 4) and
prints them as one diff; nothing is written until you approve with
``python -m nexus.resume --thread <id> --decision approve`` (or reject). The
same pause comes before the tester runs a build or test command, unless the
project's config (``projects/<name>.toml``) sets that command to run without asking.

A project's config may also say ``changes = "auto"``. Then a batch whose review
found no problems is written without that pause, and the run ends by naming
the files it wrote this way. You are still asked, and told why, when the batch
deletes a file, was not reviewed or was faulted by its review, when the
project is not in git, or when the batch changes a file where git could not
show the change by itself: one that already held uncommitted changes as the
run started, one git ignores, or one in a repository inside the project.

The team may also pause (exit code 4) with a question it can't settle itself.
Answer in words: ``python -m nexus.resume --thread <id> --message "..."``; the
same request then goes on.

A finished team run takes a follow-up on the same thread, e.g. to approve a
plan it proposed: ``python -m nexus.resume --thread <id> --message "..."``.

``python -m nexus.resume --thread <id> --show`` prints a run's answer, or the
diff or command it is waiting on, again. It runs nothing.

The answer is printed to stdout as Markdown; progress (including each routing
decision), cost and the thread id go to stderr. ``--json`` prints the full run
result instead. Both streams are UTF-8, also when piped or redirected. Exit
codes are the same as ``nexus.run``.
"""

import argparse
import json
import logging
import sys
from dataclasses import asdict
from datetime import datetime
from typing import cast

from nexus.errors import InputError
from nexus.pipelines import ask, team
from nexus.run import (
    RunResult,
    load_env,
    log_handler,
    logged_to_file,
    open_runs_db,
    run_log_path,
    run_pipeline,
    utf8_output,
    wants_words,
)


def main(argv: list[str] | None = None) -> int:
    utf8_output()  # first: argparse's own messages can quote what was typed
    parser = argparse.ArgumentParser(
        prog="python -m nexus",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("request", help="what you want, in plain words")
    parser.add_argument("--project", required=True, help="path to the project's repo")
    parser.add_argument("--pipeline", choices=["team", "ask"], default="team")
    parser.add_argument(
        "--max-rounds",
        type=int,
        help=(
            "team only: specialist and tester rounds per request "
            f"(default {team.DEFAULT_MAX_ROUNDS}, at most {team.MAX_ROUNDS_LIMIT})"
        ),
    )
    parser.add_argument(
        "--budget",
        type=float,
        metavar="USD",
        help=(
            "team only: US dollars each request may spend "
            f"(default {team.DEFAULT_BUDGET_USD:g}, at most {team.BUDGET_LIMIT_USD})"
        ),
    )
    parser.add_argument("--thread", help="thread id (default: <pipeline>-<timestamp>)")
    parser.add_argument("--json", action="store_true", help="print the full run result as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, handlers=[log_handler()])
    load_env()

    thread_id = args.thread or f"{args.pipeline}-{datetime.now():%Y%m%dT%H%M%S}"
    inputs = {"request": args.request, "project": args.project}
    for flag, key, value in [
        ("--max-rounds", "max_rounds", args.max_rounds),
        ("--budget", "max_cost_usd", args.budget),
    ]:
        if value is not None:
            if args.pipeline != "team":
                parser.error(f"{flag} applies to the team pipeline only")
            inputs[key] = value
    graph = team.graph if args.pipeline == "team" else ask.graph
    try:
        with logged_to_file(thread_id):
            result = run_pipeline(graph, thread_id, inputs, open_runs_db())
    except InputError as exc:
        parser.error(str(exc))
    return show(result, as_json=args.json)


def show(result: RunResult, as_json: bool = False, saved: bool = False) -> int:
    """Print a run's outcome for a person (or as JSON) and return its exit code.

    ``saved``: the result was read from the run's checkpoint (``nexus.resume
    --show``), not made by running it just now.
    """
    if as_json:
        print(json.dumps(asdict(result), indent=2, default=str))
    elif result.status == "completed":
        print(result.state.get("answer", ""))
    elif result.status == "waiting" and wants_words(result.waiting_for):
        print(result.waiting_for["question"])
    elif result.status == "waiting":
        asked = result.waiting_for or {}
        print(asked.get("summary", ""))
        if asked.get("review"):  # a batch's review, before the question about it
            print(f"\n{asked['review']}")
        if asked.get("why"):  # the project lets batches be written without asking
            print(f'\nAsked although the project sets changes = "auto": {asked["why"]}.')
        print(f"\n{asked.get('question', 'Waiting for a decision.')}\n")
        print(asked.get("diff") or asked.get("command", ""))
    cost = result.state.get("cost_usd", 0.0)
    line = f"\n[{result.status}] thread={result.thread_id} cost=${cost:.4f}"
    if result.state.get("turns"):
        # A follow-up (only team runs have turns): the run's cost counts every
        # turn; show this request's too.
        state = cast(team.TeamState, result.state)
        line += f" (this request ${team.Limits.of(state).spent_usd:.4f})"
    if result.status == "failed" and saved:
        # A live run logs its error as it fails; a saved one has only this.
        print(f"Stopped at step {result.failed_node}: {result.error}", file=sys.stderr)
    elif result.status == "failed":
        # The run's cost includes what the failed step spent; this attempt's share:
        line += f" (this attempt spent ${result.spent_usd:.4f})"
    print(line, file=sys.stderr)
    revision = result.state.get("revision")
    if revision:
        # Where the project stood when the request began (nexus.revision).
        at = f"commit {revision['commit']}" if revision["commit"] else "no git commit"
        changes = ", with uncommitted changes" if revision["dirty"] else ""
        print(f"project: {at}{changes}", file=sys.stderr)
    unasked = sorted({path for batch in result.state.get("unasked", []) for path in batch})
    if unasked:
        # What this request wrote that the user was not shown first (team runs).
        files = "1 file" if len(unasked) == 1 else f"{len(unasked)} files"
        print(
            f'Written without asking (the project sets changes = "auto"): {files}\n'
            + "".join(f"  {path}\n" for path in unasked)
            + f'See the changes: git -C "{result.state["project"]}" status',
            file=sys.stderr,
        )
    resume = f"python -m nexus.resume --thread {result.thread_id}"
    if result.status == "waiting" and wants_words(result.waiting_for):
        print(f'Answer: {resume} --message "..."', file=sys.stderr)
    elif result.status == "waiting":
        print(
            f"Approve: {resume} --decision approve\n"
            f'Reject:  {resume} --decision reject --note "what to change"',
            file=sys.stderr,
        )
    elif result.status == "failed":
        print(f"Log: {run_log_path(result.thread_id)}", file=sys.stderr)
        print(f"Retry the failed step: {resume}", file=sys.stderr)
    elif result.follow_ups:
        print(f'Reply: {resume} --message "..."', file=sys.stderr)
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
