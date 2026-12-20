"""Continue a saved nexus run.

    python -m nexus.resume --thread team-20261007T163000 --decision approve
    python -m nexus.resume --thread team-20261007T163000 --decision reject --note "keep it"
    python -m nexus.resume --thread team-20261007T163000          # retry a failed step
    python -m nexus.resume --thread team-20261007T163000 --message "go with steps 1-3"
    python -m nexus.resume --thread team-20261007T163000 --message "the player only"
    python -m nexus.resume --thread team-20261007T163000 --show     # print it again

A run that paused for approval needs ``--decision``; one that paused with a
question of its own takes the answer as ``--message``, and the same request
goes on. A run that failed partway
is continued from the step that failed, keeping everything finished before it.
A completed team run takes a follow-up ``--message``: the team continues on the
same thread, with the earlier requests, answers and reports in view.
``--show`` runs nothing: it prints where the run stands, again: its answer, the
diff or command it is waiting on, or the step it stopped at and why.
The pipeline is the one the run was started with. Output and exit codes are
the same as ``python -m nexus``.
"""

import argparse
import logging
import sys

from nexus.__main__ import show
from nexus.errors import InputError
from nexus.run import (
    load_env,
    log_handler,
    logged_to_file,
    open_runs_db,
    resume_pipeline,
    saved_run,
    utf8_output,
)


def main(argv: list[str] | None = None) -> int:
    utf8_output()  # first: argparse's own messages can quote what was typed
    parser = argparse.ArgumentParser(
        prog="python -m nexus.resume",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--thread", required=True, help="the thread id the run printed")
    reply = parser.add_mutually_exclusive_group()
    reply.add_argument("--decision", choices=["approve", "reject"])
    reply.add_argument(
        "--message",
        help="in plain words: a follow-up to a completed run, or the answer to a question it asked",
    )
    reply.add_argument(
        "--show",
        action="store_true",
        help="print the run's answer, or what it is waiting on, again; runs nothing",
    )
    parser.add_argument("--note", default="", help="with --decision: guidance for the next step")
    parser.add_argument("--json", action="store_true", help="print the full run result as JSON")
    args = parser.parse_args(argv)
    if args.note and not args.decision:
        parser.error("--note goes with --decision")
    logging.basicConfig(level=logging.INFO, handlers=[log_handler()])
    load_env()

    decision = {"decision": args.decision, "note": args.note} if args.decision else None
    try:
        if args.show:
            result = saved_run(args.thread, open_runs_db())
        else:
            with logged_to_file(args.thread):
                result = resume_pipeline(
                    args.thread, decision, open_runs_db(), message=args.message
                )
    except InputError as exc:
        parser.error(str(exc))
    return show(result, as_json=args.json, saved=args.show)


if __name__ == "__main__":
    sys.exit(main())
