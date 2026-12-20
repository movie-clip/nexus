"""Nexus: an engineering assistant. A LangGraph orchestrator sends Deep Agents
specialists to work on a project; every run is started by hand and saved, so it
can pause for approval and be resumed."""

import sys


def require_utf8_mode() -> None:
    """Refuse to load nexus when Python's UTF-8 mode is switched off.

    The mode is the default from Python 3.15 on, which nexus requires. In it,
    text read without a named encoding is UTF-8; without it, the Windows code
    page (cp1252). Deep Agents reads ripgrep's UTF-8 output that way, so with
    the mode off a search raised on a warning sign and failed a real run
    (2026-12-20), garbled a dash without saying so, and dropped the matches
    of a file with such a letter in its name.
    """
    if not sys.flags.utf8_mode:
        raise RuntimeError(
            "nexus needs Python's UTF-8 mode, which is switched off (PYTHONUTF8=0 or -X utf8=0). "
            "Without it the agents' file search misreads any text outside the Windows code "
            "page. Remove that setting."
        )


require_utf8_mode()
