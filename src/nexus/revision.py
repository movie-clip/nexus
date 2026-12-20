"""Where a request's project stood when it began.

A request can be run again later, as a test case, only from the commit it ran
on. So every pipeline that works on a project starts a request at ``begin``,
which records the project's commit and whether the folder also held changes
git reports (then the commit alone doesn't reproduce it), and the commit of
nexus itself. It also records which of the project's files held those changes:
a change the team makes to one of them later can't be told from the user's own
(``nexus.pipelines.team`` asks before it writes such a file).
"""

import functools
import logging
from typing import TypedDict

from nexus import commands
from nexus.run import NEXUS_ROOT

log = logging.getLogger("nexus.revision")


class Revision(TypedDict):
    """Where the project, and nexus itself, stood when a request began.

    A commit is None when the folder isn't a git repository (or has no commit
    yet). ``dirty``: git reported changes that were not committed, so the
    commit alone doesn't reproduce what the request ran on. ``uncommitted``:
    the files in the project's folder that held them, as paths from that
    folder (``commands.uncommitted_files``); ``dirty`` is about the whole
    repository, so it can be true with none of them in the project.
    """

    commit: str | None
    dirty: bool
    uncommitted: list[str]
    nexus_commit: str | None
    nexus_dirty: bool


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
        "uncommitted": commands.uncommitted_files(project) or [],
        "nexus_commit": nexus_commit,
        "nexus_dirty": nexus_dirty,
    }


class HasProject(TypedDict):
    """What ``begin`` reads of a pipeline's state."""

    project: str


def begin(state: HasProject) -> dict:
    """A pipeline's first step: record where the project stands as the request
    starts, in the state's ``revision``. Read once: a resume doesn't pass
    through here again."""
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
