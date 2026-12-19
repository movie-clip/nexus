"""The project's files as an agent may name and read them.

An agent names files by virtual path: ``/`` is the project root. A rule that
judges the spelling of such a path can be walked around. Windows opens one
file under many names (``.env``, ``.ENV``, ``.env ``, ``.env::$DATA``, the
short name ``ENV~1``), ``/C:/Users/x`` joined to the project folder is a path
on drive C, and a folder inside the project can be a link to one outside it.
So nexus decides on the real file:

* ``locate`` refuses the spellings Windows would rewrite (a ``:``, a name
  ending in a dot or a space), resolves what is left to the real file, and
  refuses it when that file is outside the project. It returns the file and
  its one canonical virtual path.
* ``is_secret`` and ``in_git`` judge that canonical path, so they hold for
  every spelling. A secrets file is one named ``.env``, ``.env.*``, ``.envrc``,
  ``.netrc``, ``.pypirc``, ``*.pem``, ``*.key``, ``*.pfx``, ``*.p12`` or an SSH
  private key's usual name (``id_rsa`` and the like).

``ProjectFiles`` is a read-only Deep Agents backend built on them: the scout,
the reviewer and the ask agent read the project through it, and so does the
engineer's ``StagedBackend`` (``nexus.staging``). Deep Agents' own permission
rules (``nexus.agents``) still run first, on the path as the agent wrote it;
this is the layer under them, at the point where a file is opened.

One thing a path can't show: a hard link to a secrets file under another name
reads as an ordinary file.
"""

import dataclasses
import os
from pathlib import Path, PurePosixPath

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)


class PathRefused(ValueError):
    """An agent named a path nexus won't use; the message is what the agent is told."""


def real_root(project: str | Path) -> Path:
    """The project folder as ``locate`` needs it: its real, absolute path."""
    return Path(os.path.realpath(project))


def locate(root: Path, virtual: str) -> tuple[Path, str]:
    """The real file a virtual path means, and its canonical virtual path.

    ``root`` comes from ``real_root``. Raises ``PathRefused`` for a path that
    isn't plain, or whose real file is outside the project. The file need not
    exist: a new file's canonical path is its folder's real path plus its name
    as written.
    """
    text = virtual.replace("\\", "/")
    if not text.startswith("/"):
        raise PathRefused(f"Path traversal not allowed: {virtual}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    for part in parts:
        if part in ("..", "~"):
            raise PathRefused(f"Path traversal not allowed: {virtual}")
        if ":" in part or any(ord(char) < 32 for char in part):
            raise PathRefused(
                f"'{virtual}' is not a plain path: a name can't contain ':' or control characters"
            )
        if part != part.rstrip(". "):
            raise PathRefused(
                f"'{virtual}' is not a plain path: a name can't end with a dot or a space"
            )
    real = Path(os.path.realpath(root.joinpath(*parts)))
    if not real.is_relative_to(root):
        raise PathRefused(f"'{virtual}' leads outside the project")
    if real == root:
        return real, "/"
    return real, "/" + real.relative_to(root).as_posix()


# Secrets files, by the file's own name: in any folder, in any case. ``.env``
# and ``.env.*`` are what the Deep Agents and Claude Code docs deny in their
# examples. The rest is nexus's own list (the user's decision, 2026-12-19):
# files that hold a shell's or a tool's tokens, and private keys.
SECRET_NAMES = frozenset(
    {".env", ".envrc", ".netrc", ".pypirc", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
)
SECRET_PREFIXES = (".env.",)
SECRET_SUFFIXES = (".pem", ".key", ".pfx", ".p12")

# The same list as glob patterns for Deep Agents' permission rules, which run
# first, on the path as the agent wrote it (``nexus.agents``).
SECRET_GLOBS = [
    *(f"/**/{name}" for name in sorted(SECRET_NAMES)),
    *(f"/**/{prefix}*" for prefix in SECRET_PREFIXES),
    *(f"/**/*{suffix}" for suffix in SECRET_SUFFIXES),
]


def is_secret(virtual: str) -> bool:
    """A secrets file: its name is in the list above. A folder with such a name
    doesn't make the files in it secret."""
    name = PurePosixPath(virtual).name.casefold()
    return (
        name in SECRET_NAMES or name.startswith(SECRET_PREFIXES) or name.endswith(SECRET_SUFFIXES)
    )


def in_git(virtual: str) -> bool:
    """Inside a ``.git`` folder, the project's own or a nested repository's."""
    return ".git" in (part.casefold() for part in PurePosixPath(virtual).parts)


def refuse_secret(path: str) -> None:
    """Raise ``PathRefused`` if this canonical path is a secrets file."""
    if is_secret(path):
        raise PathRefused(f"'{path}' is a secrets file; agents may not open it")


def refuse_change(path: str) -> None:
    """Raise ``PathRefused`` if no agent may change the file at this canonical path."""
    refuse_secret(path)
    if in_git(path):
        raise PathRefused(f"'{path}' is inside a .git folder; agents may not change it")


READ_ONLY = "Error: this agent can read the project but not change it"


class ProjectFiles(BackendProtocol):
    """The project, read-only: plain paths, inside the root, never a secrets file."""

    def __init__(self, project: str | Path) -> None:
        self.root = real_root(project)
        self.files = FilesystemBackend(root_dir=self.root, virtual_mode=True)

    def readable(self, virtual: str) -> str:
        """The canonical path of something an agent may read, or ``PathRefused``."""
        _, path = locate(self.root, virtual)
        refuse_secret(path)
        return path

    # --- reads ----------------------------------------------------------------

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        try:
            path = self.readable(file_path)
        except PathRefused as exc:
            return ReadResult(error=str(exc))
        return self.files.read(path, offset, limit)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses = []
        for given in paths:
            try:
                _, path = locate(self.root, given)
            except PathRefused:
                responses.append(FileDownloadResponse(path=given, error="invalid_path"))
                continue
            if is_secret(path):
                responses.append(FileDownloadResponse(path=given, error="permission_denied"))
            else:
                responses.extend(self.files.download_files([path]))
        return responses

    def ls(self, path: str) -> LsResult:
        try:
            return self.files.ls(self.readable(path))
        except PathRefused as exc:
            return LsResult(error=str(exc))

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        try:
            return self.files.glob(pattern, None if path is None else self.readable(path))
        except PathRefused as exc:
            return GlobResult(error=str(exc))

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        try:
            where = None if path is None else self.readable(path)
        except PathRefused as exc:
            return GrepResult(error=str(exc))
        result = self.files.grep(pattern, where, glob, max_count=max_count, ignore_case=ignore_case)
        # ripgrep skips dot files; Deep Agents' search without it doesn't.
        kept = [match for match in result.matches or [] if not is_secret(match["path"])]
        return dataclasses.replace(result, matches=kept) if result.matches else result

    # --- writes: never ----------------------------------------------------------

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=READ_ONLY)

    def edit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        return EditResult(error=READ_ONLY)

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=READ_ONLY)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]
