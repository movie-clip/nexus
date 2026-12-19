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

* ``Private`` holds what no agent may open in one project: secrets files,
  and the files the project's config marks private (its ``private`` patterns).
  It judges the canonical path too, so a private file is refused under every
  spelling and through every link, and no listing or search shows it.
* ``refuse_read`` and ``refuse_change`` are the whole rule for one located
  file. A file can have a second name, a hard link, which no path shows:
  ``/notes.txt`` may be another name of ``/.env``. So for a file with more
  than one name they list the names (``names_of``) and judge each one.

``ProjectFiles`` is a read-only Deep Agents backend built on them: the scout,
the reviewer and the ask agent read the project through it, and so does the
engineer's ``StagedBackend`` (``nexus.staging``). Deep Agents' own permission
rules (``nexus.agents``) still run first, on the path as the agent wrote it;
this is the layer under them, at the point where a file is opened.

A file's names are listed on Windows only; other systems have no call for
it, so there a hard link to a secrets file under another name reads as an
ordinary file.
"""

import ctypes
import dataclasses
import functools
import os
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import wcmatch.glob as wcglob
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


# How ``private`` patterns are matched: as Deep Agents matches the paths of
# its permission rules (``**`` crosses folders, a ``*`` also matches a name
# that starts with a dot, ``{a,b}`` is either), and in any case, as Windows
# opens files.
PRIVATE_FLAGS = wcglob.BRACE | wcglob.GLOBSTAR | wcglob.DOTGLOB | wcglob.IGNORECASE


@dataclasses.dataclass(frozen=True)
class Private:
    """What no agent may open in one project: secrets files (``is_secret``),
    and what the project's config marks private.

    ``patterns`` is the config's ``private`` list (``projects/<name>.toml``).
    Each is a glob from the project root, with ``/`` between folders:
    ``docs/statements``, ``data/**/*.csv``. A ``*`` stays inside one folder
    and ``**`` crosses folders; a pattern that matches a folder covers
    everything in it. All of its methods take a canonical path (``locate``).
    """

    patterns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for pattern in self.patterns:
            problem = _pattern_problem(pattern)
            if problem:
                raise ValueError(f"private pattern {pattern!r} {problem}")

    def marked(self, path: str) -> bool:
        """Whether the path, or a folder it is in, matches one of the patterns."""
        parts = PurePosixPath(path).parts[1:]
        globs = [f"/{pattern}" for pattern in self.patterns]
        return any(
            wcglob.globmatch("/" + "/".join(parts[:depth]), globs, flags=PRIVATE_FLAGS)
            for depth in range(1, len(parts) + 1)
        )

    def hidden(self, path: str) -> bool:
        """Whether no agent may open, list or find the file at this path."""
        return is_secret(path) or self.marked(path)

    def globs(self) -> list[str]:
        """The same files as patterns for Deep Agents' permission rules, which
        run first, on the path as the agent wrote it (``nexus.agents``): the
        secrets files, then each pattern and everything under what it matches."""
        own = [glob for pattern in self.patterns for glob in (f"/{pattern}", f"/{pattern}/**")]
        return [*SECRET_GLOBS, *own]


def _pattern_problem(pattern: str) -> str | None:
    """Why a ``private`` pattern can't be used, or None. A pattern is a plain
    path from the project root; Deep Agents' permission rules refuse ``..``
    and ``~`` in theirs, and get these patterns too."""
    if pattern != pattern.strip():
        return "starts or ends with a space"
    if "\\" in pattern:
        return "has a backslash: write / between folders"
    if pattern.startswith("/") or ":" in pattern:
        return "must start at the project folder, like docs/statements"
    if any(part in ("", ".", "..", "~") for part in pattern.split("/")):
        return "must be a plain path: not empty, no '.', '..' or '~', and no / at the end"
    return None


def refuse_read(root: Path, real: Path, path: str, private: Private) -> None:
    """Raise ``PathRefused`` if no agent may open this file. ``real`` and
    ``path`` are what ``locate`` returned for it."""
    _refuse(root, real, path, private, changing=False)


def refuse_change(root: Path, real: Path, path: str, private: Private) -> None:
    """Raise ``PathRefused`` if no agent may change this file. ``real`` and
    ``path`` are what ``locate`` returned for it."""
    _refuse(root, real, path, private, changing=True)


def _refuse(root: Path, real: Path, path: str, private: Private, changing: bool) -> None:
    found = _forbidden(path, private, changing)
    if found:
        raise PathRefused(f"'{path}' is {found[0]}; agents may not {found[2]} it")
    for name in _other_names(real, path):
        # A name outside the project can only be judged by the name itself.
        inside = name.is_relative_to(root)
        other = "/" + (name.relative_to(root).as_posix() if inside else name.name)
        found = _forbidden(other, private if inside else Private(), changing and inside)
        if found:
            raise PathRefused(
                f"'{path}' is another name of {found[1]}; agents may not {found[2]} it"
            )


def _forbidden(path: str, private: Private, changing: bool) -> tuple[str, str, str] | None:
    """Why no agent may open the file at a canonical path, or with ``changing``
    change it: what the file is, the same after "another name of", and what
    agents may not do. None if they may."""
    if is_secret(path):
        return "a secrets file", "a secrets file", "open"
    if private.marked(path):
        return "private in this project", "a file that is private in this project", "open"
    if changing and in_git(path):
        return "inside a .git folder", "a file inside a .git folder", "change"
    return None


def _other_names(real: Path, path: str) -> list[Path]:
    """Every name of a file that has more than one (hard links), itself
    included; none for a file with one name, or for no file. ``PathRefused``
    when the file has more and they can't be listed: it is not opened then."""
    if sys.platform != "win32":
        return []
    try:
        if os.stat(real).st_nlink == 1:
            return []
        names = names_of(real)
    except FileNotFoundError:
        return []  # nothing to open; or a new file, which has no other name
    except OSError:
        names = []
    # The list must hold the file itself, or it is not this file's list.
    if os.path.normcase(real) not in {os.path.normcase(name) for name in names}:
        raise PathRefused(
            f"'{path}' has more than one name and nexus could not list them; agents may not open it"
        )
    return names


FIRST_NAME_CHARS = 512  # the buffer for one name; it grows when a name is longer
_ERROR_HANDLE_EOF = 38
_ERROR_MORE_DATA = 234


def names_of(real: Path) -> list[Path]:
    """Every name of the file at ``real``: itself and its hard links, which
    are all on its volume. ``OSError`` when they can't be listed. Windows
    only (``FindFirstFileNameW``); other systems have no call that lists them."""
    if sys.platform != "win32":
        raise OSError("a file's names can be listed on Windows only")
    api = _kernel32()
    file = str(real)
    # Names come back from the volume's root, so find where that is.
    volume = ctypes.create_unicode_buffer(len(file) + 1)
    if not api.GetVolumePathNameW(file, volume, len(volume)):
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_unicode_buffer(FIRST_NAME_CHARS)
    size = ctypes.c_ulong(len(buffer))
    no_handle = ctypes.c_void_p(-1).value
    handle = api.FindFirstFileNameW(file, 0, ctypes.byref(size), buffer)
    while handle == no_handle and ctypes.get_last_error() == _ERROR_MORE_DATA:
        buffer = ctypes.create_unicode_buffer(size.value)  # `size` is what it needs
        handle = api.FindFirstFileNameW(file, 0, ctypes.byref(size), buffer)
    if handle == no_handle:
        raise ctypes.WinError(ctypes.get_last_error())
    names = [buffer.value]
    try:
        while True:
            size = ctypes.c_ulong(len(buffer))
            if api.FindNextFileNameW(handle, ctypes.byref(size), buffer):
                names.append(buffer.value)
            elif ctypes.get_last_error() == _ERROR_MORE_DATA:
                buffer = ctypes.create_unicode_buffer(size.value)
            elif ctypes.get_last_error() == _ERROR_HANDLE_EOF:
                break
            else:
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        api.FindClose(handle)
    return [Path(volume.value.rstrip("\\") + name) for name in names]


@functools.cache
def _kernel32() -> Any:
    """Windows' kernel32 with the calls ``names_of`` makes, typed."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetVolumePathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    api.GetVolumePathNameW.restype = wintypes.BOOL
    api.FindFirstFileNameW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.LPDWORD,
        wintypes.LPWSTR,
    ]
    api.FindFirstFileNameW.restype = wintypes.HANDLE
    api.FindNextFileNameW.argtypes = [wintypes.HANDLE, wintypes.LPDWORD, wintypes.LPWSTR]
    api.FindNextFileNameW.restype = wintypes.BOOL
    api.FindClose.argtypes = [wintypes.HANDLE]
    api.FindClose.restype = wintypes.BOOL
    return api


READ_ONLY = "Error: this agent can read the project but not change it"


class ProjectFiles(BackendProtocol):
    """The project, read-only: plain paths, inside the root, never a secrets
    file or one the project marks private (``private``)."""

    def __init__(self, project: str | Path, private: Private | None = None) -> None:
        self.root = real_root(project)
        self.private = private or Private()
        self.files = FilesystemBackend(root_dir=self.root, virtual_mode=True)

    def readable(self, virtual: str) -> str:
        """The canonical path of something an agent may read, or ``PathRefused``."""
        real, path = locate(self.root, virtual)
        refuse_read(self.root, real, path, self.private)
        return path

    def _listed(self) -> Callable[[str], bool]:
        """A check for the paths of one listing: whether an agent may see the
        name. A listing can reach a file through a linked folder, so each
        path is judged by its folder's real place (looked up once a folder)."""
        folders: dict[str, str | None] = {}

        def shown(listed: str) -> bool:
            path = PurePosixPath(listed)
            folder = str(path.parent)
            if folder not in folders:
                try:
                    folders[folder] = locate(self.root, folder)[1]
                except PathRefused:
                    folders[folder] = None  # leads outside the project
            real_folder = folders[folder]
            if real_folder is None:
                return False
            return not self.private.hidden(str(PurePosixPath(real_folder) / path.name))

        return shown

    def _searched(self) -> Callable[[str], bool]:
        """A check for the files of one text search: whether an agent may see
        text from the file. Each file is judged as when it is read."""
        files: dict[str, bool] = {}

        def shown(found: str) -> bool:
            if found not in files:
                try:
                    self.readable(found)
                    files[found] = True
                except PathRefused:
                    files[found] = False
            return files[found]

        return shown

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
                real, path = locate(self.root, given)
            except PathRefused:
                responses.append(FileDownloadResponse(path=given, error="invalid_path"))
                continue
            try:
                refuse_read(self.root, real, path, self.private)
            except PathRefused:
                responses.append(FileDownloadResponse(path=given, error="permission_denied"))
            else:
                responses.extend(self.files.download_files([path]))
        return responses

    def ls(self, path: str) -> LsResult:
        try:
            result = self.files.ls(self.readable(path))
        except PathRefused as exc:
            return LsResult(error=str(exc))
        if not result.entries:
            return result
        shown = self._listed()
        return dataclasses.replace(result, entries=[e for e in result.entries if shown(e["path"])])

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        try:
            result = self.files.glob(pattern, None if path is None else self.readable(path))
        except PathRefused as exc:
            return GlobResult(error=str(exc))
        if not result.matches:
            return result
        shown = self._listed()
        return dataclasses.replace(result, matches=[m for m in result.matches if shown(m["path"])])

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
        if not result.matches:
            return result
        # ripgrep skips dot files; Deep Agents' search without it doesn't.
        shown = self._searched()
        return dataclasses.replace(result, matches=[m for m in result.matches if shown(m["path"])])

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
