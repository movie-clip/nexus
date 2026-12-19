"""A Deep Agents backend that stages writes instead of touching the project.

The engineer agent sees the project through ``StagedBackend``:

* ``read_file`` shows the staged version of a file once the agent changed it,
  otherwise the project's file;
* ``write_file`` / ``edit_file`` / ``delete`` only record the change, in a
  staging folder outside the project;
* ``ls`` / ``glob`` / ``grep`` show the project as it was before the agent's
  changes.

When the agent is done, ``changes()`` returns the batch as before/after text,
which the user approves or rejects as a whole; ``apply_changes`` writes an
approved batch to the project. ``restage`` puts a batch back, for an agent that
revises it or (after ``seal``, which refuses every further change) only reads it.
``undo_changes`` puts a written batch back, when a check of the project failed
with it.

Line endings are kept line by line (``restore_endings``): files can mix CRLF
and LF, and the review diff doesn't show endings, so any ending the change
didn't need to touch must stay byte-identical. Deep Agents' own ``edit`` reads
with universal newlines and writes back with ``\\n``, which would turn a
one-line edit of a CRLF file into a whole-file change.

Only UTF-8 text can be changed: for a file in another encoding, or a binary
file, ``write_file``, ``edit_file`` and ``delete`` return an error.

Paths follow the one rule in ``nexus.project_fs``: the real file a path means
decides. A change is refused when that file is outside the project, is a
secrets file or one the project marks private (``Private``), or is inside a
``.git`` folder, under any spelling; and a file
has one entry in the batch however the agent spells its name. ``apply_changes``
checks every path again before it writes anything.
"""

import contextlib
import difflib
import os
from dataclasses import dataclass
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
from deepagents.backends.utils import perform_string_replacement

from nexus.project_fs import (
    PathRefused,
    Private,
    ProjectFiles,
    locate,
    real_root,
    refuse_change,
)


@dataclass(frozen=True)
class Change:
    """One file in a staged batch. ``None`` means the file does not exist."""

    path: str
    before: str | None
    after: str | None


class StagedBackend(BackendProtocol):
    def __init__(
        self, project: str | Path, staging_dir: str | Path, private: Private | None = None
    ) -> None:
        self.root = real_root(project)
        self.stage_root = Path(staging_dir).resolve()
        self.private = private or Private()
        # Reads of the project; refuses secrets files and the project's private ones.
        self.base = ProjectFiles(self.root, self.private)
        self.stage = FilesystemBackend(root_dir=self.stage_root, virtual_mode=True)
        self.touched: set[str] = set()  # staged writes and edits, by canonical path
        self.deleted: set[str] = set()
        self.sealed = False  # see seal
        # The batch's name for each file it holds, by its name with case folded
        # where file names ignore case: `/New.cs` and `/new.cs` are one file there.
        self._names: dict[str, str] = {}

    # --- paths ----------------------------------------------------------------

    def _name(self, file_path: str) -> str:
        """The one canonical path of the file an agent named, or ``PathRefused``."""
        _, path = locate(self.root, file_path)
        return self._names.get(os.path.normcase(path), path)

    def _changeable(self, file_path: str) -> str:
        """``_name`` for a file the agent wants to change; ``PathRefused`` if it may not."""
        real, path = locate(self.root, file_path)
        if self.sealed:
            raise PathRefused(f"'{path}' can't be changed: this batch is closed")
        refuse_change(self.root, real, path, self.private)
        return self._names.setdefault(os.path.normcase(path), path)

    def _project_file(self, path: str) -> Path:
        """The project's file for a canonical path."""
        return self.root.joinpath(*PurePosixPath(path).parts[1:])

    def _staged_file(self, path: str) -> Path:
        return self.stage_root.joinpath(*PurePosixPath(path).parts[1:])

    # --- reads: staged version first ------------------------------------------

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        try:
            path = self._name(file_path)
        except PathRefused as exc:
            return ReadResult(error=str(exc))
        if path in self.deleted:
            return ReadResult(error=f"File '{path}' not found")
        if path in self.touched:
            return self.stage.read(path, offset, limit)
        return self.base.read(path, offset, limit)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses = []
        for given in paths:
            try:
                path = self._name(given)
            except PathRefused:
                responses.append(FileDownloadResponse(path=given, error="invalid_path"))
                continue
            if path in self.deleted:
                responses.append(FileDownloadResponse(path=path, error="file_not_found"))
            elif path in self.touched:
                responses.extend(self.stage.download_files([path]))
            else:
                responses.extend(self.base.download_files([path]))
        return responses

    def ls(self, path: str) -> LsResult:
        return self.base.ls(path)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        return self.base.glob(pattern, path)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        return self.base.grep(pattern, path, glob, max_count=max_count, ignore_case=ignore_case)

    # --- writes: staged only --------------------------------------------------

    def write(self, file_path: str, content: str) -> WriteResult:
        try:
            path = self._changeable(file_path)
        except PathRefused as exc:
            return WriteResult(error=f"Error: {exc}")
        try:
            current = self._current_text(path)
        except UnicodeDecodeError:
            return WriteResult(error=_not_text(path))
        if current is not None:
            text = restore_endings(current, _to_lf(content))
        else:
            text = _with_ending(_to_lf(content), self._ending_for(path))
        self._put(self._staged_file(path), text)
        self.deleted.discard(path)
        self.touched.add(path)
        return WriteResult(path=path)

    def edit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        try:
            path = self._changeable(file_path)
        except PathRefused as exc:
            return EditResult(error=f"Error: {exc}")
        try:
            current = self._current_text(path)
        except UnicodeDecodeError:
            return EditResult(error=_not_text(path))
        if current is None:
            return EditResult(error=f"Error: File '{path}' not found")
        result = perform_string_replacement(
            _to_lf(current), _to_lf(old_string), _to_lf(new_string), replace_all
        )
        if isinstance(result, str):
            return EditResult(error=result)
        new_text, occurrences = result
        self._put(self._staged_file(path), restore_endings(current, new_text))
        self.touched.add(path)
        return EditResult(path=path, occurrences=int(occurrences))

    def delete(self, file_path: str) -> DeleteResult:
        try:
            path = self._changeable(file_path)
        except PathRefused as exc:
            return DeleteResult(error=f"Error: {exc}")
        target = self._project_file(path)
        if target.is_dir():
            return DeleteResult(error=f"Error: '{path}' is a directory; delete its files")
        exists_in_project = target.is_file()
        if not exists_in_project and path not in self.touched:
            return DeleteResult(error=f"Error: '{path}' not found")
        try:
            _read_raw(target)  # the batch records the deleted text
        except UnicodeDecodeError:
            return DeleteResult(error=_not_text(path))
        self.touched.discard(path)
        self._staged_file(path).unlink(missing_ok=True)
        if exists_in_project:
            self.deleted.add(path)
        return DeleteResult(path=path)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]

    # --- the batch ------------------------------------------------------------

    def changes(self) -> list[Change]:
        batch = []
        for path in sorted(self.touched | self.deleted):
            before = _read_raw(self._project_file(path))
            after = None if path in self.deleted else _read_raw(self._staged_file(path))
            if before != after:
                batch.append(Change(path, before, after))
        return batch

    def restage(self, batch: list[Change]) -> tuple[list[str], list[str]]:
        """Stage an earlier batch again (one that was not applied), so the
        agent revises it instead of making it anew.

        A change is staged only if the project's file still holds its
        ``before`` text (and is a file an agent may change). Returns (staged
        paths, skipped paths).
        """
        staged, skipped = [], []
        for change in batch:
            try:
                path = self._changeable(change.path)
                unchanged = _read_raw(self._project_file(path)) == change.before
            except (PathRefused, UnicodeDecodeError):
                skipped.append(change.path)
                continue
            if not unchanged:
                skipped.append(change.path)
                continue
            if change.after is None:
                self.deleted.add(path)
            else:
                self._put(self._staged_file(path), change.after)
                self.touched.add(path)
            staged.append(path)
        return staged, skipped

    def seal(self) -> None:
        """Close the batch: from now on every change is refused. For an agent
        that reads a batch and must not add to it (the review before approval)."""
        self.sealed = True

    # --- helpers --------------------------------------------------------------

    def _current_text(self, path: str) -> str | None:
        if path in self.deleted:
            return None
        return _read_raw(
            self._staged_file(path) if path in self.touched else self._project_file(path)
        )

    def _ending_for(self, path: str) -> str:
        """The line ending for a new file: a neighbour's with the same extension, else LF."""
        folder = self._project_file(path).parent
        if folder.is_dir():
            for sibling in sorted(folder.iterdir()):
                if sibling.is_file() and sibling.suffix == PurePosixPath(path).suffix:
                    try:
                        text = _read_raw(sibling)
                    except UnicodeDecodeError:
                        continue
                    if text is not None and "\n" in text:
                        return _ending_of(text)
        return "\n"

    @staticmethod
    def _put(target: Path, text: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="") as f:
            f.write(text)


def apply_changes(
    project: str | Path, batch: list[Change], private: Private | None = None
) -> tuple[list[str], list[str]]:
    """Write an approved batch to the project: all of it, or none of it.

    Every file must still hold the ``before`` text the user approved against.
    If any doesn't, nothing is written and those files are returned as
    conflicts. If a write fails partway, the files already written are put
    back and the error is raised. Re-applying a batch is safe: files already
    at ``after`` count as applied.
    Returns (applied paths, conflict paths); one of them is always empty.

    Every path is checked first, as when it was staged: a batch naming a file
    no agent may change (outside the project, a secrets file, one of the
    project's ``private`` files, inside ``.git``) raises ``PathRefused`` and
    nothing is written. Staging never makes one.
    """
    root = real_root(project)
    private = private or Private()
    targets = []
    for change in batch:
        target, path = locate(root, change.path)
        refuse_change(root, target, path, private)
        targets.append((change, target))
    current: dict[str, str | None] = {}
    conflicts = []
    for change, target in targets:
        try:
            current[change.path] = _read_raw(target)
        except UnicodeDecodeError:  # no longer text, so it changed
            conflicts.append(change.path)
            continue
        if current[change.path] not in (change.before, change.after):
            conflicts.append(change.path)
    if conflicts:
        return [], conflicts
    undo: list[tuple[Path, str | None]] = []
    try:
        for change, target in targets:
            if current[change.path] == change.after:
                continue
            undo.append((target, change.before))  # first, so a half-written file is put back too
            _set(target, change.after)
    except OSError:
        for target, before in reversed(undo):
            with contextlib.suppress(OSError):
                _set(target, before)
        raise
    return [change.path for change in batch], []


def new_folders(project: str | Path, batch: list[Change]) -> list[str]:
    """The folders that writing ``batch`` will create: the ones above its files
    that don't exist yet, as project paths, each before the folders inside it.

    Asked before the batch is written, so that ``undo_changes`` can remove
    them again. Paths are checked as ``apply_changes`` checks them.
    """
    root = real_root(project)
    folders: dict[str, None] = {}  # in the order found, each once
    for change in batch:
        if change.after is None:
            continue
        _, path = locate(root, change.path)
        above = PurePosixPath(path).parts[1:-1]
        for depth in range(1, len(above) + 1):
            if not root.joinpath(*above[:depth]).exists():
                folders["/" + "/".join(above[:depth])] = None
    return list(folders)


def undo_changes(
    project: str | Path, batch: list[Change], folders: list[str], private: Private | None = None
) -> tuple[list[str], list[str]]:
    """Put a written batch back: every file as it was before, or none.

    ``apply_changes`` the other way round, with the same checks. Every file
    must still hold the ``after`` text that was written (or already its
    ``before`` text: undoing twice is safe). If any doesn't, something
    changed it since, so nothing is put back and those files are returned as
    conflicts. Then the ``folders`` the batch created (``new_folders``) are
    removed, innermost first, each only if it is empty.
    Returns (restored paths, conflict paths); one of them is always empty.
    """
    backwards = [Change(change.path, change.after, change.before) for change in batch]
    restored, conflicts = apply_changes(project, backwards, private)
    if not conflicts:
        root = real_root(project)
        for folder in reversed(folders):
            with contextlib.suppress(OSError, PathRefused):  # not empty, or gone: leave it
                locate(root, folder)[0].rmdir()
    return restored, conflicts


def _set(target: Path, text: str | None) -> None:
    """Make the file hold ``text``; ``None`` removes it."""
    if text is None:
        target.unlink(missing_ok=True)
    else:
        StagedBackend._put(target, text)


def _read_raw(path: Path) -> str | None:
    """File text with its line endings untouched; None if it doesn't exist.

    Raises ``UnicodeDecodeError`` for a file that isn't UTF-8 text (another
    encoding, or binary). The tools turn that into an error the agent can
    read, as Deep Agents' own ``FilesystemBackend`` does.
    """
    if not path.is_file():
        return None
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def _not_text(file_path: str) -> str:
    return f"Error: '{file_path}' is not UTF-8 text, so it can't be changed"


def restore_endings(original: str, new_lf: str) -> str:
    """Give ``new_lf`` (LF-only text) the original file's line endings, line by line.

    Files can mix CRLF and LF. Lines the change didn't touch keep their exact
    original ending; a changed line takes the ending of the line it replaced;
    an inserted line takes the ending of the line before it. Only where there
    is no such line does the file's majority ending apply.
    """
    old_lines = original.splitlines(keepends=True)
    old_text = [line.rstrip("\r\n") for line in old_lines]
    old_end = [line[len(text) :] for line, text in zip(old_lines, old_text, strict=True)]
    new_lines = new_lf.splitlines(keepends=True)
    new_text = [line.rstrip("\n") for line in new_lines]
    has_end = [line.endswith("\n") for line in new_lines]
    majority = _ending_of(original)

    def ending_at(i: int) -> str:
        return old_end[i] if 0 <= i < len(old_end) and old_end[i] else majority

    out = []
    matcher = difflib.SequenceMatcher(a=old_text, b=new_text, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        for k, j in enumerate(range(j1, j2)):
            if tag == "equal":
                source = i1 + k
            elif tag == "replace":
                source = min(i1 + k, i2 - 1)
            else:  # insert: follow the line before
                source = i1 - 1 if i1 > 0 else i1
            out.append(new_text[j] + (ending_at(source) if has_end[j] else ""))
    return "".join(out)


def _ending_of(text: str) -> str:
    """The file's majority line ending (LF on a tie or with no line breaks)."""
    crlf = text.count("\r\n")
    return "\r\n" if crlf > text.count("\n") - crlf else "\n"


def _to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _with_ending(text: str, ending: str) -> str:
    return text if ending == "\n" else text.replace("\n", ending)
