"""Other names for a file: the spellings Windows opens it under, and links."""

import os
import sys
from pathlib import Path


def short_name(path: Path) -> str | None:
    """The file's Windows 8.3 name (``ENV~1`` for ``.env``), or None where it has none."""
    if sys.platform != "win32":
        return None
    import ctypes

    buffer = ctypes.create_unicode_buffer(260)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, 260):
        return None
    name = Path(buffer.value).name
    return name if name.lower() != path.name.lower() else None


def spellings(path: Path) -> list[str]:
    """Names other than its own that open ``path`` on this system (none off Windows)."""
    if sys.platform != "win32":
        return []
    name = path.name
    others = [name.upper(), f"{name} ", f"{name}.", f"{name}::$DATA"]
    short = short_name(path)
    return [*others, short] if short else others


def link_folder(link: Path, target: Path) -> None:
    """Make ``link`` a folder that is really ``target``: a junction on Windows
    (no special rights needed), a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)
