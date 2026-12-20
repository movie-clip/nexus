"""nexus runs in Python's UTF-8 mode, and says so when it is switched off."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

import nexus


def python(*args: str) -> subprocess.CompletedProcess[bytes]:
    """This Python, started fresh, without a UTF-8 setting of the caller's."""
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONUTF8"}
    return subprocess.run([sys.executable, *args], capture_output=True, env=env)


def test_python_is_in_utf8_mode_without_being_asked():
    """The default from Python 3.15 on, which nexus requires: text a library
    reads without naming an encoding (ripgrep's output, in Deep Agents) is
    UTF-8, not the Windows code page."""
    done = python("-c", "import sys; print(sys.flags.utf8_mode)")
    assert done.stdout.strip() == b"1"


def test_nexus_loads_in_utf8_mode():
    assert python("-c", "import nexus").returncode == 0


@pytest.mark.parametrize("module", ["nexus", "nexus.pipelines.team", "nexus.resume"])
def test_nexus_does_not_load_with_utf8_mode_switched_off(module):
    done = python("-X", "utf8=0", "-c", f"import {module}")
    assert done.returncode != 0
    assert b"RuntimeError: nexus needs Python's UTF-8 mode" in done.stderr


def test_the_refusal_says_how_it_was_switched_off(monkeypatch):
    monkeypatch.setattr(nexus, "sys", SimpleNamespace(flags=SimpleNamespace(utf8_mode=0)))
    with pytest.raises(RuntimeError) as refused:
        nexus.require_utf8_mode()
    assert str(refused.value) == (
        "nexus needs Python's UTF-8 mode, which is switched off (PYTHONUTF8=0 or -X utf8=0). "
        "Without it the agents' file search misreads any text outside the Windows code "
        "page. Remove that setting."
    )


def test_nothing_is_refused_in_utf8_mode(monkeypatch):
    monkeypatch.setattr(nexus, "sys", SimpleNamespace(flags=SimpleNamespace(utf8_mode=1)))
    nexus.require_utf8_mode()
