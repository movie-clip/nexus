"""A read tool that fails on a file goes back to the agent as a failed call, so
the agent can get what it needs another way. Every other error still stops the
run (LangChain's ``ToolErrorMiddleware``, set up in ``nexus.agents.StepLimit``).

A real run lost a scout's twelve calls to one search that raised
(impact-match-architecture, 2026-12-20)."""

import logging

import pytest
from langchain_core.messages import ToolMessage

from nexus.agents import StepLimit, read_only_agent, run_agent, staged_engineer
from nexus.project_fs import ProjectFiles
from nexus.staging import StagedBackend
from tests.fakes import final, scripted, tool_call

SECRET = "the bytes it was reading"
MISREAD = UnicodeDecodeError("charmap", SECRET.encode(), 3, 4, "character maps to <undefined>")
CALLS = {
    "grep": ("grep", {"pattern": "class"}),
    "read": ("read_file", {"file_path": "/A.cs"}),
    "ls": ("ls", {"path": "/"}),
}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "A.cs").write_bytes(b"class A {}\n")
    return root


def raising(monkeypatch, backend: type, method: str, error: BaseException) -> None:
    def fail(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(backend, method, fail)


def scout(project, model, limit):
    return read_only_agent(str(project), model, "You explore.", "scout", limit)


def tool_messages(model) -> list[ToolMessage]:
    """What the tools answered, as the model saw it on its last call."""
    return [m for m in model.seen_prompts[-1] if isinstance(m, ToolMessage)]


@pytest.mark.parametrize("method", list(CALLS))
@pytest.mark.parametrize(
    "error", [MISREAD, PermissionError(13, "Permission denied", "A.cs"), OSError("disk")]
)
def test_a_read_tool_that_fails_on_a_file_is_reported_to_the_agent(
    project, monkeypatch, caplog, method, error
):
    raising(monkeypatch, ProjectFiles, method, error)
    tool, args = CALLS[method]
    model = scripted(tool_call(tool, **args), final("A.cs holds class A."))
    limit = StepLimit(5)
    with caplog.at_level(logging.WARNING, logger="nexus.agents"):
        text, _ = run_agent(scout(project, model, limit), "Look.", limit)

    kind = type(error).__name__
    (told,) = tool_messages(model)
    assert told.status == "error"
    assert told.content == (
        f"`{tool}` failed inside the tool ({kind}). This call returned nothing, which "
        "says nothing about the files. Get what you need another way (another tool, a "
        "narrower path, one file at a time), and say in your report that this call failed."
    )
    assert text == (
        "A.cs holds class A.\n\n"
        f"(1 tool call failed inside the tool and returned nothing: {tool} ({kind}). The "
        "agent was told. The run's log has the error.)"
    )
    assert limit.failed_tools == [f"{tool} ({kind})"]
    (warning,) = [r for r in caplog.records if r.name == "nexus.agents"]
    assert warning.levelno == logging.WARNING
    assert warning.getMessage() == f"{tool} failed ({kind}); the agent was told and goes on"
    assert warning.exc_info is not None and warning.exc_info[1] is error  # the traceback is kept


def test_a_glob_that_fails_is_reported_by_deep_agents_itself(project, monkeypatch):
    """Deep Agents' ``glob`` tool catches its backend's errors (0.7.53); the
    other three read tools let them through."""
    raising(monkeypatch, ProjectFiles, "glob", OSError("disk"))
    model = scripted(tool_call("glob", pattern="*.cs"), final("Done."))
    limit = StepLimit(5)
    text, _ = run_agent(scout(project, model, limit), "Look.", limit)
    (told,) = tool_messages(model)
    assert (told.status, told.content) == ("error", "Error: glob failed: disk")
    assert (text, limit.failed_tools) == ("Done.", [])


def test_the_agent_is_not_shown_what_the_error_carries(project, monkeypatch):
    """Only the kind of error: a decode error holds the bytes it was reading."""
    raising(monkeypatch, ProjectFiles, "grep", MISREAD)
    model = scripted(tool_call("grep", pattern="class"), final("Done."))
    limit = StepLimit(5)
    text, _ = run_agent(scout(project, model, limit), "Look.", limit)
    assert SECRET not in str(model.seen_prompts[-1])
    assert SECRET not in text and "charmap" not in text


def test_every_failed_call_is_counted(project, monkeypatch):
    raising(monkeypatch, ProjectFiles, "grep", MISREAD)
    raising(monkeypatch, ProjectFiles, "ls", OSError("disk"))
    model = scripted(
        tool_call("grep", pattern="class"),
        tool_call("ls", path="/"),
        tool_call("grep", pattern="A"),
        final("Done."),
    )
    limit = StepLimit(5)
    text, _ = run_agent(scout(project, model, limit), "Look.", limit)
    assert text == (
        "Done.\n\n"
        "(3 tool calls failed inside the tool and returned nothing: grep "
        "(UnicodeDecodeError), ls (OSError), grep (UnicodeDecodeError). The agent was told. "
        "The run's log has the error.)"
    )
    assert [m.status for m in tool_messages(model)] == ["error", "error", "error"]


def test_a_run_whose_tools_all_work_says_nothing_about_failures(project):
    model = scripted(tool_call("grep", pattern="class"), final("Done."))
    limit = StepLimit(5)
    text, _ = run_agent(scout(project, model, limit), "Look.", limit)
    assert text == "Done."
    assert limit.failed_tools == []
    assert [m.status for m in tool_messages(model)] == ["success"]


@pytest.mark.parametrize(
    "error", [RuntimeError("a bug"), ValueError("a bug"), KeyError("a bug"), TypeError("a bug")]
)
def test_any_other_error_in_a_read_tool_still_stops_the_run(project, monkeypatch, error):
    """A fault in nexus or in a library is not something the agent can work
    around: it must be seen and fixed."""
    raising(monkeypatch, ProjectFiles, "grep", error)
    model = scripted(tool_call("grep", pattern="class"), final("Done."))
    limit = StepLimit(5)
    with pytest.raises(type(error), match="a bug"):
        run_agent(scout(project, model, limit), "Look.", limit)
    assert limit.failed_tools == []


def test_the_engineers_read_tools_are_covered(project, tmp_path, monkeypatch):
    raising(monkeypatch, StagedBackend, "grep", MISREAD)
    model = scripted(tool_call("grep", pattern="class"), final("Changed nothing."))
    limit = StepLimit(5)
    agent, _ = staged_engineer(str(project), str(tmp_path / "s"), model, "You edit.", limit)
    text, _ = run_agent(agent, "Edit.", limit)
    assert limit.failed_tools == ["grep (UnicodeDecodeError)"]
    assert text.startswith("Changed nothing.\n\n(1 tool call failed inside the tool")


@pytest.mark.parametrize(
    ("method", "tool", "args"),
    [
        ("write", "write_file", {"file_path": "/B.cs", "content": "class B {}\n"}),
        ("edit", "edit_file", {"file_path": "/A.cs", "old_string": "A", "new_string": "B"}),
        ("delete", "delete", {"file_path": "/A.cs"}),
    ],
)
def test_a_tool_that_changes_files_still_stops_the_run(
    project, tmp_path, monkeypatch, method, tool, args
):
    """A write that failed partway may have left half a change in the batch;
    the engineer is not asked to carry on over that."""
    raising(monkeypatch, StagedBackend, method, OSError("disk full"))
    model = scripted(tool_call(tool, **args), final("Done."))
    limit = StepLimit(5)
    agent, _ = staged_engineer(str(project), str(tmp_path / "s"), model, "You edit.", limit)
    with pytest.raises(OSError, match="disk full"):
        run_agent(agent, "Edit.", limit)
    assert limit.failed_tools == []


def test_a_failed_call_uses_a_step_like_any_other(project, monkeypatch):
    raising(monkeypatch, ProjectFiles, "grep", MISREAD)
    model = scripted(tool_call("grep", pattern="class"), final("Out of steps."))
    limit = StepLimit(2)
    text, _ = run_agent(scout(project, model, limit), "Look.", limit)
    assert limit.reached
    assert "(Stopped at the step limit of 2 model calls" in text
    assert "(1 tool call failed inside the tool" in text
