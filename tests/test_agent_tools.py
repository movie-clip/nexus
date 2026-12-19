"""Which tools each agent has.

Deep Agents gives every agent all of its file tools and a ``task`` tool that
starts a sub-agent. nexus narrows that the documented way: an allowlist on
``FilesystemMiddleware`` for the file tools. A tool outside the list is not
hidden from the model and then refused; it does not exist in the agent.
Scripted models: no API calls.
"""

import pytest
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import ToolMessage

from nexus.agents import (
    ENGINEER_TOOLS,
    READ_ONLY_PERMISSIONS,
    StepLimit,
    file_tools,
    read_only_agent,
    skill_shelf,
    staged_engineer,
)
from nexus.pipelines import ask
from tests.fakes import final, scripted, tool_call

READ = {"ls", "read_file", "glob", "grep"}
CHANGE = READ | {"write_file", "edit_file", "delete"}
ARGS = {
    "write_file": {"file_path": "/new.txt", "content": "x"},
    "edit_file": {"file_path": "/A.cs", "old_string": "A", "new_string": "B"},
    "delete": {"file_path": "/A.cs"},
    "execute": {"command": "del A.cs"},
}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "A.cs").write_text("class A {}\n")
    return root


def registered(agent) -> set[str]:
    """Every tool the agent can run, offered to the model or not."""
    return set(agent.nodes["tools"].bound.tools_by_name)


def reader(kind: str, project, model, skills=None):
    limit = StepLimit(10)
    if kind == "ask":
        return ask.build_agent(str(project), model, limit)
    return read_only_agent(str(project), model, "You read.", kind, limit, skills)


def results(agent) -> list[ToolMessage]:
    out = agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    return [m for m in out["messages"] if isinstance(m, ToolMessage)]


@pytest.mark.parametrize("kind", ["scout", "reviewer", "ask"])
def test_a_read_only_agent_has_the_four_read_tools_and_no_other_file_tool(project, kind):
    model = scripted(final("ok"))
    agent = reader(kind, project, model)
    agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    assert set(model.seen_tools[0]) == READ
    assert registered(agent) - {"task"} == READ


def test_a_skill_shelf_adds_no_tool(project):
    model = scripted(final("ok"))
    with skill_shelf(["code-review"]) as skills:
        agent = reader("reviewer", project, model, skills)
        agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    assert set(model.seen_tools[0]) == READ
    assert registered(agent) - {"task"} == READ


def test_the_engineer_has_the_file_tools_and_no_shell(project, tmp_path):
    model = scripted(final("ok"))
    agent, _ = staged_engineer(
        str(project), str(tmp_path / "stage"), model, "You code.", StepLimit(10)
    )
    agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    assert set(model.seen_tools[0]) == CHANGE
    assert registered(agent) - {"task"} == CHANGE


@pytest.mark.parametrize("kind", ["scout", "ask"])
@pytest.mark.parametrize("name", ["write_file", "edit_file", "delete", "execute"])
def test_a_read_only_agent_that_calls_a_tool_it_lacks_gets_an_error(project, kind, name):
    """LangGraph's own answer for a tool that isn't there; it names the tools that are."""
    agent = reader(kind, project, scripted(tool_call(name, **ARGS[name]), final("tried")))
    (result,) = results(agent)
    assert result.status == "error"
    assert result.text.startswith(f"Error: {name} is not a valid tool, try one of [ls, read_file,")
    assert sorted(p.name for p in project.iterdir()) == ["A.cs"]
    assert (project / "A.cs").read_text() == "class A {}\n"


def test_the_file_tools_carry_the_permission_rules_themselves(project):
    """Deep Agents' docs say file tools that replace the default ones don't
    get the rules given to ``create_deep_agent``, so nexus gives them to both.
    Here the agent itself is given none (the other half:
    ``test_read_only_permissions_deny_writes_on_their_own`` in ``test_ask``)."""
    backend = FilesystemBackend(root_dir=project, virtual_mode=True)
    model = scripted(tool_call("write_file", **ARGS["write_file"]), final("tried"))
    agent = create_deep_agent(
        model=model,
        backend=backend,
        middleware=[file_tools(backend, ENGINEER_TOOLS, READ_ONLY_PERMISSIONS)],
    )
    (result,) = results(agent)
    assert result.text == "Error: permission denied for write on /new.txt"
    assert not (project / "new.txt").exists()


def test_the_engineer_that_calls_the_shell_gets_an_error(project, tmp_path):
    model = scripted(tool_call("execute", **ARGS["execute"]), final("tried"))
    agent, backend = staged_engineer(
        str(project), str(tmp_path / "stage"), model, "You code.", StepLimit(10)
    )
    (result,) = results(agent)
    assert result.status == "error"
    assert result.text.startswith("Error: execute is not a valid tool, try one of [ls, read_file,")
    assert backend.changes() == []
    assert (project / "A.cs").exists()
