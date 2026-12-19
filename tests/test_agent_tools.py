"""Which tools each agent has.

Deep Agents gives every agent all of its file tools and a ``task`` tool that
starts a sub-agent. nexus narrows that the documented way: an allowlist on
``FilesystemMiddleware`` for the file tools, and a harness profile that
switches off the default sub-agent, without which there is no ``task`` tool.
A tool nexus leaves out is not hidden from the model and then refused; it
does not exist in the agent.

The profile is chosen by the model's provider, for the whole process. So
nexus also checks every agent it builds, and refuses to build one whose tools
are not exactly the expected ones. Scripted models: no API calls.
"""

import pytest
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import ToolMessage
from pydantic import BaseModel

from nexus.agents import (
    ENGINEER_TOOLS,
    READ_ONLY_PERMISSIONS,
    StepLimit,
    batch_reviewer,
    built,
    file_tools,
    read_only_agent,
    skill_shelf,
    staged_engineer,
)
from nexus.models import make_model
from nexus.pipelines import ask, team
from nexus.run import open_runs_db, run_pipeline
from nexus.staging import Change, StagedBackend
from tests.fakes import (
    ScriptedModel,
    ScriptedOrchestrator,
    decide,
    final,
    reviewing,
    scripted,
    tool_call,
)

READ = {"ls", "read_file", "glob", "grep"}
CHANGE = READ | {"write_file", "edit_file", "delete"}
ARGS = {
    "write_file": {"file_path": "/new.txt", "content": "x"},
    "edit_file": {"file_path": "/A.cs", "old_string": "A", "new_string": "B"},
    "delete": {"file_path": "/A.cs"},
    "execute": {"command": "del A.cs"},
    "task": {"description": "write /new.txt", "subagent_type": "general-purpose"},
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
    assert registered(agent) == READ


def test_a_skill_shelf_adds_no_tool(project):
    model = scripted(final("ok"))
    with skill_shelf(["code-review"]) as skills:
        agent = reader("reviewer", project, model, skills)
        agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    assert set(model.seen_tools[0]) == READ
    assert registered(agent) == READ


def test_the_engineer_has_the_file_tools_and_no_shell(project, tmp_path):
    model = scripted(final("ok"))
    agent, _ = staged_engineer(
        str(project), str(tmp_path / "stage"), model, "You code.", StepLimit(10)
    )
    agent.invoke({"messages": [{"role": "user", "content": "go"}]})
    assert set(model.seen_tools[0]) == CHANGE
    assert registered(agent) == CHANGE


@pytest.mark.parametrize("kind", ["scout", "ask"])
@pytest.mark.parametrize("name", ["write_file", "edit_file", "delete", "execute", "task"])
def test_a_read_only_agent_that_calls_a_tool_it_lacks_gets_an_error(project, kind, name):
    """LangGraph's own answer for a tool that isn't there; it names the tools
    that are. For ``task`` it also means no sub-agent ran: one would have
    used up the scripted model's replies."""
    agent = reader(kind, project, scripted(tool_call(name, **ARGS[name]), final("tried")))
    (result,) = results(agent)
    assert result.status == "error"
    assert result.text == (
        f"Error: {name} is not a valid tool, try one of [ls, read_file, glob, grep]."
    )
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


@pytest.mark.parametrize("name", ["execute", "task"])
def test_the_engineer_that_calls_a_tool_it_lacks_gets_an_error(project, tmp_path, name):
    model = scripted(tool_call(name, **ARGS[name]), final("tried"))
    agent, backend = staged_engineer(
        str(project), str(tmp_path / "stage"), model, "You code.", StepLimit(10)
    )
    (result,) = results(agent)
    assert result.status == "error"
    assert result.text == (
        f"Error: {name} is not a valid tool, try one of "
        "[ls, read_file, write_file, edit_file, delete, glob, grep]."
    )
    assert backend.changes() == []
    assert (project / "A.cs").exists()


# --- the check on every agent nexus builds ------------------------------------------------


class OtherProvidersModel(ScriptedModel):
    """A model Deep Agents has no profile from nexus for."""

    def _get_ls_params(self, stop=None, **kwargs):
        return {**super()._get_ls_params(stop=stop, **kwargs), "ls_provider": "elsewhere"}


def test_an_agent_on_a_model_from_an_unlisted_provider_is_not_built(project, tmp_path):
    """Such a model would get Deep Agents' ``task`` tool back, and with it
    sub-agents whose model calls no step limit counts."""
    model = OtherProvidersModel(messages=iter([final("ok")]))
    wanted = (
        r"the scout agent has the tools \['glob', 'grep', 'ls', 'read_file', 'task'\], "
        r"not \['glob', 'grep', 'ls', 'read_file'\]"
    )
    with pytest.raises(RuntimeError, match=wanted):
        read_only_agent(str(project), model, "You read.", "scout", StepLimit(10))
    with pytest.raises(RuntimeError, match="the engineer agent has the tools .*'task'"):
        staged_engineer(str(project), str(tmp_path / "stage"), model, "You code.", StepLimit(10))
    with pytest.raises(RuntimeError, match="MODEL_PROVIDERS"):
        ask.build_agent(str(project), model, StepLimit(10))


def test_a_run_with_such_a_model_fails_at_that_step_and_says_why(project, tmp_path):
    scout = OtherProvidersModel(messages=iter([final("ok")]))
    orch = ScriptedOrchestrator(decide("scout", brief="Look."), decide("finish", answer="Done."))

    def model_for(role):
        if role == "review":
            return reviewing()  # every batch is reviewed (tests/test_team_review.py)
        return orch if role == "orchestrator" else scout

    graph = team.build(model_for=model_for, projects_dir=tmp_path / "projects").compile(name="team")
    inputs = {"request": "Look around", "project": str(project)}
    result = run_pipeline(graph, "t", inputs, open_runs_db())
    assert (result.status, result.failed_node) == ("failed", "scout")
    assert "the scout agent has the tools" in (result.error or "")
    assert "nexus.agents.MODEL_PROVIDERS" in (result.error or "")


def test_an_agent_that_lacks_a_tool_it_should_have_is_not_built(project):
    """Exactly the expected tools: one too few is as wrong as one too many."""
    agent = reader("scout", project, scripted(final("ok")))
    assert built(agent, "scout", READ) is agent
    with pytest.raises(RuntimeError, match="the engineer agent has the tools .*, not "):
        built(agent, "engineer", CHANGE)


def test_an_agent_whose_tools_cant_be_read_is_not_built():
    """The check reads them from the built graph. If a later Deep Agents or
    LangGraph keeps them elsewhere, nexus stops instead of running unchecked."""
    with pytest.raises(RuntimeError, match="can't read the tools of the scout agent"):
        built(object(), "scout", READ)

    class NoToolsNode:
        nodes: dict = {}

    with pytest.raises(RuntimeError, match="can't read the tools of the scout agent"):
        built(NoToolsNode(), "scout", READ)


def test_an_agent_on_nexuss_own_model_is_built(project, tmp_path):
    """Building makes no API call. This ties the real model's provider name
    to the one nexus registers the profile for."""
    model = make_model(api_key="not-a-key")
    agent = read_only_agent(str(project), model, "You read.", "scout", StepLimit(10))
    assert registered(agent) == READ
    engineer, _ = staged_engineer(
        str(project), str(tmp_path / "stage"), model, "You code.", StepLimit(10)
    )
    assert registered(engineer) == CHANGE


def test_the_reviewer_of_a_batch_has_the_four_read_tools_over_a_closed_batch(project, tmp_path):
    class Verdict(BaseModel):
        ok: bool

    before = (project / "A.cs").read_bytes().decode()
    model = scripted(tool_call("read_file", file_path="/A.cs"), final('{"ok": true}'))
    agent, changed = batch_reviewer(
        str(project),
        str(tmp_path / "stage"),
        [Change("/A.cs", before, "class B {}\n")],
        model,
        "You review.",
        StepLimit(5),
        Verdict,
    )
    out = agent.invoke({"messages": [{"role": "user", "content": "go"}]})

    assert changed == []
    assert registered(agent) == READ
    assert set(model.seen_tools[0]) == READ  # the verdict is not asked for with an extra tool
    assert out["structured_response"] == Verdict(ok=True)
    (read,) = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert "class B {}" in read.content
    assert before == (project / "A.cs").read_bytes().decode()


def test_a_batch_reviewer_names_the_files_that_no_longer_match_the_batch(project, tmp_path):
    class Verdict(BaseModel):
        ok: bool

    _, changed = batch_reviewer(
        str(project),
        str(tmp_path / "stage"),
        [Change("/A.cs", "something else\n", "class B {}\n")],
        scripted(),
        "You review.",
        StepLimit(5),
        Verdict,
    )
    assert changed == ["/A.cs"]


def test_the_batch_a_reviewer_reads_is_closed(project, tmp_path, monkeypatch):
    class Verdict(BaseModel):
        ok: bool

    sealed = []
    seal = StagedBackend.seal

    def recording(backend):
        sealed.append(backend)
        seal(backend)

    monkeypatch.setattr(StagedBackend, "seal", recording)
    batch_reviewer(
        str(project), str(tmp_path / "stage"), [], scripted(), "You review.", StepLimit(5), Verdict
    )

    (backend,) = sealed
    assert backend.write("/New.cs", "x").error == (
        "Error: '/New.cs' can't be changed: this batch is closed"
    )
