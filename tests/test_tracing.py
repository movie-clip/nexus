"""Tracing to Langfuse: off without keys, the whole team run when on, secrets
masked, and a Langfuse that is down never fails a run."""

import functools
import subprocess
import sys
import time
import uuid

import pytest
from langfuse import get_client
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nexus import tracing
from nexus.run import open_runs_db, run_pipeline
from tests.fakes import ScriptedOrchestrator, decide, final, scripted, tool_call
from tests.test_team_tester import make_graph, project  # noqa: F401 (fixture)

SECRET = "sk-ant-test-0123456789abcdef"


@pytest.fixture
def langfuse_keys(monkeypatch):
    # The SDK keeps one client per public key for the whole process, so each
    # test gets its own key and shuts its client down afterwards.
    public_key = f"pk-lf-test-{uuid.uuid4().hex}"
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public_key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")  # local; spans stay in memory
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.delenv("LANGFUSE_TRACING_ENABLED", raising=False)  # the tests' default is "false"
    yield public_key
    get_client(public_key=public_key).shutdown()


@pytest.fixture
def spans(langfuse_keys, monkeypatch):
    """Capture exported spans in memory instead of sending them."""
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(
        tracing, "run_config", functools.partial(tracing.run_config, span_exporter=exporter)
    )
    return exporter


def scout_run(project, tmp_path, request):  # noqa: F811 (fixture)
    scout = scripted(tool_call("read_file", file_path="/Jump.cs"), final(f"Speed is 10f. {SECRET}"))
    orch = ScriptedOrchestrator(
        decide("scout", brief="Read /Jump.cs."), decide("finish", answer="Speed is 10f.")
    )
    graph = make_graph(tmp_path, orch, [scout])
    return run_pipeline(
        graph, "trace-1", {"request": request, "project": str(project)}, open_runs_db()
    )


def test_tracing_is_off_without_keys(project, tmp_path):  # noqa: F811
    assert tracing.run_config("t", "team", resumed=False) == {}
    assert scout_run(project, tmp_path, "How fast?").status == "completed"


def test_tracing_is_off_without_a_base_url(langfuse_keys, monkeypatch):
    # Without it the SDK would send traces to Langfuse's cloud, off this machine.
    monkeypatch.setenv("LANGFUSE_BASE_URL", "")
    assert not tracing.enabled()
    assert tracing.run_config("t", "team", resumed=False) == {}


def test_tracing_is_off_when_the_langfuse_switch_says_so(langfuse_keys, monkeypatch):
    # LANGFUSE_TRACING_ENABLED is the Langfuse SDK's own switch; nexus reads it the same way.
    assert tracing.enabled()
    for off in ("false", "False"):
        monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", off)
        assert not tracing.enabled()
        assert tracing.run_config("t", "team", resumed=False) == {}
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    assert tracing.enabled()


def test_a_process_the_tests_start_has_tracing_off(tmp_path):
    # A started nexus fills in from its .env whatever its environment doesn't
    # set, and that .env can hold the keys of the user's real Langfuse. So the
    # tests' "tracing off" has to reach a child process: an empty variable
    # doesn't on Windows (it isn't passed on, and .env fills it back in).
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LANGFUSE_PUBLIC_KEY=pk-lf-x\nLANGFUSE_SECRET_KEY=sk-lf-x\n"
        "LANGFUSE_BASE_URL=http://127.0.0.1:9\n"
    )
    code = (
        "import sys; from dotenv import load_dotenv; from nexus import tracing; "
        "load_dotenv(sys.argv[1], override=False); print(tracing.enabled())"
    )
    child = subprocess.run(
        [sys.executable, "-c", code, str(env_file)], capture_output=True, text=True, timeout=60
    )
    assert child.stdout.strip() == "False", child.stderr


def test_run_is_traced_down_to_the_specialists_tool_calls(project, tmp_path, spans):  # noqa: F811
    assert scout_run(project, tmp_path, "How fast?").status == "completed"

    finished = spans.get_finished_spans()
    names = {s.name for s in finished}
    assert {"team", "orchestrator", "scout", "read_file"} <= names
    root = next(s for s in finished if s.name == "team")
    assert "trace-1" in root.attributes.values()  # the session: the nexus thread id
    # One trace for the whole run.
    assert len({s.context.trace_id for s in finished}) == 1


def test_secrets_are_masked_before_sending(project, tmp_path, spans):  # noqa: F811
    scout_run(project, tmp_path, f"Is {SECRET} leaked?")
    sent = " ".join(str(v) for s in spans.get_finished_spans() for v in s.attributes.values())
    assert SECRET not in sent
    assert tracing.MASK in sent  # from the request and from the scout's report


def test_secret_values_come_from_env_names_and_anthropic_vars(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("MY_TOKEN=tok-123456789\nLANGFUSE_BASE_URL=http://localhost:3000\n")
    monkeypatch.setattr(tracing, "ENV_FILE", env)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.delenv("MY_TOKEN", raising=False)
    assert tracing.secret_values() == [SECRET, "tok-123456789"]  # not the URL


def test_unreachable_langfuse_never_fails_a_run(project, tmp_path, langfuse_keys, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")  # nothing listens there
    started = time.monotonic()
    result = scout_run(project, tmp_path, "How fast?")
    assert result.status == "completed"
    assert time.monotonic() - started < 30
