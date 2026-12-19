from pathlib import Path

import pytest

from nexus.pipelines import smoke
from nexus.retry import DEFAULT_RETRY

ROOT = Path(__file__).resolve().parents[1]

# Same attempts as the real default policy, without the backoff sleeps.
FAST_RETRY = DEFAULT_RETRY._replace(initial_interval=0.0, jitter=False)


@pytest.fixture(autouse=True)
def isolated_runs_db(tmp_path, monkeypatch):
    """Never touch the real runs/nexus.sqlite; subprocesses inherit this too."""
    path = tmp_path / "runs.sqlite"
    monkeypatch.setenv("NEXUS_RUNS_DB", str(path))
    # No tracing unless a test turns it on (test_tracing.py). nexus loads its
    # .env when it starts, and that file can hold the keys of a real Langfuse.
    # The switch is what reaches a process a test starts: Windows doesn't pass
    # an empty variable on to a child, so there .env would fill the three
    # settings back in.
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    # In this process: empty rather than removed, because loading .env doesn't
    # override a variable that is already set.
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "")
    return path


@pytest.fixture
def smoke_graph():
    return smoke.build(retry_policy=FAST_RETRY).compile()


@pytest.fixture
def in_repo_root(monkeypatch):
    """Run from the repo root, as a person does."""
    monkeypatch.chdir(ROOT)
