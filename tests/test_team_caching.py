"""The orchestrator's message is laid out for Anthropic's prompt caching.

A cache entry is a prefix: a round reuses what the round before sent only if
that reappears byte for byte at the start of its own message. So what stays
(the request, the commands, the reports so far) comes first and ends in the one
cache mark, and what changes every round (rounds left, budget) comes after it.
Scripted models, and nexus's real client over a fake connection: no API calls.
"""

import json

import pytest

from nexus.models import PRICES
from nexus.pipelines import team
from nexus.run import open_runs_db, resume_pipeline, run_pipeline
from tests import test_team_follow_up as follow_ups
from tests import test_team_tester as tester
from tests.fakes import (
    MODEL,
    ScriptedOrchestrator,
    api_reply,
    claude_replying,
    decide,
    final,
    scripted,
    tool_call,
    user_text,
)
from tests.test_team import REQUEST, run_team

# Kept an hour, not the default 5 minutes: the user's choice (2026-12-20), so a
# pause for an answer, or a long build, doesn't lose what was written.
MARK = {"type": "ephemeral", "ttl": "1h"}


@pytest.fixture
def project(tmp_path):
    (tmp_path / "Jump.cs").write_text("float JumpSpeed = 10f;\n")
    return tmp_path


def blocks(messages) -> list[dict]:
    """The content blocks of the orchestrator's user message."""
    return next(content for role, content in messages if role == "user")


def marked(content: list[dict]) -> list[int]:
    return [i for i, block in enumerate(content) if "cache_control" in block]


def unmarked(content: list[dict]) -> list[dict]:
    return [{k: v for k, v in block.items() if k != "cache_control"} for block in content]


def assert_each_round_reuses_the_one_before(calls) -> None:
    """Everything a round sent up to its mark starts the next round's message."""
    assert len(calls) > 1
    for (_, before), (_, after) in zip(calls, calls[1:], strict=False):
        assert before[0] == after[0]  # the system prompt comes before the message
        (mark,) = marked(blocks(before))
        kept = unmarked(blocks(before))[: mark + 1]
        assert unmarked(blocks(after))[: len(kept)] == kept


def three_scout_rounds(project, **inputs) -> ScriptedOrchestrator:
    orch = ScriptedOrchestrator(
        decide("scout", brief="BRIEF-1"),
        decide("reviewer", brief="BRIEF-2"),
        decide("scout", brief="BRIEF-3"),
        decide("finish", answer="done"),
    )
    specialists = {
        "scout": [scripted(final("REPORT-1")), scripted(final("REPORT-3"))],
        "reviewer": [scripted(final("REPORT-2"))],
    }
    run_team(project, orch, specialists, **inputs)
    return orch


def test_each_round_starts_with_what_the_round_before_marked(project):
    orch = three_scout_rounds(project)
    assert len(orch.calls) == 4
    assert_each_round_reuses_the_one_before(orch.calls)


def test_the_mark_is_on_the_last_report_or_on_the_opening_part(project):
    orch = three_scout_rounds(project)
    first, *later = (blocks(messages) for _, messages in orch.calls)
    # No reports yet: the request and the commands are what the next round reuses.
    assert marked(first) == [0]
    assert REQUEST in first[0]["text"] and "<commands>" in first[0]["text"]
    for n, content in enumerate(later, 1):
        (mark,) = marked(content)
        assert content[mark]["cache_control"] == MARK
        assert f"REPORT-{n}" in content[mark]["text"]
        assert mark == len(content) - 2  # one block a report; only the changing part follows


def test_what_changes_every_round_comes_after_the_mark(project):
    orch = three_scout_rounds(project)
    for _, messages in orch.calls:
        content = blocks(messages)
        (mark,) = marked(content)
        reused = "".join(block["text"] for block in content[: mark + 1])
        changing = "".join(block["text"] for block in content[mark + 1 :])
        assert "<rounds_left>" not in reused and "<budget>" not in reused
        assert "<rounds_left>" in changing and "<budget>" in changing


def test_the_message_still_reads_as_one_text(project):
    orch = ScriptedOrchestrator(decide("scout", brief="B"), decide("finish", answer="done"))
    run_team(project, orch, {"scout": [scripted(final("R"))]})
    first, second = (user_text(messages) for _, messages in orch.calls)
    limits = "<rounds_left>{}</rounds_left>\n\n<budget>spent $0.00 of $5.00; $5.00 left</budget>"
    assert first.startswith(f"<request>\n{REQUEST}\n</request>\n\n<commands>\n")
    assert first.endswith("\n</commands>\n\n<reports>none yet</reports>\n\n" + limits.format(6))
    assert second.endswith(
        "\n</commands>\n\n<reports>\n\n"
        '<report n="1" role="scout">\n<brief>\nB\n</brief>\n<result>\nR\n</result>\n</report>'
        "\n\n</reports>\n\n" + limits.format(5)
    )


def test_a_finish_forced_by_the_round_limit_is_not_marked(project):
    # Its answer format differs, which discards the cache (Anthropic's
    # structured-outputs page), and nothing follows it: a write would be wasted.
    orch = three_scout_rounds(project, max_rounds=3)
    schemas = [schema for schema, _ in orch.calls]
    assert schemas == [team.Decision, team.Decision, team.Decision, team.FinalDecision]
    assert [len(marked(blocks(messages))) for _, messages in orch.calls] == [1, 1, 1, 0]


def test_a_finish_forced_by_the_budget_is_not_marked(project):
    orch = ScriptedOrchestrator(decide("scout", brief="look"), decide("finish", answer="a"))
    # $0.10 of output at Sonnet 5.5's rate, against a $0.05 budget.
    scout = scripted(final("r1", 0, 10_000, model="claude-sonnet-5-5"))
    run_team(project, orch, {"scout": [scout]}, max_cost_usd=0.05)
    assert [schema for schema, _ in orch.calls] == [team.Decision, team.FinalDecision]
    assert [len(marked(blocks(messages))) for _, messages in orch.calls] == [1, 0]


def test_reports_from_an_approval_and_a_command_are_reused_too(project, tmp_path):
    # One round can add several reports: the engineer's, the user's approval,
    # then a command's result.
    root = tmp_path / "project"
    root.mkdir()
    (root / "tool.py").write_text(tester.FAKE_TOOL)
    (root / "Jump.cs").write_bytes(b"float Speed = 10f;\r\n")
    tester.write_config(tmp_path / "projects", root, tester.CONFIG)
    orch = ScriptedOrchestrator(
        decide("engineer", brief="Set Speed to 12f."),
        decide("tester", command="build"),
        decide("finish", answer="done"),
    )
    engineer = scripted(
        tool_call("edit_file", file_path="/Jump.cs", old_string="10f", new_string="12f"),
        final("Raised Speed to 12."),
    )
    graph = tester.make_graph(tmp_path, orch, [engineer])
    tester.start(root, graph)
    result = resume_pipeline("t", {"decision": "approve", "note": ""}, open_runs_db(), graph=graph)

    assert result.status == "completed"
    assert [r["role"] for r in result.state["reports"]] == ["engineer", "review", "user", "tester"]
    assert len(orch.calls) == 3
    assert_each_round_reuses_the_one_before(orch.calls)
    # One more block a report: the engineer's, the review's, the user's, then the tester's.
    assert [len(blocks(messages)) for _, messages in orch.calls] == [2, 5, 6]


def test_a_follow_up_reuses_its_own_rounds(project):
    orch = ScriptedOrchestrator(
        decide("scout", brief="Read Jump.cs."),
        decide("finish", answer="PLAN"),
        decide("scout", brief="Check step 1."),
        decide("finish", answer="Done"),
    )
    scouts = [scripted(final("R1")), scripted(final("R2"))]
    graph = follow_ups.make_graph(orch, {"scout": scouts})
    follow_ups.start(project, graph)
    follow_ups.follow_up(graph, "Go.")

    assert_each_round_reuses_the_one_before(orch.calls[:2])
    assert_each_round_reuses_the_one_before(orch.calls[2:])
    # The follow-up's message opens with the conversation so far, so it starts anew.
    assert "<earlier_turns>" in blocks(orch.calls[2][1])[0]["text"]


def test_the_real_client_sends_the_mark_and_the_cached_tokens_are_priced(project):
    usage = {
        "input_tokens": 40,
        "output_tokens": 50,
        "cache_read_input_tokens": 3000,
        "cache_creation_input_tokens": 1500,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 1500},
    }
    decision = json.dumps(decide("finish", answer="done"))
    sent: list[dict] = []
    orch = claude_replying(api_reply([{"type": "text", "text": decision}], usage=usage), sent=sent)
    graph = team.build(model_for=lambda role: orch).compile(name="team")
    result = run_pipeline(graph, "t", {"request": REQUEST, "project": str(project)}, open_runs_db())

    assert (result.status, result.state["answer"]) == ("completed", "done")
    (body,) = sent
    assert body["system"] == team.ORCHESTRATOR.prompt
    (message,) = body["messages"]
    assert [block.get("cache_control") for block in message["content"]] == [MARK, None]
    assert "cache_control" not in body  # not the automatic kind: it would mark the changing end
    price = PRICES["claude-sonnet-5-5"]
    kept_an_hour = 1500 * price.cache_write_1h  # twice the input price, not 1.25 times
    paid = 40 * price.input + 3000 * price.cache_read + kept_an_hour + 50 * price.output
    assert result.state["cost_usd"] == pytest.approx(paid / 1_000_000)


def test_the_round_line_counts_the_decision_that_made_it(project, caplog):
    """The line said `spent=$0.00` after the orchestrator's first call had cost
    five cents (2026-12-20): it left out the call that had just ended."""
    usage = {"input_tokens": 1000, "output_tokens": 2000}
    decisions = [
        decide("scout", brief="Find the jump code.", reason="look first"),
        decide("finish", answer="done", reason="nothing to do"),
    ]
    orch = claude_replying(
        *(api_reply([{"type": "text", "text": json.dumps(d)}], usage=usage) for d in decisions)
    )
    scout = scripted(final("Jump.cs has it.", input_tokens=3000, output_tokens=1000))
    with caplog.at_level("INFO", logger="nexus.team"):
        result = run_team(project, orch, {"scout": [scout]})
    assert result.status == "completed"
    price = PRICES["claude-sonnet-5-5"]
    decision = (1000 * price.input + 2000 * price.output) / 1_000_000
    looked = (3000 * PRICES[MODEL].input + 1000 * PRICES[MODEL].output) / 1_000_000
    assert result.state["cost_usd"] == pytest.approx(2 * decision + looked)
    # Each amount shows at two decimals, so a missing one changes the line.
    assert min(decision, looked) >= 0.01
    assert [r.getMessage() for r in caplog.records if r.name == "nexus.team"] == [
        f"round=1 next=scout spent=${decision:.2f} reason=look first",
        f"round=2 next=finish spent=${2 * decision + looked:.2f} reason=nothing to do",
    ]
