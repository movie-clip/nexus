"""Deep Agents' own files (offloaded messages, tool results, history) never
reach the project: they bypass permissions, so they are kept in memory."""

import logging

import pytest

from nexus.agents import (
    CUT_OFF,
    LAST_STEP,
    SCRATCH,
    StepLimit,
    read_only_agent,
    run_agent,
    staged_engineer,
)
from tests.fakes import api_reply, claude_replying, final, scripted, tool_call

# Over Deep Agents' limit for one message (50k tokens at 4 characters each):
# the agent saves the message to a file and keeps a short preview instead.
HUGE_BRIEF = "Check this draft:\n" + "x" * 210_000


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "A.cs").write_text("class A {}\n")
    return root


def files_in(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def test_read_only_agent_keeps_offloaded_messages_out_of_the_project(project):
    model = scripted(final("Done."))
    limit = StepLimit(5)
    agent = read_only_agent(str(project), model, "You review.", "reviewer", limit)
    text, _ = run_agent(agent, HUGE_BRIEF, limit)
    assert text == "Done."
    assert files_in(project) == ["A.cs"]
    # The model saw the preview and where the full text went: the scratch area.
    sent = model.seen_prompts[0][-1].text
    assert f"{SCRATCH}conversation_history/" in sent
    assert len(sent) < 50_000


def test_offloaded_message_can_still_be_read_back(project):
    model = scripted(tool_call("ls", path=SCRATCH + "conversation_history"), final("Done."))
    limit = StepLimit(5)
    agent = read_only_agent(str(project), model, "You review.", "reviewer", limit)
    run_agent(agent, HUGE_BRIEF, limit)
    listing = model.seen_prompts[1][-1].text
    assert ".md" in listing
    assert files_in(project) == ["A.cs"]


def test_engineer_batch_never_contains_offloaded_files(project, tmp_path):
    model = scripted(
        tool_call("write_file", file_path="/B.cs", content="class B {}\n"),
        final("Added B."),
    )
    staging = tmp_path / "staging"
    limit = StepLimit(5)
    agent, backend = staged_engineer(str(project), str(staging), model, "You edit.", limit)
    run_agent(agent, HUGE_BRIEF, limit)
    assert [change.path for change in backend.changes()] == ["/B.cs"]
    assert files_in(project) == ["A.cs"]
    assert files_in(staging) == ["B.cs"]


# --- search ---------------------------------------------------------------------


def any_case_search():
    return scripted(tool_call("grep", pattern="CLASS a", ignore_case=True), final("Done."))


def test_a_read_only_agent_can_search_ignoring_case(project):
    """The tool passes ``ignore_case`` on only to a backend that takes it."""
    model, limit = any_case_search(), StepLimit(5)
    run_agent(read_only_agent(str(project), model, "You review.", "reviewer", limit), "go", limit)
    assert "/A.cs" in model.seen_prompts[1][-1].text


def test_the_engineer_can_search_ignoring_case(project, tmp_path):
    model, limit = any_case_search(), StepLimit(5)
    agent, _ = staged_engineer(str(project), str(tmp_path / "staging"), model, "You edit.", limit)
    run_agent(agent, "go", limit)
    assert "/A.cs" in model.seen_prompts[1][-1].text


# --- step limits ------------------------------------------------------------------


def searches(n: int):
    return [tool_call("grep", pattern=f"thing{i}") for i in range(n)]


def test_last_allowed_call_asks_for_the_report_without_tools(project):
    model = scripted(*searches(2), final("Found thing0 and thing1; thing2 unchecked."))
    limit = StepLimit(3)
    agent = read_only_agent(str(project), model, "You scout.", "scout", limit)
    text, _ = run_agent(agent, "Find things.", limit)

    assert len(model.seen_prompts) == 3
    assert model.seen_tool_choice[:2] == [None, None]
    assert model.seen_tool_choice[2] == {"type": "none"}
    assert model.seen_prompts[2][-1].text == LAST_STEP
    assert text.startswith("Found thing0 and thing1")
    assert text.endswith(
        "(Stopped at the step limit of 3 model calls; this report may be incomplete.)"
    )


def test_a_model_that_ignores_the_last_step_is_stopped_anyway(project):
    model = scripted(*searches(10))  # never writes a report
    limit = StepLimit(3)
    agent = read_only_agent(str(project), model, "You scout.", "scout", limit)
    text, _ = run_agent(agent, "Find things.", limit)
    assert len(model.seen_prompts) == 3  # the hard stop: no fourth call
    assert "step limit of 3 model calls" in text


def test_an_agent_within_its_limit_is_untouched(project):
    model = scripted(*searches(1), final("Done."))
    limit = StepLimit(3)
    agent = read_only_agent(str(project), model, "You scout.", "scout", limit)
    text, _ = run_agent(agent, "Find things.", limit)
    assert (text, limit.reached) == ("Done.", False)
    assert model.seen_tool_choice == [None, None]
    assert all(LAST_STEP not in m.text for m in model.seen_prompts[-1])


def test_the_engineer_has_a_step_limit_too(project, tmp_path):
    model = scripted(*searches(1), final("Changed nothing."))
    limit = StepLimit(2)
    agent, _ = staged_engineer(str(project), str(tmp_path / "s"), model, "You edit.", limit)
    text, _ = run_agent(agent, "Edit.", limit)
    assert model.seen_tool_choice == [None, {"type": "none"}]
    assert "step limit of 2 model calls" in text


def test_a_limit_must_allow_one_call():
    with pytest.raises(ValueError, match="at least 1"):
        StepLimit(0)


# --- replies that ended early ---------------------------------------------------------


def ended(text: str, stop_reason: str, **metadata):
    message = final(text)
    message.response_metadata.update(stop_reason=stop_reason, **metadata)
    return message


def report_of(project, last_message) -> str:
    limit = StepLimit(3)
    agent = read_only_agent(str(project), scripted(last_message), "You scout.", "scout", limit)
    return run_agent(agent, "Find things.", limit)[0]


def test_a_reply_cut_off_at_the_output_limit_says_so(project):
    text = report_of(project, ended("The jump code is in", "max_tokens"))
    assert text == (
        "The jump code is in\n\n(The reply was cut off at the model's output limit; "
        "this report is incomplete.)"
    )


# A declined reply: tests/test_refusals.py.


def test_an_empty_reply_says_so(project):
    assert report_of(project, ended("", "end_turn")) == "(The agent ended without a report.)"


def test_a_finished_reply_is_untouched(project):
    assert report_of(project, ended("Done.", "end_turn")) == "Done."


# --- a reply cut off before it wrote anything -----------------------------------------
#
# Thinking counts toward the output limit. A reply that reaches the limit while
# the model is still thinking has no text and no tool call, and an agent whose
# reply calls no tool has ended: a real run lost two engineer rounds that way
# (2026-12-20).

CUT_NOTE = "(The reply was cut off at the model's output limit; this report is incomplete.)"


def cut_while_thinking(output_tokens: int = 0):
    message = final("", 0, output_tokens)
    message.response_metadata["stop_reason"] = "max_tokens"
    return message


def scout_with(project, *replies, max_calls: int = 5):
    model = scripted(*replies)
    limit = StepLimit(max_calls)
    agent = read_only_agent(str(project), model, "You scout.", "scout", limit)
    text, cost = run_agent(agent, "Find things.", limit)
    return text, cost, model, limit


def test_a_reply_cut_off_before_it_wrote_anything_is_dropped_and_the_agent_goes_on(project):
    text, cost, model, limit = scout_with(
        project, cut_while_thinking(64_000), final("A.cs holds class A.", 0, 1_000)
    )
    assert text == "A.cs holds class A."  # a whole report: no note
    assert limit.dropped == 1
    asked_again = model.seen_prompts[1]
    assert [m.type for m in asked_again[-2:]] == ["human", "human"]
    assert [m.text for m in asked_again[-2:]] == ["Find things.", CUT_OFF]
    assert not any(m.type == "ai" for m in asked_again)  # the cut reply is gone
    assert cost == pytest.approx(65_000 * 20.00 / 1e6)  # and paid for


def test_the_api_is_asked_again_without_the_dropped_reply(project):
    """Through nexus's real Claude client: what such a reply looks like from
    the API, and what the next request holds."""
    thinking = {"type": "thinking", "thinking": "First the files, then", "signature": "sig"}
    sent: list[dict] = []
    model = claude_replying(
        api_reply([thinking], "max_tokens"),
        api_reply([{"type": "text", "text": "A.cs holds class A."}]),
        sent=sent,
    )
    limit = StepLimit(5)
    agent = read_only_agent(str(project), model, "You scout.", "scout", limit)
    assert run_agent(agent, "Find things.", limit)[0] == "A.cs holds class A."
    (only,) = sent[1]["messages"]  # no assistant turn: one user turn, the note last
    assert only["role"] == "user"
    assert [block["text"] for block in only["content"]] == ["Find things.", CUT_OFF]


def test_the_agent_goes_on_from_where_it_was(project, tmp_path):
    model = scripted(
        tool_call("write_file", file_path="/B.cs", content="class B {}\n"),
        cut_while_thinking(),
        tool_call("write_file", file_path="/C.cs", content="class C {}\n"),
        final("Added B and C."),
    )
    limit = StepLimit(6)
    agent, backend = staged_engineer(str(project), str(tmp_path / "s"), model, "You edit.", limit)
    assert run_agent(agent, "Add B and C.", limit)[0] == "Added B and C."
    assert [change.path for change in backend.changes()] == ["/B.cs", "/C.cs"]
    # What it had done stays; the note follows the last tool result.
    assert [m.type for m in model.seen_prompts[2][-3:]] == ["ai", "tool", "human"]
    assert model.seen_prompts[2][-1].text == CUT_OFF


def test_a_third_cut_reply_is_kept_and_the_report_says_so(project):
    text, _, model, limit = scout_with(project, *[cut_while_thinking() for _ in range(3)])
    assert len(model.seen_prompts) == 3
    assert limit.dropped == 2
    assert text == CUT_NOTE


def test_a_dropped_reply_counts_toward_the_step_limit(project):
    text, _, model, limit = scout_with(
        project, cut_while_thinking(), final("A.cs holds class A."), max_calls=2
    )
    assert model.seen_tool_choice == [None, {"type": "none"}]  # the second call is the last
    assert [m.text for m in model.seen_prompts[1][-2:]] == [CUT_OFF, LAST_STEP]
    assert text.startswith("A.cs holds class A.") and "step limit of 2 model calls" in text


def test_a_reply_cut_off_on_the_last_step_is_kept(project):
    text, _, model, limit = scout_with(project, cut_while_thinking(), max_calls=1)
    assert len(model.seen_prompts) == 1
    assert limit.dropped == 0
    assert text.endswith(CUT_NOTE)


def test_a_cut_reply_that_called_a_tool_is_not_dropped(project):
    """Its complete tool calls run, and one the cut left without an argument
    fails as a tool error the agent sees: a real run went on from two such
    replies (2026-12-20)."""
    cut = tool_call("grep", pattern="class")
    cut.response_metadata["stop_reason"] = "max_tokens"
    text, _, model, limit = scout_with(project, cut, final("Done."))
    assert (text, limit.dropped) == ("Done.", 0)
    assert [m.type for m in model.seen_prompts[1][-2:]] == ["ai", "tool"]


def test_a_cut_reply_of_blank_text_is_dropped_too(project):
    text, _, _, limit = scout_with(project, ended(" \n", "max_tokens"), final("Done."))
    assert (text, limit.dropped) == ("Done.", 1)


def test_only_a_cut_reply_is_dropped(project):
    # One scripted reply each: asking again would find the script empty.
    kept = (ended("", "end_turn"), ended("  ", "end_turn"), ended("Half a rep", "max_tokens"))
    for reply in kept:
        _, _, model, limit = scout_with(project, reply)
        assert (len(model.seen_prompts), limit.dropped) == (1, 0)


def test_a_dropped_reply_is_logged(project, caplog):
    with caplog.at_level(logging.WARNING, logger="nexus.agents"):
        scout_with(project, cut_while_thinking(), cut_while_thinking(), final("Done."))
    assert [r.getMessage() for r in caplog.records if r.name == "nexus.agents"] == [
        "a reply cut off at the output limit held no text and no tool call; "
        "it was dropped and the agent was told (1 of 2)",
        "a reply cut off at the output limit held no text and no tool call; "
        "it was dropped and the agent was told (2 of 2)",
    ]
