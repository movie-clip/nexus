"""Line numbers in `path:line` citations.

Deep Agents' ``read_file`` shows a file's text without line numbers, so a
model that cites a line it only read has counted it, and miscounts by a few
(seen in a real run, 2026-12-18). ``grep`` in "content" mode prints the number
beside each matching line. Every prompt that asks for `path:line` citations
says to take the numbers from there (``CITING_LINES``).

The two tool tests pin what that instruction relies on. If Deep Agents starts
numbering the lines ``read_file`` shows, the second fails and the instruction
can go.
"""

import pytest

from nexus import agents
from nexus.agents import StepLimit, read_only_agent, run_agent
from nexus.pipelines import ask, team
from tests.fakes import final, scripted, tool_call

CITING = {
    "scout": team.READ_ONLY_SPECIALISTS["scout"].prompt,
    "reviewer": team.READ_ONLY_SPECIALISTS["reviewer"].prompt,
    "ask": ask.SYSTEM_PROMPT,
}
SOURCE = "// Jumping.\nnamespace Game\n{\n    public class Jump {}\n}\n"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "Jump.cs").write_text(SOURCE, newline="\n")
    return root


def tool_reply(project, call) -> str:
    """What the agent's model is shown after one tool call."""
    model, limit = scripted(call, final("Done.")), StepLimit(5)
    run_agent(read_only_agent(str(project), model, "You scout.", "scout", limit), "go", limit)
    return model.seen_prompts[1][-1].text


@pytest.mark.parametrize("role", CITING)
def test_a_prompt_that_asks_for_line_citations_says_where_the_numbers_come_from(role):
    assert "`path:line`" in CITING[role]
    assert agents.CITING_LINES in CITING[role]


def test_no_other_agent_with_file_tools_is_asked_for_line_citations():
    # The engineer reports file by file; if it is ever asked for `path:line`,
    # it needs the same instruction (and a row in CITING above).
    assert "path:line" not in team.ENGINEER.prompt


def test_the_instruction_names_the_search_option_that_prints_line_numbers():
    text = " ".join(agents.CITING_LINES.split())
    assert '`grep` with `output_mode` "content"' in text
    assert "`read_file` shows a file's text without line numbers" in text


def test_a_content_search_prints_the_number_of_each_matching_line(project):
    call = tool_call("grep", pattern="public class Jump", output_mode="content")
    assert tool_reply(project, call).splitlines() == ["/Jump.cs:", "  4:     public class Jump {}"]


def test_read_file_shows_text_without_line_numbers(project):
    header, _, text = tool_reply(project, tool_call("read_file", file_path="/Jump.cs")).partition(
        "\n"
    )
    assert header == "@@ lines 1-5 of 5 @@"
    assert text == SOURCE.rstrip("\n")
