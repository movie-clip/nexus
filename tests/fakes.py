"""Scripted stand-ins for Claude: no API calls, no cost."""

import json
from typing import Any

import anthropic
import httpx2
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from nexus.models import make_model

MODEL = "claude-opus-5-5"


def claude_replying(*bodies: dict, sent: list[dict] | None = None) -> ChatAnthropic:
    """nexus's real Claude client over a fake HTTP connection: each call gets
    the next Messages API response body. For behaviour that depends on how the
    libraries read a real response, or on what they send, which a scripted
    message can't show. Each request body it sends is added to ``sent``.
    """
    replies = list(bodies)

    def respond(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)  # a real request body, or this raises
        if sent is not None:
            sent.append(body)
        return httpx2.Response(200, json=replies.pop(0))

    client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(respond))
    return make_model(api_key="test-key", http_client=client, max_retries=0)


def api_reply(content: list[dict], stop_reason: str = "end_turn", **fields) -> dict:
    """A Messages API response body."""
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_details": None,
        "usage": {"input_tokens": 412, "output_tokens": 0},
        **fields,
    }


# The refusal in Anthropic's docs ("What a refusal looks like",
# platform.claude.com/docs/en/build-with-claude/refusals-and-fallback).
REFUSAL = api_reply(
    [],
    "refusal",
    stop_details={
        "type": "refusal",
        "category": "cyber",
        "explanation": "This request was declined because it could enable cyber harm.",
    },
)


class ScriptedModel(GenericFakeChatModel):
    """Replays fixed AI messages and records what the agent sent it."""

    seen_tools: list[list[str]] = []
    seen_tool_choice: list = []
    seen_prompts: list[list] = []

    def _get_ls_params(self, stop=None, **kwargs):
        # A stand-in for Claude: Deep Agents picks a model's harness profile by
        # the provider it reports here (nexus.agents.MODEL_PROVIDERS).
        return {**super()._get_ls_params(stop=stop, **kwargs), "ls_provider": "anthropic"}

    def bind_tools(self, tools, **kwargs):
        self.seen_tools.append([getattr(t, "name", None) or t.get("name") for t in tools])
        self.seen_tool_choice.append(kwargs.get("tool_choice"))
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen_prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def scripted(*steps: AIMessage) -> ScriptedModel:
    model = ScriptedModel(messages=iter(steps))
    model.seen_tools, model.seen_tool_choice, model.seen_prompts = [], [], []
    return model


class FailingModel(ScriptedModel):
    """A scripted model whose call number ``fail_on`` raises: ``error``, or
    what an API error would look like."""

    fail_on: int = 0
    calls: int = 0
    error: Any = None

    def _generate(self, messages, *args, **kwargs):
        self.calls += 1
        if self.calls == self.fail_on:
            raise self.error or RuntimeError("injected API failure")
        return super()._generate(messages, *args, **kwargs)


def failing(*steps: AIMessage, fail_on: int, error: BaseException | None = None) -> FailingModel:
    model = FailingModel(messages=iter(steps), fail_on=fail_on, error=error)
    model.seen_tools, model.seen_tool_choice, model.seen_prompts = [], [], []
    return model


def tool_call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


def final(
    text: str, input_tokens: int = 0, output_tokens: int = 0, model: str = MODEL
) -> AIMessage:
    return AIMessage(
        content=text,
        response_metadata={"model_name": model},
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def review_reply(
    verdict: str = "ok", findings: str = "Nothing wrong with the change."
) -> AIMessage:
    """The reply a review of a staged batch ends with: its verdict, as the
    JSON the API's structured output returns."""
    return final(json.dumps({"verdict": verdict, "findings": findings}))


def reviewing(
    verdict: str = "ok", findings: str = "Nothing wrong with the change."
) -> ScriptedModel:
    """A reviewer's model that gives its verdict at once."""
    return scripted(review_reply(verdict, findings))


class ScriptedOrchestrator:
    """Replays orchestrator decisions through ``with_structured_output``.

    Each decision is validated against the schema the pipeline offered, as the
    API's structured output would enforce it. Records every call's schema and
    messages.
    """

    def __init__(self, *decisions: dict) -> None:
        self.decisions = list(decisions)
        self.calls: list[tuple[type, list]] = []

    def with_structured_output(self, schema, method: str):
        assert method == "json_schema", "forced tool use would be rejected by Opus 5.5"

        def respond(messages):
            self.calls.append((schema, messages))
            return schema(**self.decisions.pop(0))

        return RunnableLambda(respond)


def user_text(messages) -> str:
    """The orchestrator's user message as the one text the model reads: the
    text blocks of its first user message, joined."""
    content = next(content for role, content in messages if role == "user")
    return "".join(block["text"] for block in content)


def decide(
    next: str,
    brief: str = "",
    answer: str = "",
    reason: str = "because",
    command: str = "",
    args: dict[str, str] | None = None,
) -> dict:
    # FinalDecision has no command/args; pydantic ignores the extra keys.
    return {
        "next": next,
        "reason": reason,
        "brief": brief,
        "command": command,
        "args": [{"name": k, "value": v} for k, v in (args or {}).items()],
        "answer": answer,
    }
