"""Claude models for nexus agents, and what their tokens cost.

LangGraph and Deep Agents are free; the Claude API calls they make are billed
per token. ``cost_usd`` turns LangChain usage metadata into dollars so every
run can report what it spent.
"""

import logging
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import LLMResult

log = logging.getLogger("nexus.models")

# Every role uses this (the user's choice, 2026-12-19, for real tasks: quality
# over cost; Sonnet 5.5 before that, to keep development cheap). Per-role models
# wait for evals: each role names its model in pipelines/team.py.
DEFAULT_MODEL = "claude-opus-5-5"

# The most one reply may hold, thinking included (the user's choice, 2026-12-21).
# At 16,000 a real run lost two engineer rounds to replies that were thinking
# and nothing else (2026-12-20). That run wrote 110 to 155 output tokens a
# second, so a reply that fills this limit takes 7 to 10 minutes.
MAX_REPLY_TOKENS = 64_000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float  # 5-minute cache writes

    @property
    def cache_write_1h(self) -> float:
        """1-hour cache writes: twice the input rate, on every model."""
        return 2 * self.input


# Anthropic first-party API rates, from the pricing page
# (platform.claude.com/docs/en/about-claude/pricing, read 2026-11-20).
# Cache writes cost 1.25x input when kept 5 minutes and 2x when kept an hour
# (the hour rate is derived, not listed: ``Price.cache_write_1h``). Cache reads
# are 0.1x input, except where Anthropic set them lower: Fable / Mythos 5.2 and
# 5.1 0.025x, Opus 5.5 and Sonnet 5.5 0.05x.
# Every model that isn't retired is listed: a refusal fallback may answer on any of them.
PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(input=8.00, output=40.00, cache_read=0.20, cache_write=10.00),
    "claude-mythos-5-2": Price(input=8.00, output=40.00, cache_read=0.20, cache_write=10.00),
    "claude-fable-5-1": Price(input=10.00, output=50.00, cache_read=0.25, cache_write=12.50),
    "claude-mythos-5-1": Price(input=10.00, output=50.00, cache_read=0.25, cache_write=12.50),
    "claude-fable-5": Price(input=10.00, output=50.00, cache_read=1.00, cache_write=12.50),
    "claude-mythos-5": Price(input=10.00, output=50.00, cache_read=1.00, cache_write=12.50),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
    "claude-opus-5": Price(input=5.00, output=25.00, cache_read=0.50, cache_write=6.25),
    "claude-opus-4-8": Price(input=5.00, output=25.00, cache_read=0.50, cache_write=6.25),
    "claude-opus-4-7": Price(input=5.00, output=25.00, cache_read=0.50, cache_write=6.25),
    "claude-opus-4-6": Price(input=5.00, output=25.00, cache_read=0.50, cache_write=6.25),
    "claude-opus-4-5": Price(input=5.00, output=25.00, cache_read=0.50, cache_write=6.25),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10, cache_write=2.50),
    "claude-sonnet-5": Price(input=2.00, output=10.00, cache_read=0.20, cache_write=2.50),
    "claude-sonnet-4-6": Price(input=3.00, output=15.00, cache_read=0.30, cache_write=3.75),
    "claude-sonnet-4-5": Price(input=3.00, output=15.00, cache_read=0.30, cache_write=3.75),
    # $0.10/$0.50 (cache read $0.01) up to 100K prompt tokens, $0.50/$2.50 above.
    # Usage reaches cost_usd summed over calls, so the higher rate: may overstate,
    # never understate.
    "claude-haiku-5-5": Price(input=0.50, output=2.50, cache_read=0.05, cache_write=0.625),
    "claude-haiku-4-5": Price(input=1.00, output=5.00, cache_read=0.10, cache_write=1.25),
}
DATE_SUFFIX = re.compile(r"-\d{8}$")

# An unknown model (e.g. one a refusal fallback chose) is priced at the most
# expensive known rate: the reported cost may overstate, never understate.
UNKNOWN_PRICE = max(PRICES.values(), key=lambda p: p.output)


def make_model(model: str = DEFAULT_MODEL, effort: str = "medium", **client: Any) -> ChatAnthropic:
    """A ChatAnthropic client with nexus defaults.

    ``client``: more ``ChatAnthropic`` options for how it connects (tests give
    it a fake HTTP connection); nexus's own callers pass none.

    * ``effort`` is set explicitly. Opus 5.5 can't turn thinking off, and
      Sonnet 5.5 only with ``thinking: {"type": "between_tools"}`` (nexus
      leaves thinking on), so effort is the depth control, and their defaults
      differ (Sonnet ``high``, Opus ``medium``).
    * Server-side refusal fallbacks are on: if a safety classifier declines a
      request, the API re-runs it on a fallback model instead of stopping.
    * The SDK already retries 429, 5xx and connection errors per API call.
    * Replies are not streamed, though Anthropic advises it for a limit as
      high as ``MAX_REPLY_TOKENS`` (a network may drop a connection that is
      idle for minutes). ``langchain-anthropic`` 1.9 reads a streamed reply's
      usage from the stream's last event, which does not say how long cache
      writes are kept, so the orchestrator's one-hour writes would be priced
      as five-minute ones; it also drops the ``fallback`` block of a refusal
      fallback. The SDK refuses a request this large that isn't streamed only
      under its default timeout, and this client has no timeout.
    """
    return ChatAnthropic(
        model=model,
        max_tokens=MAX_REPLY_TOKENS,
        effort=effort,
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
        **client,
    )


def cost_usd(usage_by_model: dict[str, UsageMetadata]) -> float:
    """Dollar cost of LangChain usage metadata, keyed by model name.

    LangChain's ``input_tokens`` includes cache reads and writes, so those are
    subtracted before the base input rate is applied. Unknown models
    are priced at ``UNKNOWN_PRICE`` with a warning, never counted as free.

    Cache writes are priced by how long they are kept. When the API says so,
    ``langchain-anthropic`` reports them as ``ephemeral_5m_input_tokens`` and
    ``ephemeral_1h_input_tokens`` and sets ``cache_creation`` to 0; otherwise
    ``cache_creation`` holds them all. Writes with no lifetime given are
    priced as 5-minute writes, the default lifetime.
    """
    total = 0.0
    for model, usage in usage_by_model.items():
        price = _price_for(model)
        details: Mapping[str, Any] = usage.get("input_token_details") or {}
        cache_read = details.get("cache_read") or 0
        write_5m = details.get("ephemeral_5m_input_tokens") or 0
        write_1h = details.get("ephemeral_1h_input_tokens") or 0
        # Beyond those two: all the writes when no lifetime is given, none when
        # the total is merely repeated beside them.
        write_other = max((details.get("cache_creation") or 0) - write_5m - write_1h, 0)
        uncached = usage.get("input_tokens", 0) - cache_read - write_5m - write_1h - write_other
        total += (
            uncached * price.input
            + cache_read * price.cache_read
            + (write_5m + write_other) * price.cache_write
            + write_1h * price.cache_write_1h
            + usage.get("output_tokens", 0) * price.output
        ) / 1_000_000
    return total


class CostMeter(BaseCallbackHandler):
    """Prices every model call of a run as it finishes, and logs it.

    Attached to the run's config, it sees every call: the orchestrator's and
    those inside each specialist. A reply the API cut off at the output limit
    gets a warning line of its own: the log is the only record of a cut that
    the agent goes on after, and a cut reply's tool call is lost. A real run
    lost two engineer rounds that way (2026-12-20).

    ``total`` is what this attempt has spent,
    including a step that later failed. ``unsaved`` is the part of it spent
    since a step last finished (``step_finished``): the cost of the step now
    running, which reaches the run's state only if that step finishes.
    """

    def __init__(self) -> None:
        self.total = 0.0
        self.unsaved = 0.0
        self.calls = 0
        self._lock = threading.Lock()
        self._who: dict[UUID, str] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        metadata = metadata or {}
        # Inside a specialist the node is the agent's "model" step; its name is the role.
        who = metadata.get("lc_agent_name") or metadata.get("langgraph_node") or "model"
        with self._lock:
            self._who[run_id] = str(who)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        cost = 0.0
        cut_after: int | None = None
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage: UsageMetadata | None = getattr(message, "usage_metadata", None)
                metadata = getattr(message, "response_metadata", None) or {}
                if usage:
                    cost += cost_usd({metadata.get("model_name", "unknown"): usage})
                if metadata.get("stop_reason") == "max_tokens":
                    cut_after = usage.get("output_tokens", 0) if usage else 0
        with self._lock:
            who = self._who.pop(run_id, "model")
            self.calls += 1
            self.total += cost
            self.unsaved += cost
            calls, total = self.calls, self.total
        log.info("model call %d (%s): $%.4f, run so far $%.4f", calls, who, cost, total)
        if cut_after is not None:
            log.warning(
                "model call %d (%s) was cut off at the output limit after %d output tokens",
                calls,
                who,
                cut_after,
            )

    def step_finished(self) -> None:
        """A step of the run finished: its cost is in the run's state now."""
        with self._lock:
            self.unsaved = 0.0

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            self._who.pop(run_id, None)


def _price_for(model: str) -> Price:
    # A response may name a dated snapshot ("claude-haiku-4-5-20251001"). Any
    # other longer name is a different model: "claude-fable-5-3" is not Fable 5.
    name = DATE_SUFFIX.sub("", model)
    if name in PRICES:
        return PRICES[name]
    log.warning("no price for model %r; using the highest known rate", model)
    return UNKNOWN_PRICE
