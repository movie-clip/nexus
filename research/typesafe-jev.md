# TypeSafe AI (Jev) for nexus? An evaluation

> **Status (2026-12-18).** A report as of 2026-10-30; no decision taken and
> nothing built. One point it leaves unverified has since been checked
> (deepagents 0.7.22, langchain 1.4.3): `response_format` has to be an
> explicit `ProviderStrategy`. A `ToolStrategy` forces `tool_choice: "any"`,
> and with `ProviderStrategy` LangChain binds the model without the request's
> `tool_choice`, so `StepLimit`'s last-call `tool_choice: none` would have to
> go through `model_settings`.

Researched 2026-10-30. Nothing built. How a nexus run works, step by step:
`request-lifecycle.md`.

## What TypeSafe is

TypeSafe AI's model **Jev** (a "System One" model) answers typed questions
about a given `state` and returns numbers, not text. One endpoint,
`POST https://api.typesafe.ai/v1/systemone` (`console.typesafe.ai` is the
account console; it needs a login).

- Request: `model` (`jev-latest`, or a pinned version like `jev-1.14.0`),
  `state` (a string or JSON), `questions` (named; at least one).
- Question types: `noul` (yes/no, returns P(yes) in 0..1), `choice` (1-255
  named options, returns `choice`, `probabilities`, `confidence`), `score`
  (1-10 ordered levels, returns a possibly fractional `score`, `probabilities`,
  `confidence`), `box` (image region; needs an opt-in header).
- Response: `model`, `answers` keyed by question name, `usage`
  (`input_tokens`, `output_tokens`).
- Price: about $0.042 per million input tokens, output free (third-party
  reports of the vendor's list price; the API docs only say input is billed
  and output is "currently free of charge"). For scale: Sonnet 5.5 input is
  $2.00/M, about 48x more.
- Speed: the vendor claims 70-500 ms per call.

Limits that matter for nexus:

- It **cannot generate text**: no briefs, reports, answers, code or
  explanations of its decision.
- About **64K tokens of context** per request (long context behind an opt-in
  header).
- No streaming, no LangChain chat-model integration: it is its own HTTP API,
  not a model you can swap into `ChatAnthropic`.
- Early access, with rate limits "adjusting dynamically".
- No independent benchmarks yet; the "444x cheaper, 193x faster" figures are
  the vendor's own, on workflows its team built. The vendor says its 0%
  hallucination figure "is not empirical".
- Security: HiddenLayer found Jev more open than large LLMs to character-level
  perturbation (TokenBreak) and to prompt injection from untrusted content.
  nexus feeds models text from the target project, which is untrusted.

Sources: [TypeSafe API docs](https://docs.typesafe.ai/api),
[Apache Camel component](https://camel.apache.org/components/next/typesafe-ai-component.md),
[LiteLLM pass-through](https://docs.litellm.ai/docs/pass_through/typesafe.md),
[innFactory review](https://innfactory.ai/en/blog/jev-system-one-model-classifier-not-llm/),
[InfoWorld on HiddenLayer's findings](https://www.infoworld.com/article/4236103/typesafes-jev-even-more-susceptible-to-attack-than-llms-says-security-vendor.html),
[FourWeekMBA on the pricing claims](https://fourweekmba.com/ai-typesafe-jev-444x-cheaper-193x-faster-claim/).

## Does it fit where nexus spends tokens?

Mostly no. About 87% of a measured run's cost was specialists (scout,
reviewer, engineer) reading code and reasoning across many tool-using calls,
and every one of those ends in text or code. Jev can do neither. The
orchestrator, the one call that already *is* a typed decision, also has to
write the brief or the final answer in the same call, so Jev can't replace it
either: the route is the cheap part of that call.

Steps that are already plain code (tester, verify, command checks, approvals)
cost nothing and are deterministic. Swapping any of them for a model would
make them less exact, not more.

## Where it could fit (candidates, weakest last)

| # | Place | Jev question | What it would save or improve | Concerns |
|---|---|---|---|---|
| 1 | **Offline evaluation of finished runs** (the "Correctness" metric in `DONE.md`), over saved runs or Langfuse traces | `score`: does the answer cite `path:line` for its claims? `noul`: does the reviewer report have separate Standards and Spec passes? `choice`: verdict of the reviewer report | cheap judging of many runs; probabilities flag ones to read by hand | outside the run, so no risk to a run; still needs a hand-labelled set to check it against. Some checks (was the tdd skill read?) are plain code over traces, no model needed |
| 2 | **Reading a free-text report into fields** before the orchestrator (reviewer verdict, "did the scout settle the brief?") | `choice` over accurate / minor fixes / significant errors; `noul` "report says it could not settle the brief" | a structured hint for the orchestrator or the log | the orchestrator reads the full report anyway, so tokens saved are ~0; the native fix (below) is better |
| 3 | **Triage before the first round** | `choice`: question / change / plan request; `score`: scope narrow..broad | could set `max_rounds`/budget or pick `--pipeline ask` | the first orchestrator call already does this, for cents; the 2026-10-07 comparison found `team` cheaper than `ask` ($0.22 vs $0.34), so routing narrow questions to `ask` would not save money |
| 4 | Diff risk score at the approval pause | `score` low..high risk | an advisory line next to the diff | must never auto-approve: the user chose per-batch approval, and diff text comes from the project and a model (injection risk). Advisory only, and a person reads the diff anyway |

Not candidates: briefs, reports, answers, code edits (generation); the
orchestrator's message with all reports can also pass 64K tokens on a long run.

## The native alternative, for "accurate, typed results"

nexus already uses Anthropic structured output for the orchestrator
(`with_structured_output(..., method="json_schema")`). The same mechanism
covers the free-text gap, without a new vendor, key, or data leaving for
another service:

- Deep Agents' `create_deep_agent(response_format=...)` can give the reviewer
  a typed report (overall verdict, per point: claim, verdict, evidence path,
  correction) and the scout one (findings with citations, open questions).
  The orchestrator and logs would then get fields instead of prose, and a
  test can check the shape. Cost: a few more output tokens for the schema;
  no extra call. Unverified: how `response_format` interacts with `StepLimit`'s
  final `tool_choice: none` call, since structured output may be done through
  a tool. Check that before building.

For **saving tokens**, the levers already identified in the 2026-10-10 trace
analysis are larger than anything Jev touches: effort per role (all at
`medium` now), the per-role model choice once nexus is done (scout on Haiku
5.5, say), and the step limits. Those are decisions already parked with the
user.

## Recommendation

- Don't put Jev inside a run now. The savings are near zero where it fits,
  it adds a dependency, a key, an early-access service and an injection
  surface, and it can't do the work that costs money.
- If you want to try it, do candidate 1: a small script that scores saved
  runs' answers and reports, compared with your own judgement on 10-20 runs.
  It never touches a run, so it can't harm one.
- For typed, checkable specialist output, prefer `response_format` on the
  Deep Agents (Anthropic structured output, same as the orchestrator).
