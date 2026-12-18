# Running agent systems reliably: evals, observability, durable execution, HITL, cost, security (as of Nov 2026)

Scope note: research done 2026-11-16 with about 17 search and fetch calls. Primary sources were preferred. Vendor-internal benchmark numbers are labelled **[vendor-measured]**, and opinion or practitioner advice is labelled **[practitioner opinion]**. Each section ends with "Applies to nexus" inferences about nexus's design: LangGraph StateGraph with a SQLite checkpointer, interrupt() for per-batch diff approval and for commands marked approval=ask, allow-listed TOML commands run with a clean env and a time limit, a $2 run budget, 30/60 step limits, all roles on Sonnet 5.5 at effort medium, self-hosted Langfuse, a ruff/mypy/pytest gate at 98% coverage, and no automated outcome evals yet.

## 1. Evals for multi-step and coding agents

### Takeaway
The 2026 consensus (Anthropic, Hamel Husain/Shreya Shankar) is to start small: 20–50 tasks drawn from real failures. Grade the **outcome** with deterministic checks wherever possible, using tests that pass and state that exists rather than what the agent claims. Use transcript or trajectory metrics as supplements, not as rigid step-order checks. Use LLM judges only for judgement calls, with binary verdicts calibrated against a human expert. Report pass@k for capability and pass^k for consistency. Graduate saturated capability evals into a regression suite.

### Cited Findings
- Anthropic, "Demystifying evals for AI agents" (published 9 Jan 2026):
  - Grade the final state, not the agent's claims (the flight-booking example: does the reservation exist in the DB?). Grade what was produced, not the path. Rigid step-order checks are "too rigid" and penalise valid creativity. Transcript metrics such as turn count, tool calls and tokens are useful supplements for coding agents. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - The three grader types are code-based (fast, cheap, reproducible, brittle), model-based (flexible, non-deterministic, needs calibration) and human (gold standard, slow, best used to calibrate model graders). Prefer deterministic graders first. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - pass@k is the probability that at least one of k trials succeeds. pass^k is the probability that all k succeed, which suits consistency-critical agents. Example: a 75% per-trial rate gives pass^3 ≈ 42%. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - "20-50 simple tasks drawn from real failures is a great start." Seed them from manual pre-release checks and bug reports. Tasks should be unambiguous and come with reference solutions: if two experts would disagree on pass/fail, fix the task. A 0% pass rate across many trials usually means a broken task or grader. Test that a behaviour both happens when it should and does not happen when it should not. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - Start each trial from a clean, isolated environment, because leftover files or git history cause correlated failures. Give partial credit on multi-part tasks. Make graders resistant to shortcuts. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - For LLM judges: calibrate against human experts, give the judge an "Unknown" escape hatch, and use structured rubrics with a separate isolated judge per dimension. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - Capability evals start with a low pass rate and give a hill to climb. Regression evals sit near 100%. Move a capability eval into the regression suite once it saturates. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - For coding agents, deterministic tests are the primary grader, with static analysis plus an LLM rubric for code quality on top. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
  - Read transcripts and don't trust scores until someone has inspected them. **[vendor-measured]** Opus 4.5 scored 42% on CORE-Bench, then 95% once grading bugs were fixed (for example, a rigid rejection of "96.12" against "96.124991…") and the scaffold was loosened. — [Anthropic](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- Anthropic's multi-agent research system (13 Jun 2025): started with about 20 queries reflecting real usage. A single LLM-judge call scored 0.0–1.0 against a rubric (factual accuracy, citation accuracy, completeness, source quality, tool efficiency) and also gave pass/fail; this was the most consistent option and aligned best with humans. Human testers still caught issues automation missed, such as preferring SEO content farms. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- Hamel Husain and Shreya Shankar, "AI Evals FAQ" (updated 18–21 Sep 2026, self-described "sharp opinions") **[practitioner opinion]**:
  - Do error analysis before building infrastructure. Annotate at least 30 traces yourself and review about 100 diverse traces, stopping when new traces show no new failure modes. Review 20–50 outputs after any significant change. — [hamel.dev](https://hamel.dev/blog/posts/evals-faq/)
  - Use binary pass/fail labels rather than 1–5 Likert scales. Appoint one domain expert as the "benevolent dictator" of quality. Don't write the rubric before looking at data, to avoid criteria drift. — [hamel.dev](https://hamel.dev/blog/posts/evals-faq/)
  - Prefer code assertions. Build one LLM judge per failure mode. Validate judges against human labels with train/dev/test splits, tracking TPR and TNR. Label about 100–200 examples per failure mode for judge validation. — [hamel.dev](https://hamel.dev/blog/posts/evals-faq/)
  - Generic metrics (helpfulness, ROUGE, BERTScore) give false confidence; use them at most to pick traces to review. Write evaluators for failures you have observed, not imagined ones. Report a "pass-all" rate in a narrative report. Re-run error analysis every 2–4 weeks on 100+ fresh traces. — [hamel.dev](https://hamel.dev/blog/posts/evals-faq/)
  - The authors report spending 60–80% of development time on error analysis and evals. — [hamel.dev](https://hamel.dev/blog/posts/evals-faq/)
- Langfuse supports datasets, dataset items, experiments run through the SDK or UI, scores, LLM-as-judge scoring of datasets or live traces, and annotation queues where domain experts score traces or sessions. The docs also describe CI experiments that block on regressions. — [Langfuse core concepts](https://langfuse.com/docs/evaluation/core-concepts.md), [Langfuse annotation queues](https://langfuse.com/docs/evaluation/evaluation-methods/annotation-queues.md), [Langfuse eval overview](https://langfuse.com/docs/evaluation/overview.md)
- Anthropic's cost guide recommends comparing models on **cost per solved task**, not per token. — [Claude docs: optimizing for cost](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)

### Inferences
- **Applies to nexus.**
  - nexus already has the deterministic grader that matters most for a coding agent: the ruff/mypy/pytest gate. What it lacks is a *fixed task set* that runs that gate on agent output.
  - The minimal step is 20–30 tasks taken from pilot runs and hand-labelled failures, each a repo snapshot plus a request plus a check. The check should be hidden or held-out tests, "gate passes", and an assertion on the diff, such as "touches only files X/Y" or "does not edit tests".
  - Run each task in a fresh clone (clean environment). Record pass/fail, cost, steps and wall time per trial in Langfuse as a dataset experiment.
- Use pass@k (k=3) to see capability and pass^k to see reliability. Because nexus is run by hand with human approval, pass^k matters less than for a customer-facing agent but still signals flakiness. At about $2/run, 30 tasks × 3 trials costs up to about $180 per full sweep, so run the full sweep on prompt or model changes and a smaller regression subset routinely.
- The current hand judgement on pilot runs *is* Hamel's error analysis. Formalise it by tagging traces in a Langfuse annotation queue with binary pass/fail and a free-text failure mode, with the user as the benevolent dictator. Add an LLM judge (for example, "did the reviewer role catch the planted bug?" or "is the plan faithful to the request?") only after a failure mode recurs, and validate it against those labels.
- Trajectory checks for nexus should be assertions, not exact paths: the step count stayed under the limit, no denied command was retried in a loop, and the approval interrupt fired before any write.

### Gaps
- I couldn't retrieve Hamel's agent-specific section (the "transition failure matrix" for multi-step pipelines) because the page was truncated. OpenAI's 2025–26 agent-eval guidance (Evals API, trace grading) and LangChain's trajectory-eval docs (agentevals) weren't fetched, so their specifics are unverified here.

## 2. Observability: tracing standards and what to log

### Takeaway
The OpenTelemetry GenAI semantic conventions now live in a separate repo and are still **Development** (not stable) status. They define `invoke_agent`, `invoke_workflow` (explicitly for app-defined graphs such as LangGraph StateGraph), `execute_tool`, `create_agent` and `plan` spans. Token usage attributes count cached tokens in the input total, and message content capture is opt-in because it is sensitive.

### Cited Findings
- The OTel GenAI conventions moved from opentelemetry.io's semconv to the `open-telemetry/semantic-conventions-genai` repo; the old page is no longer maintained. — [opentelemetry.io](https://opentelemetry.io/docs/specs/semconv/gen-ai/), [GitHub repo](https://github.com/open-telemetry/semantic-conventions-genai)
- Agent spans are marked **Development**:
  - `create_agent` is a CLIENT span for remote agent services.
  - The internal invoke span uses `invoke_agent` when an LLM drives control flow, `invoke_workflow` when the application defines control flow ("such as LangGraph's StateGraph"), and `invoke_{framework_entrypoint}` otherwise.
  - A `plan` span is reported only when planning can be reliably identified, and `gen_ai.invoke_agent.exception` is the exception event.
  — [OTel GenAI agent spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md)
- Attributes on these spans:
  - `gen_ai.operation.name` is required.
  - `gen_ai.agent.name` must be low-cardinality.
  - `gen_ai.conversation.id` is set only from a real conversation ID; trace IDs and random UUIDs must not be used as a fallback.
  - `gen_ai.usage.input_tokens` *includes* cached tokens, and cache_read is a subset. Billed counts are preferred.
  - `gen_ai.response.finish_reasons` records one entry per generation.
  - Input/output messages, system instructions and tool definitions are **opt-in** ("likely to contain sensitive information"). `_ref` variants can point to external storage instead.
  — [OTel GenAI agent spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md)
- Anthropic's research system used full production tracing to diagnose failures, and monitored decision patterns without reading conversation contents. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- Anthropic's cost guide: in agent loops the median share of input read from cache is 84%; below about 80% "something is probably breaking the cache". Check that `cache_read_input_tokens` dominates. **[vendor-measured]** — [Claude docs: optimizing for cost](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)
- OWASP LLM06 (Excessive Agency) commentary advises auditing every tool call: who requested it, its parameters and its result (secondary source). — [Strobes summary of OWASP 2025](https://strobes.co/blog/owasp-top-10-risk-mitigations-for-llms-and-gen-ai-apps-2025)

### Inferences
- **Applies to nexus.**
  - Self-hosted Langfuse is fine; it ingests OTel. Name the top-level span as a workflow (`invoke_workflow nexus`) and each specialist as `invoke_agent <role>` with low-cardinality role names. Map `gen_ai.conversation.id` to the LangGraph `thread_id`, which is a real conversation ID because follow-ups reuse the thread.
  - Things to log on every run:
    - per-LLM-call input, output, cache-read and cache-write tokens and computed cost;
    - cache-hit ratio per run, alerting or flagging below about 80%;
    - finish_reason, where max_tokens cut-offs are a known failure source;
    - every tool or command call with argv, exit code, duration, timeout hit, and allow/deny/ask decision;
    - every interrupt with its payload and the human's decision (approve/edit/reject) and latency;
    - checkpoint IDs at resume;
    - budget consumed versus the cap, and steps used versus the limit per specialist;
    - the final gate result.
  - Because traces contain repo content and possibly secrets, keep content capture on (it's self-hosted and needed for error analysis) but redact env and secret patterns before export.
- Because the conventions are Development status, expect attribute renames. Pin instrumentation versions.

### Gaps
- I didn't fetch the `execute_tool` span doc, the metrics conventions, Langfuse's own OTel mapping of `gen_ai.*`, or LangSmith practice.

## 3. Durable execution and resume

### Takeaway
LangGraph's checkpointer gives step-level durability: it resumes from the last completed node and **re-runs the interrupted node from its start**. Side effects therefore must be idempotent or placed after interrupt() or in their own node. Temporal, DBOS and Restate give activity-level exactly-once-ish semantics with more machinery. For a single-developer, manually run tool with SQLite, LangGraph's model is adequate if side effects are designed for replay.

### Cited Findings
- On resume the node restarts from its beginning, so code before `interrupt()` runs again: make pre-interrupt side effects idempotent. Don't do non-idempotent work (creating records, appending to lists) before `interrupt()`. Put side effects after the interrupt or in a separate node. Retries can still repeat an effect if a node fails after committing it, so use idempotent operations or deduplicate. — [LangGraph interrupts docs](https://docs.langchain.com/oss/python/langgraph/interrupts)
- Don't wrap `interrupt()` in a bare try/except, because it catches the interrupt. Interrupts within a node are matched by index, so don't skip them conditionally or loop over them non-deterministically. Call interrupt() once per node and loop back via a conditional edge. Payloads must be JSON-serialisable. Resume only with `Command(resume=...)` on the same `thread_id`. — [LangGraph interrupts docs](https://docs.langchain.com/oss/python/langgraph/interrupts)
- Parallel branches that interrupt are resumed in one call with a map from interrupt ID to value. With `langgraph>=1.2.12`, typed resume schemas (Pydantic/TypedDict) validate resume values. When a subgraph is called as a function, both parent and subgraph nodes restart on resume. Static breakpoints are for debugging only. — [LangGraph interrupts docs](https://docs.langchain.com/oss/python/langgraph/interrupts)
- In-memory savers lose state on restart; use `SqliteSaver` or `PostgresSaver` for persistence. Subgraphs keep their own checkpoint namespace. — [LangGraph durable execution](https://docs.langchain.com/oss/python/langgraph/durable-execution)
- Durability modes (from search snippets of the LangGraph docs):
  - `sync` writes the checkpoint before the next step.
  - `async` writes in the background, with a small risk of losing the checkpoint on a crash.
  - `exit` persists only when the graph exits (finish, error or interrupt), so a mid-run crash is unrecoverable.
  - `async` replaces `checkpoint_during=True`.
  - The default is unverified; one Medium post says `async`.
  — [LangGraph checkpointers docs (search result)](https://docs.langchain.com/oss/python/langgraph/checkpointers), [LangGraph reference: Durability](https://reference.langchain.com/python/langgraph/types/Durability)
- Anthropic's research agents resume from where an error occurred rather than restarting, combining retry logic and regular checkpoints with letting the model adapt when told a tool is failing. They use "rainbow deployments" so code updates don't break in-flight agents. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- Comparison of the durable execution engines (secondary 2026 blogs, unverified):
  - DBOS is a library on Postgres with LangGraph/Pydantic AI integrations.
  - Temporal is the heavyweight standard for multi-team, multi-language or days-long workflows.
  - Restate is lightweight and BSL-licensed.
  - LangGraph checkpoints into your own DB and re-executes the interrupted step.
  — [HackerNoon comparison](https://hackernoon.com/durable-execution-for-ai-agents-langgraph-dbos-inngest-and-temporal-compared), [developersdigest 2026](https://www.developersdigest.tech/blog/durable-ai-agent-frameworks-compared-2026), [youngju.dev 2026](https://www.youngju.dev/blog/culture/2026-05-14-durable-execution-engines-2026-temporal-restate-inngest-trigger-dev-dbos-deep-dive-2026.en)

### Inferences
- **Applies to nexus.**
  - Keep LangGraph and SQLite; this matches the standing decision. Temporal and the others solve multi-worker, long-wait, cross-service problems nexus doesn't have.
  - Audit every node that both does a side effect (writes files, runs a command, calls the LLM and bills money) *and* calls interrupt(). The diff-approval node should compute the diff, interrupt, then apply it in a separate node or after the interrupt. Applying should be idempotent, for example by checking file content hashes before writing, or applying a patch only if not already applied.
  - The approval=ask command node should interrupt *before* running the command. Nothing billable or mutating should sit before the interrupt; an LLM call before interrupt() means paying twice on resume.
  - Set `durability="sync"` explicitly rather than rely on a default. nexus is low-throughput, so the overhead is irrelevant and crash-resume becomes deterministic.
  - Use typed resume schemas for the approve/edit/reject payloads.
  - "Rainbow deployment" for nexus means a schema or graph change can break resumption of old SQLite threads. Version the state schema, and refuse or migrate old threads explicitly.

### Gaps
- I didn't confirm the LangGraph default durability mode or `@task` replay semantics from the primary doc page; the fetch returned only an overview. No measured reliability comparison between LangGraph and Temporal was found; the sources are blogs.

## 4. Human-in-the-loop: granularity and approval fatigue

### Takeaway
Gate high-risk, irreversible actions with mandatory review. Make the review payload editable (approve, edit, respond/reject). Reduce prompt volume by sandboxing and allow-listing low-risk actions rather than asking per call. Approval fatigue is explicitly recognised as a security problem.

### Cited Findings
- LangChain "ambient agents" (14 Jan 2025) defines three HITL patterns:
  - **Notify**: flag an event without acting.
  - **Question**: ask for missing info instead of guessing.
  - **Review**: approve, edit directly, or give feedback for revision.
  It hard-codes review for especially dangerous actions and puts high-risk actions (DB changes, important emails) behind sign-off. The "Agent Inbox" collects outstanding requests. — [LangChain blog](https://www.langchain.com/blog/introducing-ambient-agents)
- LangGraph tool-approval pattern: call interrupt() inside the tool. The resume payload can override the tool's arguments or cancel the call. — [LangGraph interrupts docs](https://docs.langchain.com/oss/python/langgraph/interrupts)
- Anthropic (20 Oct 2025): "approval fatigue" makes users stop scrutinising approvals, which is less safe. **[vendor-measured]** Sandboxing cut permission prompts by 84% internally. — [Anthropic: Claude Code sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing)
- OWASP LLM06 "excessive autonomy" means high-impact actions taken without human approval; the mitigation is to require approval for destructive or high-risk actions (secondary summary). — [Strobes](https://strobes.co/blog/owasp-top-10-risk-mitigations-for-llms-and-gen-ai-apps-2025)

### Inferences
- **Applies to nexus.**
  - Per-batch diff approval sits at the right granularity for a coding assistant: it is per *effect batch*, not per tool call and not only per plan. Keep the edit option (let the user amend the diff or send feedback) and not just yes/no.
  - Consider a **plan approval** before the first expensive specialist run. It is cheap to review and prevents wasting the $2 budget on a misread request. This is the "Question" pattern for ambiguous requests.
  - Keep approval=ask only for commands with external effects or irreversible ones (network, publishing, deleting). Read-only and local-test commands should be allow-listed without asking, to avoid fatigue.
  - Log the approval rate: if the user approves more than about 95% unchanged, the gate is probably fatigue-inducing noise. That threshold is my inference, not a sourced figure.

### Gaps
- No measured studies on optimal approval granularity for coding agents were found. The 84% figure is Anthropic-internal.

## 5. Cost control

### Takeaway
Measured levers in order of impact, per Anthropic's Nov 2026 cost guide **[vendor-measured]**: prompt caching (3–7× cost difference), trimming context, effort choice (low with a re-run at high on failure beats all-high), model choice judged by *cost per solved task*, hard budgets and `max_tokens` caps. Multi-model routing gives the narrowest gains. Multi-agent systems use about 15× chat tokens.

### Cited Findings
- **[vendor-measured]** Agents use about 4× the tokens of chat and multi-agent systems about 15×. Token usage explained 80% of BrowseComp performance variance, and tokens plus tool calls plus model explained 95%. — [Anthropic multi-agent research (Jun 2025)](https://www.anthropic.com/engineering/multi-agent-research-system)
- **[vendor-measured]** Anthropic's cost guide, Opus 5.5 / Sonnet 5.5 era:
  - **Caching:** without caching, a task costs 3.1× more on Sonnet 5.5 (SWE-bench Pro) and 7.3× more on a Sonnet 5.5 bug-triage agent. A cache read is about 0.05× the input price on Sonnet/Opus 5.5. Cache writes cost 1.25× (5-minute TTL) or 2× (1-hour TTL). Put per-request volatile text at the end of the newest user turn.
  - **Cache-breaking edits:** editing the system prompt mid-conversation cost about 25–50× putting the same text in a message, and changing top-level effort cost about 20–40× a per-message change.
  — [Claude docs: optimizing for cost](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)
- **[vendor-measured]** Effort, max_tokens and time awareness:
  - **Effort:** Opus 5.5 on SWE-bench Pro scored 87.4% at low ($0.11/task), 92.8% at medium ($0.21) and 95.3% at high ($0.29). Running low and re-running failures at high gave about 97% at about $0.17/task. But low effort was 34 points worse than medium on an internal defect-search benchmark.
  - **max_tokens:** a 16,384 cap cut off 25% of attempts (57.6% solved, against 75.6% at 64k).
  - **Time awareness:** telling the agent that time matters and showing elapsed time cut cost by 60% (-4.1 points).
  — [Claude docs: optimizing for cost](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)
- **[vendor-measured]** Routing:
  - **Advisor pattern** (cheap executor escalates to a stronger model): +1.7 points at about 2.1× cost, and no gain when the executor rarely consulted.
  - **Orchestrator pattern** (strong model delegates to cheaper workers): only helped for routine work with a long tail, or work bigger than one context window. Opus 5.5 with Sonnet subagents was about a third cheaper on defect search. For single dependent chains, one model at lower effort won.
  - **Upgrades:** upgrading Sonnet 5 to Sonnet 5.5 cut cost per solved task by 87%.
  — [Claude docs: optimizing for cost](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)
- Compaction saved 32% and pruning 39% on a long run. The Batch API is 50% off. **[vendor-measured]** — [Claude docs: optimizing for cost](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)
- Conflict note: a search-result summary attributed different caching figures to the same guide ("2.5–3.7×", "83%/88%"). The fetched page did not contain them, so I'm treating them as unverified or from an older revision. — [search result](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)

### Inferences
- **Applies to nexus.**
  - **Verify caching first.** Each specialist should have a stable system prompt and tool list with a cache breakpoint. Log cache-read share per run in Langfuse; if it's under about 80%, something (timestamps, re-ordered tools, per-run text in the system prompt) is breaking the prefix.
  - **Don't vary effort per call mid-thread.** "All roles at effort medium, constant" is cache-friendly. If roles get different efforts, they should be separate conversations, which they already are per specialist.
  - **Effort experiment.** "All on Sonnet 5.5 medium" is a defensible default. The guide's evidence that low plus a re-run at high on failure beats uniform effort fits nexus well because nexus *has a checkable output* (the gate). Try low effort for the coder, with escalation to medium or high on gate failure. Only adopt it if the eval suite from section 1 shows cost per solved task improves; the defect-search drop warns against lowering effort for reviewer-type roles.
  - **Model routing.** The guide's evidence says routing (for example, Haiku for some roles) gives narrow gains. Defer it until evals exist, which is consistent with the standing all-Sonnet decision.
  - **Budgets.** Keep the $2 run budget and the 30/60 step caps as hard stops. Make sure `max_tokens` isn't so low that it truncates edits; log the `max_tokens` finish_reason. Track **cost per solved task** from evals, not cost per run.

### Gaps
- No independent (non-vendor) measurement of multi-agent cost multiples was found. The Anthropic numbers are internal and directional, as the guide itself says.

## 6. Security: prompt injection, lethal trifecta, sandboxing, secrets

### Takeaway
Prompt injection is not reliably preventable (OWASP LLM01 remains the top risk). The robust defence is architectural: never combine private data, untrusted content and external communication in one agent without breaking a leg of the trifecta. Isolate the filesystem *and* the network. Give the agent the minimum set of narrow tools. Keep real credentials outside the agent's reach.

### Cited Findings
- Simon Willison, "The lethal trifecta" (16 Jun 2025) **[practitioner opinion, widely adopted]**: exfiltration risk arises when an agent combines (1) access to private data, (2) exposure to untrusted content, and (3) the ability to communicate externally. Avoiding the combination is "the only way to stay safe". He points to the design-patterns paper and DeepMind's CaMeL. Guardrails claiming "95%" detection are "a failing grade" in security. — [simonwillison.net](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)
- Anthropic (20 Oct 2025):
  - Both filesystem and network isolation are needed. Without network isolation, a compromised agent can leak SSH keys; without filesystem isolation, it can escape and gain network access. Prompt injection via codebase content is the named threat.
  - Credentials (git credentials, signing keys) are kept outside the sandbox. A proxy holds the real token, gives the client inside a scoped credential, and checks operations, for example that pushes go only to the configured branch.
  - An open-source sandbox runtime is available for custom agents.
  — [Anthropic: Claude Code sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing)
- OWASP Top 10 for LLM Apps 2025 (secondary summaries; the primary OWASP page was not fetched):
  - **LLM01 Prompt Injection** remains #1. Treat model output as untrusted and never let raw output trigger important actions.
  - **LLM06 Excessive Agency** splits into excessive functionality, excessive permissions and excessive autonomy. Mitigations are minimum tools, narrow task-specific tools rather than open-ended ones, approval for high-risk actions, and auditing every call.
  — [Strobes](https://strobes.co/blog/owasp-top-10-risk-mitigations-for-llms-and-gen-ai-apps-2025), [Barracuda (Nov 2024)](https://blog.barracuda.com/2024/11/20/owasp-top-10-risks-large-language-models-2025-updates)

### Inferences
- **Applies to nexus.** Where the trifecta legs sit:
  - **Untrusted content:** the repo itself (README, issues, code comments, dependency files, test output) is attacker-controllable.
  - **Private data:** env, secrets, other files on the machine.
  - **External communication:** any network-capable command (pip install, curl, git push), and the Langfuse export.
- Current mitigations map well:
  - The allow-listed TOML commands are OWASP's "narrow tools" advice.
  - Running with a clean env removes secrets from the private-data leg.
  - The time limit bounds runaway commands.
  - approval=ask is human gating for the external-communication leg.
- Remaining gaps to consider:
  1. **Network isolation for allow-listed commands.** "pytest" can execute arbitrary repo code; a malicious conftest.py can call out. Allow-listing argv doesn't sandbox what the program does. Run commands in a sandbox with no network by default, for example Anthropic's open-source sandbox runtime, a container, or OS-level sandboxing. On Windows this is harder; it's a documented gap.
  2. **Filesystem scope.** Restrict writes to the project worktree, and block reads of home-directory secrets (~/.ssh, cloud creds).
  3. **Don't let model output reach approval=allow paths unvalidated.** Validate the argv against the allow-list *structurally* (exact program plus a constrained argument pattern), not by prefix string match.
  4. **Secrets in traces.** Redact before sending to Langfuse, even when self-hosted.
  5. **Push and publish.** If nexus ever pushes, use a scoped credential (Anthropic's proxy model) and approve per push.
- Don't rely on an LLM "injection detector" as a primary control, per Willison.

### Gaps
- The primary OWASP 2025 text wasn't fetched; the mitigations come from secondary summaries. No source was found on Windows-specific sandboxing for agent command execution.
