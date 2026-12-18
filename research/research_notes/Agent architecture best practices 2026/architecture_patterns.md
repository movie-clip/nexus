# LLM agent system architecture patterns: vendor and expert guidance, as of Nov 2026

Source dating convention: [date] = publication date. Items marked *(prior knowledge, not re-fetched)* come from well-known posts that I did not re-open in this session. Treat their exact wording as unverified. Vendor claims are labelled **[vendor]**. Independent or third-party material is labelled **[3rd-party]**.

nexus design recap (used in the "applies to nexus" notes): a LangGraph StateGraph orchestrator makes one structured-output Claude call per round. Each call picks scout | reviewer | engineer | tester | finish and writes a brief. Scout and reviewer are read-only Deep Agents that see only the brief. The engineer is a Deep Agent whose edits are staged and approved by a human per batch. Tester and verify are plain code.

## 1. What each vendor or builder currently recommends

### Takeaway
Every major vendor now says the same thing by default. Use the lowest complexity that works: a single call, then a workflow, then a single agent with tools, and only then multi-agent. Multi-agent is justified for context protection, parallel read-heavy exploration, specialization or tool overload, or security boundaries. The 2026 posts from Anthropic and Cognition move from "don't" to "only with a single writer and an orchestrator that owns synthesis".

### Cited Findings
**Anthropic**
- [Dec 19 2024] "Building effective agents" separates *workflows*, where LLMs and tools follow predefined code paths, from *agents*, where the LLM directs its own process. It lists the patterns prompt chaining, routing, parallelization, orchestrator-workers and evaluator-optimizer, and advises finding the simplest solution and adding complexity only when needed. **[vendor]** *(prior knowledge, not re-fetched)* — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- [Jun 13 2025] Multi-agent research system: an Opus 4 lead with Sonnet 4 subagents beat single-agent Opus 4 by 90.2% on an internal research eval. **[vendor, internal eval]** — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Jan 23 2026] "When to use multi-agent systems": start with a single agent. Teams that spent months on multi-agent designs found that better prompting of one agent matched them. Multi-agent "consistently" wins in three cases: (1) context protection, for subtasks producing more than about 1k tokens of mostly irrelevant output, (2) parallelization, which buys thoroughness rather than speed, (3) specialization, at 15–20+ tools, unrelated domains, or conflicting system prompts. **[vendor]** — [Claude blog](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)
- [Jan 23 2026] Same post: "Decompose by context, not by problem type." Splitting by work type (one agent writes features, one tests, one reviews) causes constant handoffs that lose context. In a role-based experiment with planner, implementer, tester and reviewer agents, the subagents spent more tokens coordinating than working. Good boundaries are independent research paths, components with clean interfaces, and *blackbox verification* that needs only test results. Poor boundaries are sequential phases of the same work and tightly coupled components. — [Claude blog](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)
- [Feb 5 2026] "Building a C compiler with a team of parallel Claudes" is a parallel-agent demonstration. I saw the title only. — [Anthropic engineering index](https://www.anthropic.com/engineering)
- [Mar 24 2026] "Harness design for long-running application development" uses three agents: a planner that turns a 1–4 sentence prompt into a spec, a generator, and an evaluator that drives the running app through Playwright MCP and grades against hard thresholds. The agents communicate via **files** and a negotiated "sprint contract" that defines "done". — [Anthropic](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- [Apr 8 2026] "Scaling Managed Agents" splits the agent into a session (a durable append-only event log outside the context window), a harness ("brain"), and a sandbox ("hands", called via `execute(name, input) → string`). A crashed harness resumes from the log. Credentials never enter the sandbox. Context management lives in the harness and durability lives in the session. — [Anthropic](https://www.anthropic.com/engineering/managed-agents)
- Other 2025–26 Anthropic posts relevant to this design, titles and dates from the index only: Effective context engineering [Sep 29 2025], Effective harnesses for long-running agents [Nov 26 2025], Claude Code auto mode [Mar 25 2026], The components of agent memory [Nov 6 2026]. — [Anthropic engineering index](https://www.anthropic.com/engineering)
- [Nov 26 2025] Long-running harness, per third-party coverage: an initializer agent creates init.sh and claude-progress.txt, and later sessions read these plus the git history. **[3rd-party summary]** — [InfoQ](https://www.infoq.com/news/2026/04/anthropic-three-agent-harness-ai/)

**OpenAI**
- [Apr 2025] "A practical guide to building agents" names two patterns: manager (agents as tools) and decentralized handoffs. It advises getting as far as possible with one agent before splitting. **[vendor]** (date from prior knowledge) — [OpenAI](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/)
- [Agents SDK docs, current] LLM orchestration suits open-ended tasks. *Code orchestration* makes tasks "more deterministic and predictable, in terms of speed, cost and performance". Its patterns are structured-output routing, chaining, evaluator loops, and parallel runs with `asyncio.gather`. The two can be mixed. Use agents-as-tools when the manager should keep control and combine outputs. Use handoffs when the specialist should own the rest of the turn. — [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/multi_agent/)
- [Mar 16 2026] Codex subagents reached GA. They run in parallel threads and Codex merges their results into one answer. Built-in roles are explorer and worker. Custom agents are TOML files in `.codex/agents/`. Subagents inherit the parent's sandbox and approval settings and cannot override them. They use more tokens than a single-agent run. **[3rd-party reports of OpenAI docs; I did not fetch the official page]** — [Simon Willison](https://simonwillison.net/2026/Mar/16/codex-subagents/); [D. Vaughan](https://codex.danielvaughan.com/2026/05/06/codex-subagents-official-docs-reference-patterns-csv-batch/). The sources conflict on whether delegation is ever automatic: one says only on explicit request, the other says also when AGENTS.md or skills instruct it.

**LangChain / LangGraph**
- [Jan 21 2026] "Building Multi-Agent Applications with Deep Agents" (Runkle, Trivedy) presents two primitives: subagents, for context isolation against "context rot" (it cites Chroma's research), and skills, for progressive disclosure. The advice is "Start with subagents for context management, add skills…". The post reports no benchmarks and does not discuss parallel writes. **[vendor]** — [LangChain blog](https://www.langchain.com/blog/building-multi-agent-applications-with-deep-agents)
- [Deep Agents docs, current] In the default `isolated` mode, a subagent sees **only the task description**. It does not inherit the parent's system prompt, middleware or skills, and it inherits tools unless you override them. A `fork` mode (beta, deepagents>=0.7.13) passes the parent's (compacted) history plus the task, and forks cannot call `task`. The parent receives only the final message, or JSON if `response_format` is set. If a subagent errors, its state changes are not returned. The docs advise writing a self-contained brief, asking for concise structured output, and giving a focused tool set. Async subagents exist for parallel work with mid-flight steering. — [LangChain docs](https://docs.langchain.com/oss/python/deepagents/subagents)
- Gap: I did not re-fetch LangGraph's "workflows and agents" page or the ambient-agents posts (2025). These are known to mirror Anthropic's workflow/agent taxonomy, but that is unverified here.

**Cognition**
- [~Jun 2025] "Don't Build Multi-Agents" argued that parallel subagents make conflicting implicit decisions. Its principles were to share full context and traces, not just messages, and that actions carry implicit decisions. **[vendor]** (date inferred from the follow-up saying "10 months ago") — [Cognition](https://cognition.ai/blog/dont-build-multi-agents)
- [Apr 22 2026] "Multi-Agents: What's Actually Working" (Walden Yan): multi-agent works when **writes stay single-threaded** and the other agents add intelligence rather than actions. Patterns that work: (a) a generator-verifier code reviewer with a *clean context*, which sees the diff but not the coder's history (Devin Review reports about 2 bugs per PR, about 58% severe); (b) a "Smart Friend", where a smaller model escalates to a larger one using a *fork of full context*, described as the "80/20" approach; (c) a manager that splits work into child Devins ("map-reduce-and-manage"). Patterns that don't work: unstructured swarms ("mostly a distraction") and parallel writers. Manager pitfalls: being over-prescriptive, assuming children share its state, and cross-agent messaging not happening by default. **[vendor; metrics self-reported]** — [Cognition](https://cognition.com/blog/multi-agents-working)
- One commentary argues that "Cognition reversed itself" overstates the change, because the original warnings still hold for parallel-writer swarms. **[3rd-party]** — [knomit](https://knomit.io/blog/consensus-by-merge/)

**Google**
- [Dec 2025, covered by InfoQ Jan 2026] The ADK developer guide gives 8 patterns built from Sequential, Parallel and Loop workflow agents: sequential pipeline, coordinator/router, parallel fan-out, generator-critic, human-in-the-loop, composite, and others. Parallel agents share session state, so each must write a unique key to avoid races. Loops should be bounded. **[vendor]** — [Google Developers Blog](https://developers.googleblog.com/developers-guide-to-multi-agent-patterns-in-adk/); [InfoQ](https://infoq.com/news/2026/01/multi-agent-design-patterns)
- [Google Cloud Architecture Center, undated in fetch] Use a deterministic workflow when steps are predictable, a single agent for multi-step tool tasks ("start with a single agent"), and multi-agent when one agent struggles with distinct responsibilities. Cost and latency rank from sequential (low) through coordinator and hierarchical (high) to swarm (highest, with a risk of not converging). Review-critique is meant for outputs needing strict checks, such as a code security review. Human-in-the-loop is for high-stakes decisions. — [Google Cloud](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)

**Microsoft**
- [ms.date Feb 12 2026, updated Sep 21 2026] The Azure Architecture Center "AI agent orchestration patterns" page advises: "Use the lowest level of complexity that reliably meets your requirements." It calls a single agent with tools "often the right default". Multi-agent is justified by prompt complexity, tool overload, or **security boundaries**. Its patterns are sequential, concurrent, group chat (including maker-checker loops), handoff, and magentic (a manager with a task ledger). — [Microsoft Learn](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns)
- Microsoft Agent Framework is the open-source successor to Semantic Kernel and AutoGen for .NET and Python. It has built-in sequential, concurrent, handoff and magentic orchestrations, plus checkpointing and HITL. It cites more than 20 tools as a reason a single agent struggles. — [Microsoft Learn](https://learn.microsoft.com/en-us/agent-framework/user-guide/workflows/orchestrations/overview)

### Inferences
- The vendors agree on the default ladder: single call, then workflow, then single agent, then multi-agent. They disagree mostly on emphasis. LangChain's Deep Agents material starts from subagents for context management. Anthropic and Microsoft start from a single agent and make you justify the split.
- **Applies to nexus:** nexus is a hybrid. The control loop is LLM-routed, one structured-output call per round, which is close to OpenAI's "structured-output routing" code-orchestration pattern and Google's "coordinator". The verification steps are deterministic code. This matches the mixed LLM/code orchestration that OpenAI and Microsoft describe.

### Gaps
- I did not fetch the official OpenAI Codex subagent page or the 2025 OpenAI practical guide PDF.
- I did not re-verify the LangGraph "workflows and agents" or ambient-agents posts, Harrison Chase's 2026 writing, or Hamel Husain and Chip Huyen. Nothing from them was found within the call budget.

## 2. When a workflow beats an agent loop, and when multi-agent beats a single agent: the evidence

### Takeaway
Fixed workflows win when steps are predictable and you need cost, latency or quality predictability. Multi-agent wins mainly on breadth-first, parallelizable, read-heavy work such as research, at a cost of roughly 3–15× tokens. Most quality evidence is vendor-internal.

### Cited Findings
- Agents use about 4× the tokens of chat, and multi-agent systems about 15×. On BrowseComp, token usage alone explained 80% of performance variance, and tokens plus tool-call count plus model choice explained 95%. **[vendor]** — [Anthropic, Jun 2025](https://www.anthropic.com/engineering/multi-agent-research-system)
- Multi-agent "typically" uses 3–10× more tokens than single-agent for equivalent tasks, because of duplicated context, coordination messages and handoff summaries. Parallel systems often take **longer** overall. **[vendor]** — [Claude blog, Jan 2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)
- Coding has "fewer truly parallelizable tasks than research". **[vendor]** — [Anthropic, Jun 2025](https://www.anthropic.com/engineering/multi-agent-research-system)
- Harness cost versus quality on a retro game maker with Opus 4.5: a solo run took 20 minutes and cost $9, and the core feature was broken. The full planner/generator/evaluator harness took 6 hours and cost $200, more than 20×, with a "noticeably better" result. A DAW build with Opus 4.6 cost $124.70 over about 3h50m. The planner cost $0.46 and each QA round about $3–4. With Opus 4.6 the evaluator became "unnecessary overhead" on tasks the generator could already handle. **[vendor, n=1 anecdotes]** — [Anthropic, Mar 2026](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- Code orchestration is "more deterministic and predictable, in terms of speed, cost and performance". **[vendor]** — [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/multi_agent/)
- Avoid handoff orchestration when "task routing is deterministic and rule-based". Avoid magentic orchestration when a simpler pattern suffices. Magentic cost is "the most variable". Assign smaller models to classification, extraction and formatting agents. **[vendor]** — [Microsoft Learn, 2026](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns)
- Ranked by cost and latency, sequential is lowest and swarm is highest, with a risk of failing to converge. **[vendor]** — [Google Cloud](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)
- Devin Review reports about 2 bugs per PR, about 58% severe. Largest-enterprise Devin usage grew about 8× in 6 months. **[vendor self-report]** — [Cognition, Apr 2026](https://cognition.com/blog/multi-agents-working)

### Inferences
- I found no independent, controlled study comparing single-agent and multi-agent setups for coding. All quantitative claims are vendor-internal or anecdotal (n=1 builds).
- **Applies to nexus:** nexus already uses deterministic code where the step is predictable (tester and verify). That matches all the vendors. The open question is the LLM-routed loop: when rounds follow a predictable order, such as scout → engineer → tester, a fixed edge or rule would be cheaper and more predictable, per the OpenAI, Microsoft and Google guidance. The structured-output router is justified for the cases that really branch.
- **Applies to nexus:** the role-based split of scout, reviewer, engineer and tester resembles the "decompose by problem type" approach that Anthropic's Jan 2026 post warns about, the one where the planner/implementer/tester/reviewer experiment spent more tokens coordinating than working. The difference is that nexus's scout and reviewer are read-only and the tester is code. Only the engineer writes, so most of the handoff cost Anthropic describes is avoided.

### Gaps
- No token-multiple or cost data was found specifically for supervisor-style coding loops like nexus.
- No independent benchmarks were found (e.g. MAST failure taxonomy studies were not searched within budget).

## 3. Orchestrator-worker / supervisor designs: context passing, merging results, failure modes

### Takeaway
Builders have converged on four rules: a self-contained brief for isolated read-only workers; clean context for verifiers, which should see the artifact and the criteria but not the history; a full-context fork when the helper must reason like the parent; and results that come back as compact summaries or file references and are merged by a single orchestrator. The main failure modes are vague briefs that cause duplicated or misdirected work, telephone-game loss across handoffs, parallel writers making conflicting implicit decisions, early victory claims by verifiers, and shared mutable state.

### Cited Findings
**Passing context**
- A brief must include an objective, an output format, guidance on tools and sources, and clear task boundaries. **[vendor]** — [Anthropic, Jun 2025](https://www.anthropic.com/engineering/multi-agent-research-system)
- An isolated subagent knows only the task description, so the brief must be self-contained. Fork mode carries the parent's history for "continue from here" tasks. Changing a fork's prompt or tools breaks prompt-cache prefix sharing. — [LangChain Deep Agents docs](https://docs.langchain.com/oss/python/deepagents/subagents)
- Verifiers should receive the artifact, clear success criteria and tools, **not the build history**. — [Claude blog, Jan 2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them). Cognition agrees: the reviewer does best with clean context, seeing the diff without the coder's history. — [Cognition, Apr 2026](https://cognition.com/blog/multi-agents-working)
- Cognition's counterpoint is to "share as much context as possible", with a full-context fork to the smart model as the 80/20 approach. Its 2025 post argued for sharing full traces. — [Cognition, Apr 2026](https://cognition.com/blog/multi-agents-working). The two positions reconcile by role: a *helper or advisor* gets a full fork, a *verifier* gets a clean context.
- Decide per hop whether the next agent needs raw context, a summary, or only new instructions. "If your agent can work without accumulated context… take that approach." Persist task progress externally so the system can resume. — [Microsoft Learn, 2026](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns)
- Long-running harnesses pass state via files and structured handoff artifacts (spec, sprint contract, progress files, git) rather than chat history. Context resets were needed for Sonnet 4.5 but dropped for Opus 4.5, which used continuous sessions with compaction. — [Anthropic, Mar 2026](https://www.anthropic.com/engineering/harness-design-long-running-apps); [Anthropic Managed Agents, Apr 2026](https://www.anthropic.com/engineering/managed-agents)

**Merging results**
- Return compact summaries. One example cuts more than 2,000 tokens of order history down to about 50–100 tokens. — [Claude blog, Jan 2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)
- Subagents write outputs to external storage and return lightweight references. The lead synthesizes and decides whether more work is needed, and a separate CitationAgent handles attribution. — [Anthropic, Jun 2025](https://www.anthropic.com/engineering/multi-agent-research-system)
- The manager pattern keeps one owner of the final answer, who combines specialist outputs. — [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/multi_agent/). Codex merges parallel subagent results into one response. — [Simon Willison, Mar 2026](https://simonwillison.net/2026/Mar/16/codex-subagents/)
- Parallel agents sharing state must write unique keys. — [Google Developers Blog](https://developers.googleblog.com/developers-guide-to-multi-agent-patterns-in-adk/). Concurrent orchestration needs an explicit conflict-resolution strategy. — [Microsoft Learn](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns)

**Failure modes**
- Vague briefs caused duplicated searches: two subagents both covered 2025 supply chains. Early versions spawned 50 subagents for simple queries and sent each other excessive updates. Synchronous fan-out blocks steering and stalls on the slowest subagent. — [Anthropic, Jun 2025](https://www.anthropic.com/engineering/multi-agent-research-system)
- Other failure modes: the telephone game, coordination overhead, "early victory" (a verifier runs 1–2 tests and declares success), misrouting by specialized orchestrators, and per-agent prompt maintenance. — [Claude blog, Jan 2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)
- Parallel writers make conflicting implicit decisions. Managers are over-prescriptive and assume children share their state. — [Cognition, Apr 2026](https://cognition.com/blog/multi-agents-working)
- Agents overrate their own work, so a separate, tuned-skeptical evaluator works better than self-critique. — [Anthropic, Mar 2026](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- Other antipatterns: sharing mutable state between concurrent agents, not validating output before passing it on (it cascades), handoff ping-pong loops, and unbounded context growth. Bound loops with iteration limits. Scope HITL gates to sensitive tool calls and persist state at gates so work isn't replayed. — [Microsoft Learn](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns)

### Inferences
- **Applies to nexus: matches**
  - Scout and reviewer are isolated, read-only Deep Agents that see only a brief. This is the Deep Agents default and Anthropic's "context-isolated lookup / verification subagent".
  - The engineer is the single writer, which is Cognition's core rule.
  - Per-batch human approval of staged edits matches Microsoft's "mandatory gate scoped to sensitive operations".
  - Code-based tester and verify are blackbox verification, the boundary Anthropic calls good.
- **Applies to nexus: risks and divergences**
  - (a) The orchestrator's brief is the only channel to isolated workers, so the four-part brief (objective, output format, tools and sources, boundaries) should be enforced in the structured-output schema. Otherwise the duplicated or misdirected work Anthropic saw is likely.
  - (b) The engineer seeing only a brief diverges from Cognition's advice that the *writer* should have rich context. Scout findings must reach the engineer either verbatim or as file references, not as a lossy re-summary. This is the telephone-game risk.
  - (c) The reviewer should get the diff plus the criteria but not the engineer's history. That clean context matches both vendors.
  - (d) Worker results should come back as compact structured output (`response_format`) or as file references, with the orchestrator as sole merger.
  - (e) Guard against "early victory" by having the tester run the full suite, not a sample.
  - (f) If nexus ever parallelizes, only read-only roles should run concurrently.
  - (g) Durable state across rounds should live outside the LLM context, for example in LangGraph checkpoints or progress files, as in Managed Agents and the Microsoft guidance.

### Gaps
- No vendor gives a quantitative comparison of brief-only versus forked context for coding workers.
- LangChain docs do not say exactly which state keys are excluded from forks.

## 4. The 2025→2026 consensus shift

### Takeaway
Yes, there is a shift. In 2025 the message was "pick a pattern, be wary of multi-agent". By 2026 it is "invest in the **harness** around one strong agent". In that view, sub-agents are mainly for context isolation, read-only research or verification, or escalation, writes stay single-threaded, state is durable outside the context window, and every harness component is revisited when a new model arrives.

### Cited Findings
- Cognition moved from "don't" in Jun 2025 to "single writer and multiple agents adding intelligence", with managers and children in production, in Apr 2026. — [Cognition](https://cognition.com/blog/multi-agents-working)
- Read-only search subagents were "the early norm" but look more like tool calls than collaboration. — [Cognition, Apr 2026](https://cognition.com/blog/multi-agents-working)
- "Each harness component reflects an assumption about what the model cannot do alone", and those assumptions go stale. Remove pieces one at a time and measure. Re-examine the harness with each new model. — [Anthropic, Mar 2026](https://www.anthropic.com/engineering/harness-design-long-running-apps). Context resets became "dead weight" with Opus 4.5. — [Anthropic, Apr 2026](https://www.anthropic.com/engineering/managed-agents)
- Managed Agents is a "meta-harness": stable interfaces for session, harness and sandbox, a durable session log instead of irreversible compaction, and stateless harnesses that cut p50 TTFT by about 60% and p95 by more than 90%. — [Anthropic, Apr 2026](https://www.anthropic.com/engineering/managed-agents)
- LangChain markets Deep Agents as an "agent harness" (planning, filesystem, subagents, skills). — [LangChain](https://www.langchain.com/deep-agents)
- Codex [Mar 2026] and Claude Code ship subagents as a first-class feature, with explorer and worker roles in Codex, inheriting parent permissions. — [Simon Willison](https://simonwillison.net/2026/Mar/16/codex-subagents/)
- Third-party framing such as "the harness is the product" exists, but it is commentary. **[3rd-party]** — [markdown.engineering, Apr 2026](https://www.markdown.engineering/blog/2026-04-12-agent-engineering-2026)
- Thresholds "will shift as models improve". — [Claude blog, Jan 2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)

### Inferences
- The points of genuine disagreement that remain: (1) how much context to share, where Cognition says a full fork and Anthropic and LangChain default to an isolated brief, reconcilable by role; (2) whether to start from subagents (LangChain) or from a single agent (Anthropic, Microsoft, OpenAI); (3) whether evaluator agents still pay off as models improve (Anthropic says it depends on the task).
- **Applies to nexus:** the design sits in the 2026 mainstream: a single writer, read-only isolated helpers, a code verifier, a human gate, and durable graph state. The main divergence from the "single strong agent + subagents" archetype is that nexus's orchestrator is a *router that never acts*. The leading 2026 designs (Claude Code, Codex, Devin) put the strong agent in the writer seat, with full working context, and let *it* spawn read-only helpers. In nexus the writer receives a brief from a separate router. That reintroduces one handoff, the router-to-engineer brief, which is the hop most exposed to the telephone-game and lost-context failures. Per Anthropic's "remove components and measure" advice, a worthwhile experiment is to compare the current router plus engineer against an engineer-led loop where the engineer calls scout and reviewer as tools, keeping the human gate and code tester.

### Gaps
- I found no independent survey quantifying adoption of these patterns. Evidence of the shift comes from vendor blogs and product launches.
- I did not check Google ADK or Microsoft for 2026-specific changes beyond the docs cited.
