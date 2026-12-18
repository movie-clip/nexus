# Context engineering, tool design, skills and MCP for LLM agents (state as of Nov 2026)

Scope note: Primary sources are Anthropic engineering posts and Claude docs, the LangChain blog, Manus, Cognition and Chroma. Most of the measured numbers come from vendors measuring their own systems; each one is marked "vendor-measured". The Chroma context-rot study is the only third-party controlled study here (Chroma is also a vendor, of retrieval infrastructure). The Claude docs fetched on 2026-11-16 list the current model family (Sonnet 5.5, Opus 5.5 and others), and their pricing is used below.

nexus design assumed throughout: a LangGraph orchestrator makes one structured-output Sonnet call per round. Its user message is rebuilt each round from state and includes every specialist report in full. Specialists are Deep Agents that receive a brief and have read_file/grep/glob, a per-role SKILL.md shelf, AGENTS.md/CLAUDE.md memory and a 30–60 call cap, and they return free-text reports. Specialist cost breakdown: thinking 38%, file-read results 21%, start prompt 14%, grep 9%.

---

## 1. Context engineering: what the main practitioners recommend

### Takeaway
The sources agree on one goal: the smallest set of high-signal tokens. The techniques that follow from it are just-in-time retrieval through lightweight references (paths, queries), clearing or offloading old tool results before summarising, writing notes and artifacts to files, and isolating sub-tasks in sub-agents that return condensed results of 1–2k tokens. Context rot is measured, not just claimed: accuracy drops as input grows, even on trivial tasks.

### Cited Findings
**Anthropic, "Effective context engineering for AI agents" (2025-09-29)**
- Guiding principle: find "the smallest possible set of high-signal tokens" that makes the desired outcome likely. Context is a finite "attention budget" with diminishing returns, because attention covers n² token pairs. Performance degrades gradually rather than falling off a cliff. — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- System prompts should be written at the "right altitude": neither brittle if-else logic nor vague guidance. Organise them with XML tags or Markdown headers. Start minimal on the best model and add instructions only in response to observed failures. — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Prefer a few diverse, canonical examples over long lists of edge-case rules. — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Just-in-time retrieval: the agent keeps lightweight references (file paths, queries, links) and loads data with tools when it needs it. This is slower and needs guidance to avoid wasted context. A hybrid (some data upfront, the rest explored on demand) suits less dynamic domains. Default advice: "do the simplest thing that works." — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Compaction means summarising near the limit and restarting from the summary. Tune the compaction prompt for recall first, then precision. Clearing old tool results is "the lightest-touch form of compaction". Claude Code keeps the 5 most recently accessed files after compaction. — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Structured note-taking: write NOTES.md or a to-do list outside the context window and reload it later. — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Sub-agents may use "tens of thousands of tokens or more" but should return condensed summaries of roughly 1,000–2,000 tokens. Suggested fit by task: compaction for long back-and-forth conversations, note-taking for iterative work with milestones, multi-agent setups for parallel research. — [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

**Anthropic, "How we built our multi-agent research system" (2025-06-13), vendor-measured**
- Agents use about 4× the tokens of chat; multi-agent systems use about 15×. Token usage alone explained 80% of performance variance on BrowseComp. An Opus 4 lead with Sonnet 4 sub-agents beat single-agent Opus 4 by 90.2% on an internal eval. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- Sub-agents can write their output to external storage and pass lightweight references back to the lead. This avoids a "game of telephone" and the token cost of copying large outputs through history. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- Each delegation needs "an objective, an output format, guidance on the tools and sources to use" and clear task boundaries. Vague briefs caused duplicated work and gaps. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)

**LangChain, "Context Engineering" (2025-07-02): write / select / compress / isolate**
- Write: keep scratchpads and memories outside the window. Select: instruction files (CLAUDE.md, rules files), memory retrieval, RAG over tool descriptions (cited papers report about 3× better tool-selection accuracy), and grep plus re-ranking for code. Compress: summarise (Claude Code auto-compacted at 95% of the window at the time) or trim. Isolate: sub-agents, sandboxes, and LangGraph state fields that are hidden from the LLM until needed. — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)
- Failure modes, from Drew Breunig: poisoning (a hallucination persists in context), distraction, confusion (superfluous context steers the output) and clash (parts of the context contradict each other). — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)

**LangChain, "Context management for Deep Agents" (2026-01-28): the framework nexus specialists run on**
- Tool results over 20,000 tokens are written to the filesystem and replaced by a path plus a 10-line preview. At 85% of the model's window, older write/edit tool-call arguments are truncated to pointers. If that still isn't enough, an LLM writes a structured summary (session intent, artifacts, next steps) that replaces history, and the full original messages are kept on disk as the canonical record. — [LangChain](https://www.langchain.com/blog/context-management-for-deepagents)
- Their evaluation method: trigger compression early (10–25% of the window) to get more compression events per run. Run "needle" recovery tests after summarisation. Watch for goal drift right after summarising, such as the agent asking for clarification or declaring the task done too early. — [LangChain](https://www.langchain.com/blog/context-management-for-deepagents)

**Manus, "Context Engineering for AI Agents" (2025-07-18)**
- KV-cache hit rate is "the single most important metric for a production-stage AI agent". Manus sees about 100:1 input:output tokens and averages about 50 tool calls per task. — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- Their rules:
  - Keep the prefix stable (no second-precision timestamp at the top).
  - Keep the context append-only.
  - Serialise deterministically (stable JSON key order).
  - Mask tools instead of adding or removing them mid-run.
  - Use the filesystem as unlimited memory, with restorable compression (keep the path or URL, drop the content).
  - Recite goals by rewriting todo.md so they sit in recent attention.
  - Keep errors in context so the model updates its beliefs.
  - Add structured variation to avoid few-shot ruts.
  — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

**Cognition, "Don't build multi-agents" (2025-06-12)**
- Principles: "Share context, and share full agent traces, not just individual messages", and "actions carry implicit decisions, and conflicting decisions carry bad results". Cognition prefers a single-threaded agent, with a compression model for long tasks. It calls parallel sub-agents fragile, but treats Claude Code's narrow, non-parallel question-answering sub-agents as acceptable. The fetched page shows no later revision of this position. — [Cognition](https://cognition.com/blog/dont-build-multi-agents)

**Chroma, "Context Rot" (2025-07-14): third-party controlled study**
- 18 models were tested (5 Anthropic, 7 OpenAI, 3 Google, 3 Qwen), with 194,480 calls. Performance dropped as input length grew, even on simple retrieval and on repeating words. Distractors made it worse: one distractor hurt, and four hurt more. On LongMemEval, focused prompts of about 300 tokens beat full prompts of about 113k tokens significantly for all models. Claude showed the largest gap, mostly through abstentions under ambiguity. — [Chroma](https://www.trychroma.com/research/context-rot)

**Anthropic platform features (docs, fetched 2026-11)**
- Context editing (beta `context-management-2025-06-27`):
  - `clear_tool_uses_20250919` replaces the oldest tool results with placeholders. Defaults: trigger at 100k input tokens, keep 3 tool uses. Options include `clear_at_least`, `exclude_tools` and `clear_tool_inputs`.
  - `clear_thinking_20251015` sets how many past thinking turns to keep (default 1).
  - The client keeps the full history.
  - Combined with the memory tool, Claude gets a warning to save notes before results are cleared.
  — [Claude docs: context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- Server-side compaction (`compact_20260112`, default threshold 100k tokens) is the docs' primary recommendation for long conversations. Client-side SDK `compaction_control` is deprecated (removed from the Python SDK in v1.0). — [Claude docs: context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)

### Inferences (applied to nexus)
- **The orchestrator's full specialist reports in every round go against every source above.** Anthropic recommends 1–2k-token condensed returns, plus full artifacts written to files and passed as references. Chroma shows focused context beats full context. LangChain names "distraction" and "confusion" as the risk. Applying this to nexus: have each specialist return a short typed summary, store the full report under a path in state or on disk, and give the orchestrator summaries plus paths. The orchestrator has no file tools in its single call, so if it occasionally needs detail, the graph could inline the full report of only the one or two specialists relevant to the current decision.
- Cognition's critique hits nexus only partly. Its specialists are read-only investigators answering narrow briefs, which matches the Claude Code sub-agent pattern Cognition tolerates, and the orchestrator alone makes the decisions. The risk is in the brief: Anthropic's "objective, output format, tools, boundaries" checklist is the mitigation.
- Specialists already use the Deep Agents defaults (20k-token offload, 85% summarisation). With a 30–60 call cap they probably seldom reach 85%. The bigger lever is the **21% spent on file-read results**: these accumulate below the summarisation threshold. Two ways to cut them are a lower offload threshold, or Anthropic-style tool-result clearing (keep the last N), applied with `clear_at_least` so the cache invalidation is worth it.
- The **38% on thinking** is the largest bucket. See §2: on current models past thinking blocks are kept and re-read as input every turn. `clear_thinking` with a small `keep`, or lower effort or thinking budget for specialist roles, are the direct levers. Both have cache trade-offs (see §2).
- AGENTS.md/CLAUDE.md as memory is the "select via instruction files" pattern. Keep it lean and stable, because it sits in every specialist's start prompt (the 14% bucket).

### Gaps
- I found no independent, controlled measurement comparing "1–2k summaries" with "full reports" as orchestrator input. The recommendation rests on vendor experience plus the Chroma data.
- I didn't verify the current Claude Code auto-compact threshold (95% was LangChain's 2025 figure).

---

## 2. Prompt caching and token cost in multi-step loops

### Takeaway
On current Sonnet models, cache reads cost 5% of base input (Sonnet 5.5). Cost is therefore dominated by whether each round's prompt is a byte-identical prefix of the previous one, ending at a cache breakpoint. An append-only conversation with automatic caching gets this almost for free. A prompt rebuilt each round gets it only if the stable parts are byte-identical, come first, and sit in separate content blocks with a breakpoint after them.

### Cited Findings
- **Pricing (per MTok).** Writes and reads are multiples of the base input price.

  | Model | Base input | 5-min write (1.25×) | 1-hour write (2×) | Cache read |
  |---|---|---|---|---|
  | Sonnet 5.5 | $2 | $2.50 | $4 | $0.10 (0.05×) |
  | Sonnet 4.x | $3 | — | — | $0.30 (0.1×) |

  — [Claude docs: prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- Minimum cacheable length is 512 tokens on Sonnet 5.5 and 1,024 on Sonnet 5/4.x. Shorter prompts are silently not cached. — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- **Prefix and breakpoint mechanics:**
  - Cache order is tools → system → messages, and a change invalidates that level and everything after it.
  - Up to 4 breakpoints are allowed. Cache writes happen *only at breakpoints*.
  - Each breakpoint looks back 20 blocks for an earlier entry. The lookback "does not discover stable content behind a breakpoint".
  - Put the breakpoint on the *last block identical across requests*, with timestamps and per-request content after it.
  - Automatic caching (top-level `cache_control`) moves the breakpoint to the last cacheable block as the conversation grows.
  — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- **What breaks the cache:**
  - Changing tool definitions invalidates everything.
  - Changing `tool_choice` or adding/removing images invalidates messages.
  - Changing the thinking config (mode or `budget_tokens`) always invalidates messages, and sometimes system and tools.
  - Changing `output_config.effort` is model-specific.
  - Unstable JSON key order breaks it.
  — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- **Thinking and cache:**
  - On Opus 4.5+ and Sonnet 4.6+, past thinking blocks are kept by default, and cached thinking blocks count as input tokens when read.
  - Dropping thinking blocks changes the prefix from that point on.
  - Clearing thinking through context editing invalidates the cache where the clearing happens.
  - Clearing tool results also invalidates the cache, so use `clear_at_least` to make each clear worth the re-write.
  — [Claude docs: prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching); [Claude docs: context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- Changing a structured-output schema (`output_config.format`) invalidates the prompt cache. Structured outputs also inject an extra system prompt on every request. — [Claude docs: structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- Manus: a single-token change invalidates everything after it. Keep the context append-only and serialisation deterministic. Manus treats cache hit rate as the top production metric. — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

### Inferences (applied to nexus)
- **Rebuilt orchestrator message vs append-only conversation.** Re-sending a growing message is not costly in itself, as long as the earlier part is byte-identical and cached. Rebuilt messages fail when one of three things happens:
  - Something early changes, such as a round counter, a timestamp, status lines or reordered dicts.
  - The whole prompt is one text block, so no breakpoint sits at the boundary of the previous round's content. Writes happen only at breakpoints, so last round's entry ended mid-way through this round's block and can't be matched.
  - Volatile state comes before the reports.

  Concrete design:
  1. Put the fixed instructions and schema in `system`, with a breakpoint.
  2. Put each specialist report in its own content block, in a fixed order, oldest first and never edited.
  3. Place a breakpoint on the last report block.
  4. Put the volatile round state (round number, open questions, budget) in a final block after the breakpoint.

  Then each round pays about 0.05× for all earlier reports and full price only for the new report and the tail. In effect this is an append-only conversation built inside one message, and it gets most of the benefit without changing the LangGraph design. If summaries replace full reports (§1), the absolute size also stays small.
- The 5-minute TTL matters for nexus. Specialists can run for minutes between orchestrator rounds, so the orchestrator's cache may expire between rounds. If a round's gap usually exceeds 5 minutes, a 1-hour breakpoint (2× write) on the system/report prefix may pay off. Measure `cache_read_input_tokens` and `cache_creation_input_tokens` per round to decide.
- Specialists: the Deep Agents loop is append-only, so automatic caching should give high hit rates. Check that the start prompt follows the same order on every run of a role:
  1. Tools (identical set and order)
  2. System prompt
  3. AGENTS.md memory
  4. Skill metadata
  5. The brief, last

  Then the 14% "start prompt" bucket is mostly cache reads after the first run of each role within the TTL.
- The thinking trade-off: keeping past thinking preserves the cache, but every turn re-reads it (at 0.05×). Clearing it saves context but forces a cache re-write at 1.25×. For 30–60-call specialists, lower effort or thinking budget is likely the cleaner lever. Keep the thinking setting constant within a run, because changing it invalidates the cache.
- Keep the orchestrator's structured-output schema fixed across rounds: a schema change invalidates both the prompt cache and the grammar cache.

### Gaps
- I didn't find published measurements of cache hit rates for LangGraph or Deep Agents workloads specifically. I also couldn't confirm whether Deep Agents/LangChain's ChatAnthropic sets automatic caching by default (it needs checking in nexus traces).

---

## 3. Tool design

### Takeaway
Use a few consolidated, clearly distinct, namespaced tools. Tools should return high-signal, paginated or truncated output with steering hints, and errors that say how to fix the call. With many tools, defer definitions behind tool search. For multi-step data work, let the model write code that calls tools so intermediate data never enters context. Vendor-measured gains are large; independent replication is thin.

### Cited Findings
**Anthropic, "Writing effective tools for agents" (2025-09-11)**
- Don't wrap every API endpoint. Build targeted tools: `search_contacts` instead of `list_contacts`, `schedule_event` instead of list+list+create, `search_logs` instead of `read_logs` (returning relevant lines with context). Avoid overlapping tools. — [Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)
- Namespace tools by service and resource (`asana_projects_search`), and test prefix vs suffix naming per model. — [Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)
- Return high-signal fields and resolve opaque IDs to names or 0-indexed IDs, which Anthropic reports reduced hallucination. Offer `response_format: concise|detailed`: in their example the detailed response was 206 tokens and the concise one 72. — [Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)
- Paginate, filter, select ranges and truncate with sensible defaults. Claude Code caps tool responses at 25,000 tokens by default. When truncating, tell the agent how to narrow its next request. Error messages should say what to fix, with an example of valid input, not opaque codes or tracebacks. — [Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)
- Write descriptions as if for a new hire. Use unambiguous parameter names (`user_id`) and strict input/output models. Evaluate with realistic multi-call tasks and read transcripts: redundant calls point to pagination or limit problems, and parameter errors point to description problems. Claude-optimised tools beat expert-written ones on held-out sets (vendor-measured). — [Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)
- In the multi-agent research system, a tool-testing agent rewrote flawed MCP tool descriptions, and later agents finished tasks 40% faster (vendor-measured). — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)

**Anthropic, "Advanced tool use" (2025-11-24, beta `advanced-tool-use-2025-11-20`), vendor-measured**
- Tool Search Tool:
  - Upfront tool-definition overhead dropped from about 77K to about 8.7K tokens (−85%).
  - MCP-eval accuracy went from 49% to 74% on Opus 4 and from 79.5% to 88.1% on Opus 4.5.
  - Anthropic has seen tool definitions consume 134K tokens before optimisation.
  - Use it when definitions exceed 10K tokens or there are more than 10 tools; it is less useful below that.
  — [Anthropic](https://www.anthropic.com/engineering/advanced-tool-use)
- Programmatic Tool Calling (Claude writes code that calls tools in a sandbox):
  - Average tokens fell from 43,588 to 27,297 (−37%) on complex research tasks.
  - Knowledge retrieval went from 25.6% to 28.5%, and GIA from 46.5% to 51.2%.
  - In one example, 200KB of raw data became about 1KB reaching context.
  - Use it for large data, three or more dependent calls, or filtering before the model sees results.
  — [Anthropic](https://www.anthropic.com/engineering/advanced-tool-use)
- Tool Use Examples (1–5 per tool) raised complex-parameter accuracy from 72% to 90%. — [Anthropic](https://www.anthropic.com/engineering/advanced-tool-use)

**Anthropic, "Code execution with MCP" (2025-11-04)**
- Two problems: tool definitions overload context, and intermediate results pass through the model, sometimes twice. A 2-hour transcript copied between tools adds about 50k tokens. — [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)
- The fix is to present MCP servers as a code API on a filesystem, so definitions are disclosed progressively and data is filtered in the sandbox. A Drive→Salesforce example went from about 150k to about 2k tokens (−98.7%, vendor's illustrative example, not a benchmark). PII can be tokenised so the model never sees it. Caveat: this needs secure sandboxing, resource limits and monitoring, which adds operational overhead. — [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)
- Manus: don't add or remove tools mid-run (cache and confusion). Use consistent prefixes (`browser_`, `shell_`) so tools can be masked by group. — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- LangChain cites RAG over tool descriptions giving about 3× better tool-selection accuracy (from cited papers). — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)

### Inferences (applied to nexus)
- Specialists have about 3 read tools plus Deep Agents built-ins, which is well under the 10-tool and 10K-token threshold. Tool search is **not** needed, and neither is RAG over tools.
- **File-read results (21%) and grep (9%) are where the tool-design advice applies.**
  - Make `read_file` default to a line window (offset/limit) with a "file has N lines; call again with offset=…" hint.
  - Make grep return matching lines with small context and a capped match count, plus a narrowing hint ("42 more matches; add a path glob"), not whole files or unlimited hits.
  - Consider a "concise" mode for glob/grep (paths only).

  These follow directly from Anthropic's pagination, truncation and steering guidance. The prompt or skill could also say "grep → read the specific range" as the default pattern. Check what the Deep Agents built-in `read_file` and `grep` defaults currently are before writing custom wrappers.
- Programmatic Tool Calling and code execution would help only if specialists did bulk data processing. For read-only code investigation, the sandbox overhead is probably not worth it. A cheaper analogue is a purpose-built aggregate tool (for example, "find usages of symbol X across the repo, return file:line plus one line each") in place of many grep and read rounds.
- Error messages from nexus tools (path not found, outside allowed root, file too large) should name the fix: suggest the nearest matching path, or "use offset/limit".

### Gaps
- I found no independent (non-vendor) benchmark of tool search or programmatic tool calling. All the figures above are Anthropic's internal evals.

---

## 4. Agent Skills and MCP: adoption, when to use which, security

### Takeaway
Skills (SKILL.md) are a progressive-disclosure format for procedural knowledge: about 100 tokens of metadata per skill sit in context until the skill is triggered. They are now an open standard adopted by dozens of agent tools. MCP is the connector protocol for tools and data. Skills teach *how*; MCP provides *access*. Both are supply-chain attack surfaces: treat third-party skills like installed software and tool output as untrusted.

### Cited Findings
- **Progressive disclosure has three levels.**

  | Level | When loaded | Token cost |
  |---|---|---|
  | 1: metadata (name, description) | Always | About 100 tokens per skill |
  | 2: SKILL.md body | When triggered | Under 5k tokens |
  | 3: bundled files | Only when read | Nothing until read; scripts run and only their output enters context |

  Unused bundled content costs nothing. — [Claude docs: Agent Skills](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- `name`: at most 64 characters, lowercase letters, digits and hyphens only. `description`: at most 1,024 characters, and it must say what the skill does *and when to use it*, because the model matches requests against it. — [Claude docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- Security guidance: use skills only from trusted sources and audit every bundled file. Skills that fetch external URLs are especially risky. Malicious skills can misuse tools or exfiltrate data. "Treat like installing software." Enterprise content scanning exists for claude.ai uploads but not for the Skills API. — [Claude docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- Skills can also store reusable code that agents write while using MCP through code execution. — [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)
- **Adoption:**
  - Anthropic shipped Skills in October 2025 and published the agentskills.io open standard in December 2025.
  - As of mid-2026 the showcase listed about 40 adopters, including GitHub Copilot, VS Code, Cursor, OpenAI Codex, Gemini CLI, Goose and Factory.
  - Reports say Anthropic announced on 2026-10-22 that it would donate Agent Skills to the Agentic AI Foundation (Linux Foundation), citing about 1M published skills and about 280M installs.
  - These are secondary sources whose figures disagree (counts of 30+, 40+ and 70+ platforms) and that I couldn't verify against Anthropic directly.
  — [TechRepublic](https://www.techrepublic.com/article/news-anthropic-agent-skills-foundation-handover/); [Daniel Vaughan](https://codex.danielvaughan.com/2026/05/05/agent-skills-open-standard-portable-skills-codex-cli-cross-agent/); [FourWeekMBA](https://fourweekmba.com/ai-anthropic-donates-agent-skills-after-nearly-280m-installs/)
- **MCP security (mostly secondary sources):**
  - "Tool poisoning", meaning malicious instructions hidden in tool descriptions, was described by Invariant Labs in April 2025.
  - "Rug pulls": a server changes tool definitions after approval through `notifications/tools/list_changed`.
  - The MCP authorization spec defines OAuth 2.1 but leaves it optional (CSA research note, 2026-05).
  - OX Security (April 2026) reported a command-execution issue in the official MCP SDKs, with an estimated ~200k vulnerable instances.
  - Recurring mitigations: treat tool output as untrusted, pin or hash tool definitions, and scope tokens to the MCP server's audience.
  - These come from vendor blogs and a CSA note rather than the spec itself; CVE counts in these sources lack primary citations.
  — [CSA Labs](https://labs.cloudsecurityalliance.org/research/csa-research-note-mcp-security-crisis-20260504/); [mcp.directory](https://mcp.directory/blog/mcp-security-200000-exposed-servers-owasp-mcp-top-10-cves); [kayssel](https://kayssel.substack.com/p/mcp-security-poisoning-the-tools)
- MCP tool annotations should flag open-world or destructive tools. — [Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)

### Inferences (applied to nexus)
- nexus's per-role, read-only skill shelf is the intended use of Skills: role-specific procedures loaded on demand, with metadata-only cost otherwise.
- Two cache points:
  - Keep each role's shelf contents and order fixed, because the metadata is part of the cached start prompt.
  - A triggered skill body enters as a tool result (appended), so it doesn't break the cache.
- Write skill `description`s for triggering ("use when reviewing X…"). Prefer pointers to reference files over long SKILL.md bodies, so that only the needed part is read. This also limits file-read cost.
- MCP isn't needed for nexus today: the specialists' tools are local file reads. If MCP servers are added later, the security guidance applies:
  - Pin server versions.
  - Don't auto-accept `list_changed`.
  - Keep specialists read-only.
  - Treat MCP output as untrusted data, never as instructions.
- The memory notes the user's existing secret rules, which fits "tool output is untrusted" for repo content too. Files read by specialists can contain prompt injection, so the orchestrator should treat specialist reports as data.

### Gaps
- I didn't fetch the official MCP spec changelog. A claimed 2026-07-28 authorization revision is unverified.
- Adoption numbers for Skills are inconsistent across secondary sources.
- I found no measured study comparing skills with always-loaded instructions on quality.

---

## 5. Structured outputs for agent hand-offs

### Takeaway
Claude now supports constrained-decoding JSON outputs and strict tool schemas, which guarantee schema-valid output with no parse retries. The sources recommend explicit output formats for sub-agent returns, and passing references to full artifacts rather than copying them. Typed specialist reports are the natural fit for nexus. There is no direct measured comparison of typed vs prose hand-offs.

### Cited Findings
- `output_config.format` (`json_schema`) uses constrained decoding: valid JSON, required fields and types enforced, no retries for schema violations. `strict: true` on tools guarantees valid tool inputs. Both are available on Sonnet 5.5/5/4.6/4.5 and other current models. — [Claude docs: structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- **Limits:**
  - Not supported: recursive schemas, numeric constraints, string-length constraints, array constraints beyond `minItems` of 0 or 1, and `additionalProperties` other than `false`.
  - The first request with a new schema pays compile latency. Compiled grammars are cached for 24h.
  - Changing the schema invalidates the prompt cache.
  - An extra system prompt is injected on every request.
  — [Claude docs: structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- Anthropic: every sub-agent brief should specify "an output format"; sub-agents should return condensed 1–2k-token summaries and store full work externally behind references. — [Anthropic multi-agent](https://www.anthropic.com/engineering/multi-agent-research-system); [Anthropic context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Deep Agents' summarisation step uses a *structured* summary (intent, artifacts, next steps). — [LangChain](https://www.langchain.com/blog/context-management-for-deepagents)
- Cognition warns that hand-offs lose implicit decisions. Sharing full traces is its fix, which costs tokens. — [Cognition](https://cognition.com/blog/dont-build-multi-agents)
- Anthropic tool guidance favours strict data models for inputs and outputs. — [Anthropic](https://www.anthropic.com/engineering/writing-tools-for-agents)

### Inferences (applied to nexus)
- Replace free-text specialist reports with a typed report, for example:
  - `summary` (at most about 300 words)
  - `findings[]` (claim, evidence `file:line`, confidence)
  - `open_questions[]`
  - `decisions_made[]` (this addresses Cognition's "implicit decisions")
  - `full_report_path`

  The specialist's final step could use strict tool use, or Deep Agents' structured-response option if available. Then the orchestrator's rebuilt message can render compact, deterministic blocks (stable key order, which helps caching), and the graph can enforce budgets or inline detail selectively.
- Keep the orchestrator's own output schema stable across rounds and runs, to avoid grammar recompiles and cache invalidation. Avoid unsupported constraints such as `maxLength`: state those limits in field descriptions instead.

### Gaps
- I found no measured evidence (vendor or independent) comparing typed vs prose hand-offs on downstream quality. The recommendation is inferred from the guidance above.
- I didn't verify whether Deep Agents (current version) exposes a `response_format` or structured final answer for sub-agents.
