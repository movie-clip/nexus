# Architecture of leading coding agents (as of Nov 2026), compared with nexus

Scope: Claude Code / Claude Agent SDK, OpenAI Codex (CLI + cloud), Devin, Cursor, GitHub Copilot coding agent, OpenHands, SWE-agent / mini-SWE-agent, Aider, Amp, Gemini CLI. Research date 2026-11-16. Vendor claims are marked **[vendor]**; third-party or independent evidence is marked **[independent]**. A few items are marked **[observed]**: they come from the Claude Code tool definitions visible to this research agent, which runs inside Claude Code. That is first-hand observation of the harness, but it has no URL.

nexus recap, used in every comparison below: a LangGraph StateGraph orchestrator makes one structured-output Sonnet call per round. That call picks scout | reviewer | engineer | tester | finish and writes a brief. Scout and reviewer are read-only Deep Agents (up to 30 model calls) that see only the brief. The engineer Deep Agent (up to 60 calls) writes to a staging backend, and a human approves one diff per batch. After approval, plain-code verify commands run. The tester runs allow-listed commands from a per-project TOML.

---

## 1. Single loop or multi-agent? How are sub-agents used?

### Takeaway
By late 2026 the leading agents share one pattern. There is a **single main loop that does all the writing**, plus optional **sub-agents that are mostly read-only** and act as context firewalls (search, research, planning, review, second opinion). Parallel *writers* exist only when each one is isolated in its own git worktree or VM (Cursor, Claude Code `isolation: worktree`, Devin manager/child). Cognition, the company most associated with "don't build multi-agents," still says parallel-writer swarms don't work. nexus's split (read-only scout/reviewer, a single engineer writer) matches this consensus. nexus diverges in that its orchestrator is a *separate router LLM call that never acts itself*. In most products the main agent both reasons and acts, and it spawns helpers as tools.

### Cited Findings
- **Claude Code [vendor]:** has built-in subagents. **Explore** is read-only ("Write and Edit denied") and is used for file discovery and code search. **Plan** is read-only and does research during plan mode. **General-purpose** has every tool. "Each subagent runs in its own context window with a custom system prompt, specific tool access, and independent permissions". A non-fork subagent "doesn't see your conversation history" and "returns only its summary, so verbose output such as test logs stays out of your main context." — [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **Claude Code nesting and parallelism [vendor]:** subagents can spawn subagents up to 3 levels deep by default (`CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH`). The default cap is 20 concurrent subagents, with no cap on the total spawned. The docs warn that the results returning to the main context "can consume significant context." — [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **Claude Code writing subagents in isolation [vendor]:** `isolation: worktree` runs a subagent in a temporary git worktree, branched from the default branch, and cleans it up automatically if nothing changed. Bash commands that target the main checkout are blocked. — [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **Explore model choice [vendor]:** with a Claude subscription or Console account, Explore runs on the model the `opus` alias resolves to. Users can override it with `model: haiku` to make exploration cheaper. — [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **Devin / Cognition, June 2025 [vendor opinion]:** Walden Yan's "Don't Build Multi-Agents" sets two principles, "Share context" and "Actions carry implicit decisions." It recommends a single-threaded agent by default, because subagents with partial context make conflicting decisions (the Flappy Bird example). — [Cognition blog (2025-06-12)](https://cognition.ai/blog/dont-build-multi-agents)
- **Devin / Cognition, April 2026 update [vendor]:** "Multi-Agents: What's Actually Working" (2026-04-22) lists four patterns. (a) A **generator–verifier review loop** in which the reviewer works best when "the coding and review agents do not share any context beforehand." Cognition reports it catches about 2 bugs per Devin PR, about 58% of them severe. (b) A **"smart friend"**: a primary model escalates to a larger model, which works only "when both models are strong." With SWE-1.5 as the primary it failed. (c) **Read-only search subagents** such as DeepWiki, which work well. (d) **Manager + child Devins** ("map-reduce-and-manage"), live today. The principle: "writes stay single-threaded while other agents contribute intelligence." What doesn't work: parallel-writer swarms and unstructured agent networks ("mostly a distraction"). Failure modes in the manager pattern: the manager is over-prescriptive, children wrongly assume shared state, and there is no cross-agent communication by default. — [Cognition blog (2026-04-22)](https://cognition.com/blog/multi-agents-working)
- **Counter-view [independent/competitor]:** Cosine argues Cognition's stance is "status quo bias." — [Cosine blog](https://cosine.sh/blog/why-you-should-build-multi-agent-ai)
- **Amp (Sourcegraph) [vendor]:** a main agent plus a **Task** subagent that can edit and run commands, on the same model as its thread. **Oracle** is a reviewer and advisor that "never edits files," with its own model and reasoning effort. The main agent calls it for hard debugging and review, but it isn't forced to, because Oracle is slower and costlier. **Librarian** researches external repos by cloning them to /tmp. **Finder** does workspace search and returns files and line ranges. **Read Thread** summarizes other threads. Oracle, Librarian and Finder are now plugins so users can pick their models. — [Amp docs: Models & subagents](https://ampcode.com/docs/models-and-subagents); Oracle was originally launched on o3 — [Amp news: Oracle](https://ampcode.com/news/oracle)
- **Cursor 2.0 (2025-10-29) [vendor]:** runs up to 8 agents in parallel on one prompt. Each gets an isolated copy of the codebase via **git worktrees or remote machines**. Background Agents were renamed **Cloud Agents**. — [Cursor 2.0 changelog](https://cursor.com/changelog/2-0); [SD Times](https://sdtimes.com/ai/cursor-2-0-enables-eight-agents-to-work-in-parallel-without-interfering-with-each-other)
- **Gemini CLI [vendor]:** ships a built-in **codebase investigator** subagent. The main agent may call it for research, or the user can force it with `@`. — [Gemini CLI docs: Subagents](https://geminicli.com/docs/core/subagents.md); [InfoQ (2026-04)](https://infoq.com/news/2026/04/subagents-gemini-cli)
- **Codex CLI [vendor]:** the agent loop is "the core logic" that coordinates user, model and tools. It "repeats until the model stops requesting tool calls and writes a message for the user". That is a single loop calling the Responses API, with context management as one of its jobs. — [OpenAI: Unrolling the Codex agent loop (2026-01-23)](https://openai.com/index/unrolling-the-codex-agent-loop) (the page returned 403 to the fetcher; this summary is from the search snippet)
- **OpenHands SDK [vendor/academic]:** the Agent is "a stateless reasoning-action loop executor," a single loop with typed Action/Observation tools. Before each LLM call, a **condenser** compresses the history. The SDK is split into four packages (sdk, tools, workspace, agent server). The same agent code runs on a LocalWorkspace or in sandboxed containers. — [OpenHands SDK architecture docs](https://docs.openhands.dev/sdk/arch/overview); [arXiv 2511.03690](https://arxiv.org/pdf/2511.03690v1)
- **Harness lesson [independent]:** an analysis of Terminal-Bench harnesses names isolated sub-agents as "context firewalls" among the harness features that raise scores. — [Daniel Vaughan, Harness performance on Terminal-Bench (2026-04-09)](https://codex.danielvaughan.com/2026/04/09/harness-performance-terminal-bench/)

### Inferences
- **Where nexus matches:** read-only scout and reviewer, a single writer (the engineer), and each sub-agent seeing only a brief. This lines up with Cognition's April 2026 "writes single-threaded, others contribute intelligence" and with Claude Code's Explore and Plan. nexus's reviewer, which sees only the brief and not the engineer's reasoning, matches Cognition's finding that a reviewer works best *without shared context*.
- **Where nexus diverges:**
  1. nexus's orchestrator is a pure router (one structured-output call per round) that never reads code itself. In Claude Code, Codex, Amp and Devin, the main agent acts directly and delegates only when it chooses to. The cost for nexus: the router knows only what the briefs and summaries return, so the Cognition "implicit decisions" risk sits in the brief-writing step.
  2. nexus's sub-agents have fixed roles (scout, reviewer, engineer, tester). Products mostly use helpers the model invokes as tools.
  3. Nobody in the sample uses a fixed, LLM-free tester role. Testing is done by the main agent through shell (see §3).
- Cognition reports manager/child failure modes: an over-prescriptive manager, and children assuming they share state. Both apply directly to nexus's orchestrator→brief design and are worth testing for.

### Gaps
- Codex's sub-agent features in late 2026 (if any) could not be verified because the OpenAI post returned 403. I found no reliable source for whether Codex CLI ships subagents.
- I found no primary source on GitHub Copilot coding agent's internal loop (single vs multi-agent).
- SWE-agent and Aider are single-loop by design. The only Aider "multi" is the two-model architect/editor split (see §2).

---

## 2. Planning: separate plan step/mode, todo lists, or implicit?

### Takeaway
Almost every product now has an explicit **read-only plan mode** that a human leaves by approving the plan (Claude Code, Gemini CLI, Cursor). Several also use a **model-maintained todo list or plan tool** during execution (Claude Code TodoWrite, Codex `update_plan`). Splitting *planner* and *executor* across models is a recurring pattern (Aider architect/editor, Cursor "one model plans, another builds"). nexus has no plan mode and no todo list. Planning is implicit in the orchestrator's per-round brief.

### Cited Findings
- **Gemini CLI [vendor]:** plan mode does analysis, planning and dependency understanding "in a read-only mode," and is enabled by default for all users. It exposes `enter_plan_mode` and `exit_plan_mode` tools, which can be extended with custom policies, and an `ask_user` tool to pause and ask targeted questions. — [Google Developers Blog: Plan mode in Gemini CLI](https://developers.googleblog.com/plan-mode-now-available-in-gemini-cli/); [DevOps.com](https://devops.com/gemini-cli-plan-mode-separates-thinking-from-doing-and-makes-read-only-the-default/)
- **Claude Code [vendor]:** `plan` is one of the permission modes, and a subagent spawned in plan mode "stays in plan mode". The built-in Plan subagent is read-only research for plan mode. — [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **Cursor 2.0 [vendor]:** a plan can be made with one model and built with another, run in the foreground or background, or produced by parallel agents so several plans can be compared. — [Cursor 2.0 changelog](https://cursor.com/changelog/2-0)
- **Aider [vendor]:** in **architect mode**, an architect model describes the solution in plain text and an editor model turns it into correctly formatted edits (`editor-diff` / `editor-whole` formats). — [Aider: Edit formats](https://aider.chat/docs/more/edit-formats.html)
- **Devin [vendor]:** a manager Devin splits the task and spawns children. Cognition notes managers can be "overly prescriptive." — [Cognition (2026-04-22)](https://cognition.com/blog/multi-agents-working)

### Inferences
- nexus's per-round brief works like a rolling, one-step plan. A user in nexus never sees or approves an overall plan before the engineer starts. Every surveyed interactive product offers that checkpoint, a plan approved before any write. nexus's human gate sits later, at the diff.
- A todo list that persists in state (each brief plus a checklist the orchestrator updates) would be the nexus equivalent of TodoWrite or `update_plan`. In LangGraph it would be a field on the graph state.

### Gaps
- I did not re-verify in this session the exact form of Claude Code's TodoWrite tool or Codex's `update_plan` tool (the Codex prompt.md fetch returned 404). From prior knowledge both exist: a model-written checklist with pending, in_progress and completed states. Treat this as unverified.
- I found no independent measurement of how much plan mode or todo lists improve outcomes.

---

## 3. Verification loops: who runs builds/tests, and who decides "done"?

### Takeaway
In every surveyed agent, the **model itself runs builds and tests through a shell tool and reads the output in-loop**. The **model decides it is done** by ending its turn (no more tool calls). An external gate then applies: a human PR review (Copilot, Devin, Codex cloud), CI, or, increasingly, a **separate reviewer agent** (Devin, ForgeCode's mandatory reviewer, Amp Oracle). nexus is unusual twice over: verification runs as plain code *after* human approval, and testing is a separate allow-listed role, not something the engineer does inside its own edit loop.

### Cited Findings
- **Codex CLI [vendor]:** the loop "repeats until the model stops requesting tool calls and writes a message for the user". The model decides when it is done. — [OpenAI (2026-01-23)](https://openai.com/index/unrolling-the-codex-agent-loop) (via search snippet)
- **Anthropic SWE-bench harness [vendor]:** a prompt, two tools (bash, str_replace_editor), and a loop that "continues until the model stops or exceeds its 200k context". The model runs tests through bash. — [Anthropic Engineering: SWE-bench Sonnet (2025-01-06)](https://www.anthropic.com/engineering/swe-bench-sonnet)
- **Devin [vendor]:** a coding agent and a review agent iterate before a human opens the PR, with about 2 bugs caught per PR. — [Cognition (2026-04-22)](https://cognition.com/blog/multi-agents-working)
- **ForgeCode harness [independent analysis]:** runs a "mandatory reviewer step before submitting," which catches silent failures that single-pass harnesses miss. ForgeCode + Opus 4.6 is reported at 81.8% on Terminal-Bench 2.0. — [Vaughan (2026-04-09)](https://codex.danielvaughan.com/2026/04/09/harness-performance-terminal-bench/)
- **GitHub Copilot coding agent [vendor]:** works in a GitHub Actions sandbox and delivers a PR. When finished it requests a review, and the user iterates with PR comments. It cannot mark its PR "Ready for review," approve, or merge. Workflows don't run until a user with write access clicks "Approve and run workflows". So CI is gated behind a human. — [GitHub Docs: About coding agent](https://docs.github.com/en/enterprise-cloud@latest/copilot/concepts/agents/coding-agent/about-coding-agent); [GitHub Docs: Responsible use](https://docs.github.com/en/copilot/responsible-use/agents)
- **SWE-agent [academic]:** the edit command runs a linter. Edits with syntax errors are rejected, the agent sees the error snippet and retries. The paper's ablation found this **edit-with-linting** was the most important interface component. — [SWE-agent paper (arXiv 2405.15793)](https://arxiv.org/pdf/2405.15793.pdf); [hyper.ai summary](https://hyper.ai/en/papers/2405.15793)

### Inferences
- **nexus divergence (significant):** the surveyed agents put a cheap verification signal *inside* the writer's loop (lint on edit, compile or test via shell) *before* a human sees the diff. In nexus the engineer writes to staging, the human approves, and only then does compile run. A human may therefore approve diffs that don't compile. Running the verify commands against the staging overlay before the approval prompt, and feeding failures back to the engineer, would match SWE-agent, Codex and Claude Code.
- **nexus match:** nexus's reviewer role is equivalent to Devin's no-shared-context reviewer and ForgeCode's mandatory reviewer, both of which have reported gains.
- In nexus the router decides "finish". In the products the acting agent decides, backed by an external gate. Either works. What matters is a hard external check (tests or a human) behind the decision.

### Gaps
- I found no primary docs on how Cursor Cloud Agents or Codex cloud run tests (setup scripts and so on) in this session.

---

## 4. Edit safety and human-in-the-loop

### Takeaway
There are two families. **Local interactive agents** (Claude Code, Codex CLI, Gemini CLI, Aider) rely on graded permission modes, OS-level sandboxes, and checkpoints or git for undo. **Cloud and async agents** (Copilot, Devin, Codex cloud, Cursor Cloud Agents) use an isolated VM or container plus a network firewall, and the PR is the human gate. Nobody in the sample stages a whole batch and asks for exactly one diff approval the way nexus does. The closest equivalents are Copilot's PR (one review per task) and Claude Code's per-edit approval in `default` mode. nexus's staging backend plays roughly the role worktrees and PR branches play elsewhere.

### Cited Findings
- **Claude Code permission modes [vendor]:** `default` (manual), `acceptEdits`, `auto`, `dontAsk` (auto-denies anything that would prompt), `bypassPermissions`, `plan`. A parent in bypassPermissions, acceptEdits or auto overrides a subagent's mode. Background subagents' prompts surface in the main session and name the subagent that is asking. — [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **Claude Code checkpoints [vendor]:** a checkpoint is taken automatically before every user prompt that starts a turn, and the last 100 are kept. `/rewind` restores code, conversation, or both. **Limitations:** files changed only by Bash aren't tracked, most subagent edits aren't restored, and external edits aren't tracked. It is "not a replacement for version control." — [Claude Code docs: Checkpointing](https://code.claude.com/docs/en/checkpointing)
- **Cursor and Claude Code [vendor]:** git worktrees isolate parallel writers. — [Cursor 2.0 changelog](https://cursor.com/changelog/2-0); [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **GitHub Copilot coding agent [vendor]:** runs in a sandbox on GitHub Actions with read-only repo access. Internet goes through a firewall that has a recommended allowlist on by default, and blocked requests are reported in the PR. Commits are co-authored with the requester. It can't approve or merge. — [GitHub Docs: Customize the agent firewall](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/coding-agent/customize-the-agent-firewall); [GitHub Docs: About coding agent](https://docs.github.com/en/enterprise-cloud@latest/copilot/concepts/agents/coding-agent/about-coding-agent). A third-party article says pushes are restricted to `copilot/` branches; I could not confirm this in the docs — [ITNEXT](https://itnext.io/github-copilot-coding-agent-the-complete-architecture-behind-agentic-devops-at-enterprise-scale-1f42c1c132aa)
- **Gemini CLI [vendor]:** read-only plan mode is the default posture. — [Google Developers Blog](https://developers.googleblog.com/plan-mode-now-available-in-gemini-cli/)
- **OpenHands [vendor]:** the same agent runs in a LocalWorkspace or in sandboxed containers in production. — [OpenHands SDK docs](https://docs.openhands.dev/sdk/arch/overview)
- **Codex [vendor]:** current docs have separate pages for Sandboxing, Agent approvals & security, Permission profiles, **Auto-review**, Windows sandbox and Cloud environments. That points to an approval system with an automated reviewer option. — [learn.chatgpt.com Codex security index](https://learn.chatgpt.com/docs/security)

### Inferences
- nexus's "one diff approval per batch over a staging backend" sits between Claude Code's per-edit approval (fine-grained, noisy) and Copilot's per-PR review (coarse, async). It is a reasonable middle ground. Its weakness, shared with Copilot's gated CI, is that the human approves before automated checks run (see §3).
- nexus's TOML allow-list for the tester is close in spirit to Claude Code's permission rules and Codex's permission profiles. Unlike them, it is the *only* path to execution: the engineer has no shell. That makes it safer than any local product here, but also less capable in-loop.

### Gaps
- Codex sandbox specifics (from prior knowledge: `read-only` / `workspace-write` / `danger-full-access` sandbox modes, approval policies such as `untrusted` / `on-request` / `never`, macOS Seatbelt and Linux Landlock+seccomp, cloud tasks with network off during the agent phase) could **not be re-verified**. The docs page redirected to an index. Treat this as unverified.
- I found no primary source on Devin's or Cursor Cloud Agents' sandbox or network policy.
- Aider's safety model is git (auto-commits each change so `/undo` works). This is from prior knowledge and not re-verified this session.

---

## 5. Tool design: file, search and edit tools, edit shape, parallel calls

### Takeaway
The dominant edit primitive is **exact string replacement that must match uniquely** (Anthropic str_replace_editor, Claude Code Edit, OpenHands, SWE-agent-style editors). Alternatives are Codex's **apply_patch** (a custom patch format), Aider's **search/replace blocks**, and whole-file writes for new files. Anthropic and SWE-agent both report that careful tool interface design, in their phrase the "agent-computer interface", moves scores a lot. Read-only search tools (grep, glob, read with line ranges) are universal, and exploration is commonly pushed into subagents.

### Cited Findings
- **Anthropic [vendor]:** the str_replace_editor tool has `view`, `create`, `str_replace`, `insert`, `undo_edit`. Anthropic tried several edit strategies and found string replacement "the most reliable". An edit applies only if `old_str` matches exactly once; otherwise the model gets an error and retries. Requiring absolute paths fixed breakage after `cd`. "Much more attention should go into designing tool interfaces for models." With an unchanged scaffold, the result was 49% SWE-bench Verified for Claude 3.5 Sonnet (new) vs 33% for the old version. — [Anthropic Engineering (2025-01-06)](https://www.anthropic.com/engineering/swe-bench-sonnet)
- **Claude Code [observed]:** today's Edit tool takes `file_path`, `old_string`, `new_string`, `replace_all`. `old_string` must be unique, and the file must have been Read in the conversation first. There are separate Read (line offset/limit), Write (whole file, which requires a prior Read when overwriting), Glob, and Grep (ripgrep) tools, and the model may issue multiple independent tool calls in one turn.
- **Aider [vendor]:** edit formats are `whole`, `diff` (search/replace blocks in the style of merge-conflict markers), `diff-fenced` (path inside the fence, for Gemini), `udiff` (simplified unified diff, used with GPT-4 Turbo to reduce "lazy" placeholder comments), and `editor-diff`/`editor-whole` for architect mode. — [Aider: Edit formats](https://aider.chat/docs/more/edit-formats.html)
- **SWE-agent [academic]:** the custom ACI (file viewer, search, linted edit) scored 18.0% on SWE-bench Lite vs 11.0% for a shell-only agent with GPT-4 Turbo (+64% relative). Edit-with-linting was the most critical component. — [SWE-agent paper](https://arxiv.org/pdf/2405.15793.pdf); [hyper.ai summary](https://hyper.ai/en/papers/2405.15793)
- **mini-SWE-agent / Bash Only [independent benchmark]:** the swebench.com "Bash Only" leaderboard evaluates models with mini-SWE-agent, which has "no tools, no special scaffold, just a simple ReAct agent loop." With strong 2025–26 models, a minimal bash loop is a competitive baseline. — [SWE-bench Bash Only](https://www.swebench.com/bash-only.html)
- **ForgeCode [independent analysis]:** reorders JSON schema fields, flattens nested schemas, and adds truncation reminders on partial file reads to cut tool-call errors. — [Vaughan (2026-04-09)](https://codex.danielvaughan.com/2026/04/09/harness-performance-terminal-bench/)
- **Amp [vendor]:** search is a separate Finder subagent that returns files and line ranges. External-repo research is the Librarian. — [Amp docs](https://ampcode.com/docs/models-and-subagents)
- **Gemini CLI [secondary]:** edits with `replace` and `write_file`. — [Verdent guide](https://www.verdent.ai/zh-CN/guides/gemini-cli-v038-worktree-plan-mode) (not confirmed against official docs)
- **OpenHands [vendor]:** typed Action/Observation tool pattern. — [OpenHands SDK docs](https://docs.openhands.dev/sdk/arch/overview)

### Inferences
- LangChain Deep Agents' filesystem tools (ls, read_file, write_file, edit_file with old/new string) follow the same str_replace pattern. So nexus already uses the dominant edit shape. Worth checking: whether nexus's staging backend enforces "must match exactly once" and "read before write," and whether it returns a lint or compile error *at edit time* (the SWE-agent finding).
- The weaker the model, the more the interface design matters (SWE-agent 2024). With frontier models a bare bash loop is competitive (mini-SWE-agent). nexus runs on Sonnet, so its tool shape is less of a lever than its verification loop and context flow.

### Gaps
- I could not fetch Codex's apply_patch grammar or confirm its parallel-tool-call behavior this session (the prompt.md URL returned 404).
- I found no primary data on which edit format wins for 2026 models. Aider's own leaderboards would have it but weren't fetched.

---

## 6. What do benchmarks and vendor write-ups say matters most: model, harness or scaffolding?

### Takeaway
The harness matters a lot, and by 2026 the measured effect is large. On Terminal-Bench 2.0 the **same model swings about 17–24 points across harnesses**. Community tweaks to one open harness added about 11.5 points with no model change. Anthropic's 2025 SWE-bench work shows that holding the scaffold fixed and upgrading the model also moves scores a lot. Benchmarks are saturating (Vals stopped running TB 2.0; TB 2.1 shipped 2026-05-06), and leaderboard numbers conflict between sites, so treat individual figures with caution. Benchmarks don't measure the HITL, hooks, memory or IDE features that real products compete on.

### Cited Findings
- **Terminal-Bench 2.0 [independent, secondary aggregation]:** Opus 4.6 scored 58.0% in the Claude Code harness (rank #33), 74.7% in Terminus-KIRA, 76.4% in Meta-Harness and 81.8% in ForgeCode. Terminus 2 + Opus 4.6 went from 62.9% to 74.4% after community harness changes. Codex CLI + GPT-5.3-Codex scored 77.3%. The benchmark has 89 tasks, more than 32k trials, and at least 5 runs per pair. Harness features credited: prompt and schema shaping, environment bootstrapping (snapshot of dirs, languages and package managers before the loop, saving 2–5 turns), sub-agent context firewalls, and a mandatory verification pass. Meta-Harness's gains are larger on weaker models. The source warns about "benchmaxxing" and notes Terminal-Bench doesn't measure hooks, MCP, memory or IDE features. — [Vaughan (2026-04-09)](https://codex.danielvaughan.com/2026/04/09/harness-performance-terminal-bench/); see also [qepo17 TIL "same model, 24-point gap" (2026-04-02)](https://qepo17.pages.dev/til/2026-04-02-terminal-bench-harness-gap)
- **Leaderboard snapshots conflict [independent]:** Vals AI (archived 2026-06-04) has GPT 5.5 (Terminus 2) at 73.20%, Claude Opus 4.8 (Terminus 2) at 70.04% and Opus 4.7 at 68.54%, and says the benchmark "has saturated." BenchLM (2026-10-29) has GPT-5.5 at 82%, GPT-5.3 Codex at 77.3% and GPT-5.4 at 75.1%, with many entries not naming the harness. OpenAI used a specialized harness for its reported GPT-5.4 score. — [Vals AI](https://www.vals.ai/benchmarks/terminal-bench-2); [BenchLM](https://benchlm.ai/benchmarks/terminalBench2); [tbench.ai paper, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/444a3737adaee10d86ad2ef5f74468e6-Abstract-Conference.html)
- **Model effect with the scaffold fixed [vendor]:** the same two-tool scaffold scored 22% (Claude 3 Opus), 33% (old 3.5 Sonnet) and 49% (new 3.5 Sonnet) on SWE-bench Verified. — [Anthropic (2025-01-06)](https://www.anthropic.com/engineering/swe-bench-sonnet)
- **Interface effect with the model fixed [academic]:** SWE-agent's ACI vs shell-only was 18.0% vs 11.0% (GPT-4 Turbo, SWE-bench Lite). — [SWE-agent paper](https://arxiv.org/pdf/2405.15793.pdf)
- **Multi-agent effect [vendor]:** Devin's no-shared-context reviewer catches about 2 bugs per PR (58% severe). The "smart friend" pattern fails with a weak primary. — [Cognition (2026-04-22)](https://cognition.com/blog/multi-agents-working)
- **Context management [vendor]:** OpenHands' condenser is reported to cut cost up to 2× without performance loss. That figure comes from a secondary summary of the paper. — [Bhakthan Substack summary](https://bhakthan.substack.com/p/the-openhands-software-agent-sdk); [arXiv 2511.03690](https://arxiv.org/pdf/2511.03690v1)

### Inferences
- Taken together, the evidence ranks the levers roughly: (1) model capability, (2) an in-loop verification signal (lint, compile, tests, a reviewer pass), (3) context hygiene (subagent firewalls, compaction, environment bootstrap), (4) tool schema polish. For nexus the cheapest high-value changes suggested by the evidence:
  - **(a)** Run verify commands on staged changes *before* the human diff prompt, and loop failures back to the engineer.
  - **(b)** Pass an environment or repo snapshot (languages, build tool, test command from the TOML) into every brief, so scout and engineer don't spend turns rediscovering it. That saves the 2–5 turns Meta-Harness reports.
  - **(c)** Keep the reviewer context-free (already the case).
- Claude Code scoring *low* on TB 2.0 (58%) while specialized harnesses score higher with the same model shows that a general interactive product isn't tuned for benchmarks. nexus shouldn't take benchmark harnesses as its design target either, because its value comes from HITL and safety.

### Gaps
- I did not fetch the official tbench.ai or swebench.com leaderboards directly. The figures above come from aggregators and blogs, and they conflict.
- I found no vendor-independent controlled study of plan modes, todo lists, or human-approval granularity.
- I found no reliable public data on Devin's, Cursor's or Copilot's own SWE-bench harness internals for 2026.
