# nexus audit and target architecture

> **Status (2026-12-18).** A report as of 2026-11-20; read the rest as written
> then. What changed since:
>
> - **Defects 1 to 5 (§2) are fixed**, all on 2026-11-20: apply is all or
>   nothing (`035c751`), a file that isn't UTF-8 is a tool error (`22e932d`),
>   batch files run with safe arguments (`13fa57b`), prices match the pricing
>   page (`6c151a1`), a rejected batch is staged again (`f1990e8`). The stop
>   reason of a specialist's last reply is now checked too (`b06ecba`);
>   `max_tokens` is still 16,000 and the orchestrator's reply is not checked.
> - **Still open from "Smaller points":** the orchestrator's prompt is not
>   cached; Deep Agents is still 0.7.22 (PyPI has 0.7.53); impact's nested
>   instructions don't load.
> - **§3 to §6 are undecided**: project-owned config, git workspaces, verify
>   before approval, the `run_check` tool, evals, the `plan` pipeline. None is
>   built.
> - Counts in the text are from that day (272 tests; now 341).
> - A later review (2026-12-18) found further defects; they are listed in
>   `DONE.md` under "Open defects".

Written 2026-11-20. Nothing was built or changed. It has three parts: how nexus works today, what is wrong or missing, and how it should work. The earlier report (`Agent architecture best practices 2026.md`, 2026-11-16) surveyed the field; this one audits the code and turns both into one target design. How a run works step by step is already in `research/request-lifecycle.md` and is still accurate.

**Verdict.** The engine is solid: 272 tests pass, coverage is 99.7%, and the safety rules hold. The design has one structural weakness and one scope gap. The weakness: **the engineer writes code it can never run, and nobody checks the change until after you approved it**. Every source I read names the build-verify loop as the largest quality lever. The scope gap: nexus is generic in name but **.NET-shaped in practice**, and its project settings live in nexus, not in the project. There are also five concrete defects, three of them confirmed by running the code.

## 1. How nexus works today

A request enters `__main__.py`, which validates the inputs and starts the `team` graph with a SQLite checkpointer (`run.py`). The graph is a loop around one **orchestrator**: a single structured-output call with no file access, which reads the request and every report so far and picks one step.

| Step | What it is | What it can do |
|---|---|---|
| scout, reviewer | Deep Agent, fresh for each dispatch, sees only its brief | list, read, glob, grep inside the project; up to 30 model calls |
| engineer | Deep Agent on `StagedBackend` | edits go to a temporary folder; up to 60 calls; no shell |
| approve, apply | plain code | pause with one diff; write the batch on approve |
| verify | plain code | run the project's `verify` commands after an approved batch |
| tester | plain code | run one allow-listed command from `projects/<name>.toml` |

Limits are 6 rounds and $2 for each request. A finished run takes follow-up messages on the same thread. Cost is priced per model call (`models.py`); traces go to a local Langfuse (`tracing.py`).

## 2. Defects to fix first

These are bugs or stale facts, independent of any design choice.

| # | Defect | Evidence | Effect |
|---|---|---|---|
| 1 | **Apply is not all-or-nothing.** `apply_changes` writes each file as it goes and skips the ones that changed on disk. | Ran it: a two-file batch with one conflict returned `(['/one.txt'], ['/two.txt'])` and wrote the first file. | The project is left with half a batch, and `verify` then compiles that half. |
| 2 | **A file that is not UTF-8 raises inside the engineer's tools.** `_read_raw` opens every file as UTF-8. | Ran it: `edit` and `write` on a cp1251 file and on a PNG both raise `UnicodeDecodeError` from `StagedBackend`. | The error is not turned into a tool error. I did not test how the agent loop handles the exception; if it propagates, the engineer step fails and its spend is lost. |
| 3 | **`npm`, `npx`, `pnpm` and `yarn` are refused on Windows.** `_program` rejects `.bat`/`.cmd`, and on this PC `shutil.which("npm")` is `npm.CMD`. | Ran it. | No web project can list `npm test` or `npm run build` without a workaround (`node` plus the script path, or a PowerShell wrapper). |
| 4 | **Prices are stale.** Sonnet 5.5 cache reads are $0.10 per million tokens, not $0.20. Fable 5.2 and Mythos 5.2 are missing and match the Fable 5 row by prefix ($10/$50, cache read $1.00) instead of $8/$40/$0.20. | Current price table in the Claude API reference (cached 2026-11-03). | Cost is overstated, never understated, so the budget stops runs early. Cache reads are most of a specialist's input. |
| 5 | **A rejected batch is thrown away.** The staging folder is deleted when the engineer node ends, and state keeps the batch only until `apply`. | `team.py:552-569`, `605`. | After a reject the next engineer starts from the untouched project and a new brief. It never sees its earlier diff, so every rejection pays for the whole change again. |

Smaller points:

- **`max_tokens` is 16,000 and nothing checks the stop reason.** Thinking counts toward that limit, so a large `write_file` can be cut off, and `run_agent` passes on whatever text the last message has, even an empty one.
- **The orchestrator's prompt is not cached.** Its message puts rounds left and budget before the reports, so the prefix changes every round. This is minor today (the orchestrator was $0.35 of a $2.69 run).
- **Deep Agents is 19 releases behind.** 0.7.22 is installed; PyPI has 0.7.41. The installed version has harness profiles for Sonnet 4.6, Opus 4.7 and Haiku 4.5, and none for Sonnet 5.5.
- **impact's nested instructions never load.** nexus loads `/AGENTS.md` and `/CLAUDE.md`. impact's root `CLAUDE.md` is only two Claude Code `@` imports, which Deep Agents does not follow, so `Impact/CLAUDE.md` is never read. That is lucky today, because that file tells agents to route work into the `.agentic` network.

## 3. Structural gaps

**The engineer cannot check its own work.** It has no shell and no command tool, and `verify` runs only after you approve. So you approve diffs that may not compile, and a failure leaves the broken change in the project with no undo. The sources agree on this point more than any other:

- Claude Code's best-practices page puts "give it a check to run" in its first line.
- Anthropic's migration notes for Sonnet 5.5 supply a prompt line that requires "a real check that exercises the change before reporting it done".
- LangChain raised Deep Agents from 52.8 to 66.5 on Terminal Bench 2.0 with harness changes alone, and names self-verification first: agents "don't have a natural tendency to enter this build-verify loop".
- Simon Willison: a clear goal plus tools that can iterate toward it is what makes an agent effective.

**The change is judged from the engineer's own summary.** The orchestrator never sees the diff, and the reviewer runs only after the change is applied. Anthropic's Fable 5.2 notes say the closing summary "often left out small changes, so review the diff, not only the summary". Anthropic's harness post found that a separate, skeptical evaluator works better than self-critique.

**Context is lost at each handoff.** The scout's findings reach the engineer only as the orchestrator's rewrite. The engineer forgets everything between dispatches (defect 5). The orchestrator re-reads every report in full each round.

**There is no git, so there is no undo and no record.** Batches are written straight into the working tree. Anthropic's long-running harness has the agent commit after every unit of work, to revert bad changes and to give the next session the history.

**nexus handles small tasks only.** Six rounds and $2 fit a bug fix. "Build impact" is many sessions of work, and nexus has no layer for that: no spec, no feature list, no progress notes. Anthropic's pattern is a feature list file where each item starts as failing, one feature per session, and a progress file plus git log read at the start of each session.

**There are no evals.** This is unchanged from the earlier report and still blocks every tuning decision.

## 4. What "works with anything" needs

| Gap | Today | Needed |
|---|---|---|
| Where project settings live | `projects/<name>.toml` inside nexus, matched by absolute path | In the project: `.nexus/project.toml` for commands and policy, `AGENTS.md` for knowledge, optional `.nexus/skills/` |
| Test results | NUnit XML only | JUnit XML too (pytest, Jest, Vitest, Go, Playwright all write it) |
| Error lines | one MSBuild-style pattern (`error CS0103:`) | an optional pattern for each command, with the current one as default |
| Package-manager shims | refused (defect 3) | allowed through a safe route |
| Web pages | no way to look at a page | later: a browser check; Anthropic's harnesses caught bugs "not visible from code or unit tests" this way |
| Current docs | agents can't read the web | optional web search for the scout; web libraries change faster than model knowledge |
| Unity | closed-Editor batch mode only | the open-Editor route (still unverified), `.meta` files, and `.csproj` files that are stale after a new file |

Moving the settings into the project reverses a decision from 2026-10-07, and that decision had a security reason: a config that lists runnable commands is authority, and the engineer could edit it. Two rules keep it safe. The engineer may not write under `.nexus/`, the same as `.git`. And nexus remembers a hash of each config you approved and asks again when it changes, the way `direnv allow` works.

## 5. How it should work

LangGraph stays as the outer workflow, runs stay manual, and approval stays per batch. Three things change: the engineer works in a workspace it can check, the checks run before you are asked, and git records the result.

```
request
  -> plan (only for a large request; you approve the plan)
  -> engineer loop: read, edit, run allowed checks, fix, repeat
       helpers: scout for wide searches (read-only, returns a short report)
  -> verify (plain code: the project's verify commands on the engineer's result)
  -> reviewer (fresh context: the request and the real diff)
  -> you: one diff, with "compiles: yes, tests: 12 passed, review: 1 note"
  -> approve: commit    |    reject with a note: back to the same engineer, same context
  -> answer
```

**Workspace, set per project.** The engineer needs real files to build.

- `worktree`: a git worktree on a `nexus/<thread>` branch. Your checkout is untouched until you approve. This suits web services.
- `in-place`: the project's own folder on a `nexus/<thread>` branch, with a clean tree required at the start, and reject resets it. This suits Unity, where a fresh worktree has no `Library/` and no generated `.csproj` files.
- `staged`: today's overlay, kept for folders without git.

The first two replace most of `staging.py`: the "grep shows the old project" rule, the line-ending repair, the conflict check and defect 1 all go away, because git does that work. `in-place` breaks the current promise that nothing is written before approval, so that is your decision to make.

**Checks as a tool, not a shell.** Give the engineer one new tool, `run_check(name, args)`, that runs commands from the project config marked `approval = "auto"`. It reuses `commands.py` unchanged. This follows Anthropic's rule to promote an action to a dedicated tool when the harness must gate it, and it keeps your decision not to alter Deep Agents' own tools. Unity tests stay on request only.

**One writer that keeps its context.** Run the engineer as a sub-graph with its own checkpoint, so a rejection or a failed verify continues the same conversation. Whether the orchestrator stays in front of it for change requests is a question for the evals: Anthropic's harness work removed parts one at a time and measured each. For questions and plans the current router is fine.

**Long work.** A `plan` pipeline writes a spec and a feature list into the project (`.nexus/plan/`). Each later run takes one item, and ends with a commit and a line in a progress file.

## 6. Order of work

| # | Step | Why this position |
|---|---|---|
| 1 | Fix defects 1-4 and check stop reasons | Small, independent, and each has a failing test to write first |
| 2 | Project-owned config with the trust hash, JUnit results, a per-command error pattern | Unblocks the first web project |
| 3 | Git workspace modes, verify before approval, real diff to the reviewer, commit on approve | The largest quality gain; removes defect 5's cause |
| 4 | `run_check` tool and an engineer that resumes | Closes the build-verify loop |
| 5 | Eval set: about 10 impact tasks and 10 from one web project, each with a plain-code check | Needed before step 6; from step 3 on, each task can start from a clean commit |
| 6 | Measure: router against engineer-led, effort per role, model per role | Decide on cost per solved task |
| 7 | `plan` pipeline with a feature list and progress notes | Needed for building impact, not for single fixes |
| 8 | Web search for the scout, a browser check for web pages, the Unity open-Editor route | Each is useful and none blocks the others |

## Sources

Read this session:

- [Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps), Anthropic, 2026-03-24
- [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), Anthropic, 2025-11-26
- [Best practices for Claude Code](https://code.claude.com/docs/en/best-practices), Anthropic
- Claude API reference bundled with Claude Code (cached 2026-11-03): model prices, agent design, and the migration notes for Sonnet 5.5, Fable 5.1 and Fable 5.2
- [Deep Agents sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes), LangChain

Search summaries only; the pages themselves were not read:

- [Improving Deep Agents with harness engineering](https://blog.langchain.com/improving-deep-agents-with-harness-engineering), LangChain
- [Designing agentic loops](https://simonwillison.net/2025/Sep/30/designing-agentic-loops), Simon Willison, 2025-09-30
- [Harness engineering](https://openai.com/index/harness-engineering/), OpenAI, 2026-02-11 (the page returned 403)

The Cognition, Chroma, SWE-agent and evals sources are in the 2026-11-16 report and its notes.
