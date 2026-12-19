# Definition of done

Agreed before building (see `research/archive/langgraph-standalone-app.md` §6).
The criteria are what nexus promises. Each promise is proven by a test, not
by a demo; a live run backs it where a test can't reach the real API.

## Engine promises

| Promise | Proven by | Slice |
|---|---|---|
| Conditional routing goes where the state says | routing tests on the `smoke` pipeline | 1 |
| Retries are capped per node in state, and a run that hits the cap ends with the error recorded | `stuck` scenario test, per-node retry test | 1 |
| Bad inputs (unknown key, wrong type, engine field) are refused before the run starts | input validation tests | 1 |
| Unattended runs log progress per node, key names only | progress log test | 1 |
| Pipelines follow LangGraph's application structure: every graph in `langgraph.json` loads in `nexus.run` and in `langgraph dev` | loading test; manual `langgraph dev` check (last on 2026-12-18 with `langgraph-cli` 0.5.2: all three pipelines listed, `smoke` ran) | 2 |
| A node that raises a transient error is retried with backoff, one log line per retry; programming errors are not retried | failure drills via the smoke pipeline's `fail_*` inputs | 2 |
| A failed run returns `status=failed`, the failed node and the error as JSON, keeps the work finished before the failure, logs the traceback once, and exits 3 | failure-report tests, subprocess test | 2 |
| `python -m nexus "<request>" --project P` answers about P, with cost in US dollars | ask pipeline test (scripted model); first live run | A |
| `nexus.resume --thread <id> --show` prints where a saved run stands, again: its answer, the diff or command it is waiting on, or the step it stopped at and why (a run that was cut off included). It runs nothing and writes nothing | show tests (same output as the run printed; no model call, no new checkpoint; the decision still works after) | 2026-12-18 |
| Output is UTF-8 on stdout and stderr, also when piped or redirected, so no character in an answer, a diff or an error message can fail the print | piped-output tests for `nexus`, `nexus.resume` and `nexus.run` (a cp1252 stream that rejects `→`) | 2026-12-18 |
| The ask agent cannot change the project: no write tools, writes denied, traversal blocked, `.env` unreadable, no shell | agent permission tests (exact error per case) | A |
| A path is judged by the real file it means, for every agent: no spelling Windows accepts (`.env::$DATA`, `.env ` with a space at the end, the short name `ENV~1`, another case) opens `.env`, and a path that leaves the project (a drive path like `/C:/…`, a junction or link) is a tool error, not a failed run | path rule tests (`tests/test_project_fs.py`); read-only agent tests under every name; link tests | 2026-12-18 |
| Cost counts every model call, including subagents and cache reads and writes; unknown models are never counted as free, and a new model is never priced as an older one with a similar name; the price table matches Anthropic's pricing page (read 2026-11-20) | cost tests; per-model price tests | A, 2026-11-20 |
| Cache writes are priced by how long they are kept: 1.25x input for 5 minutes, 2x for an hour, and never twice. Checked against the usage `langchain-anthropic` 1.9.1 builds, and against live responses on 2026-12-19 (run `cache-check-20261219`: the writes arrived as 5-minute writes and each call's logged cost equals the price worked out by hand from its token counts) | cache-write price tests (`test_cache_writes_are_priced_by_how_long_they_are_kept`) | 2026-12-18 |
| The orchestrator routes each round to scout, reviewer or finish, from structured output (no forced tool use) | team routing tests (scripted orchestrator) | B |
| The orchestrator's message is laid out for prompt caching: everything a round sent up to its one cache mark starts the next round's message unchanged, the mark is on the last report (5-minute lifetime, the explicit kind), the rounds and budget left come after it, and a forced finish carries no mark. The text the orchestrator reads is the same as before, with the limits moved after the reports | caching tests (`tests/test_team_caching.py`), one over nexus's real client on a fake connection; real run `cache-check-20261219`: round 1 wrote 2,898 tokens to the cache, round 2 read those 2,898 and wrote only the new report (1,764), with 53 uncached | 2026-12-19 |
| Specialists see only their brief; the orchestrator sees every brief and report | context isolation tests | B |
| The round cap holds: with no rounds left, only "finish" is offered (verified against the live API) | round-cap tests; live schema call | B |
| On the same question the team matches the single agent's answer quality at lower cost (live: $0.22 vs $0.34, both correct) | live comparison, 2026-10-07 | B |
| A failed run resumes from the failed step; finished steps are not run again | resume test counting node calls | C |
| Each request, of a team run or an `ask` run, records the commit its project was at when it began, whether git also reported uncommitted changes, and nexus's own commit; it is read once (answering an approval later doesn't replace it), kept per request across follow-ups, printed with the run's status, and never a reason to refuse a run | revision tests (clean, changed, untracked, no commit yet, not a repository, no git; a commit made while a run waits; a follow-up after an applied batch; the `ask` pipeline) | 2026-12-18, `ask` 2026-12-19 |
| A specialist that failed partway starts over when the run is resumed: it sees its brief and none of its earlier steps, the engineer's report and batch come from that one attempt, and a saved run holds no steps from inside an agent | specialist resume tests (engineer, scout, reviewer; scripted model that fails on its second call) | 2026-12-18 |
| `run` refuses a thread id that already exists; only `resume` continues one | existing-thread test | C |
| The engineer's edits are staged, never written directly; the run pauses with one diff for the whole batch | engineer flow tests; live run on impact (project untouched while paused) | C |
| Approve applies the batch from a new process; reject writes nothing and passes the note on | approve/reject tests over a fresh SQLite connection; live reject | C |
| A rejected batch is kept: the next engineer dispatch starts with it staged again (only files the project still matches) and sees the user's note; an applied batch is not kept | rejected-batch tests at the backend and through the pipeline | C, 2026-11-20 |
| An approved batch that wasn't applied, because a file changed on disk after staging, is kept the same way: the next engineer dispatch starts with its other files staged again, is told the user approved them and which files to redo as they are now, and the orchestrator is told the batch is kept; it too ends with its request | unapplied-batch tests through the pipeline (`tests/test_team_engineer.py`); `test_an_approved_batch_that_was_not_applied_ends_with_its_request_too` | 2026-12-19 |
| A rejected batch ends with its request: a follow-up request that sends the engineer starts from the project as it is, without the rejected change (the user's decision, 2026-12-18) | follow-up test (`test_a_rejected_batch_ends_with_its_request`) | 2026-12-18 |
| A batch is applied whole or not at all: if a file changed on disk while waiting, nothing is written and nothing is verified; if a write fails partway, the files already written are put back | all-or-nothing, failed-write and not-verified tests | C, 2026-11-20 |
| Line endings are kept line by line, and the diff warns about ending changes it can't show | mixed-ending tests incl. a replay of a real impact file; live re-stage | C |
| A file that isn't UTF-8 text (another encoding, binary) can't be changed: the engineer gets a tool error and the run goes on; a byte order mark is kept | not-UTF-8 tests at the backend and through the pipeline; BOM test | C, 2026-11-20 |
| The engineer cannot write `.git` or `.env`, read `.env`, escape the project, or run commands | engineer limit tests (exact errors) | C |
| The engineer's limits hold under any spelling and at any depth: no `.env` file and no `.git` folder (a nested repository's too) can be staged or applied, a drive path writes nothing, and `apply` checks every path again before it writes | staging tests under every name; drive-path test through the engineer; apply refusal tests | 2026-12-18 |
| A file has one entry in the batch however the engineer spells its name, so a second edit under another case keeps the first | two-spellings test | 2026-12-18 |
| The tester runs only commands listed in the project's config; values that don't fully match their pattern, unknown commands and params and missing programs are refused before anything is shown or run | command config and prepare tests; pipeline refusal tests | D |
| A batch file (`npm`, `npx`) runs only with arguments Windows can't re-parse as a shell line: letters, digits and `_ @ . , : / \ = + -`; any other argument, from the config or a model, is refused | batch-file tests (a real `.cmd` run; 11 refused characters); live `npm --version`, 2026-11-20 | D, 2026-11-20 |
| An "ask" command pauses with the exact command line and runs only on approve; "auto" runs at once; a rejection runs nothing and doesn't use a round | approval flow tests over a fresh SQLite connection | D |
| A command can't outlive its time limit (the whole process tree is killed), never sees nexus's secrets, and reports the files it changed | timeout test with a grandchild process; env test; git check test | D |
| A command runs outside nexus's own virtual environment: its programs are looked up, and it runs, with that environment's folders off `PATH` and without `VIRTUAL_ENV`, so `python` in a command is the project's interpreter and not nexus's. Another environment, one the user activated, is left as it is | own-environment tests (`tests/test_commands.py`); checked through `uv run` on 2026-12-19: `python` and `py` both gave the system Python 3.12 | 2026-12-19 |
| Ctrl+C stops a run while a command is running: it gets through within a fraction of a second, and the command's whole process tree is killed, not left running | interrupt test with a grandchild process | 2026-12-18 |
| The tester's report has the result, unique compiler errors, failed tests from NUnit XML, changed files and the output tail; the full log is kept | summary tests; live compile of impact | D |
| Unless both Langfuse keys and `LANGFUSE_BASE_URL` are set nothing is traced (so traces never fall back to Langfuse's cloud); with them, a run and every step inside it (orchestrator, specialists, model and tool calls) is one trace, and a run and its resumes share a session | tracing tests with an in-memory exporter; first live trace, 2026-10-07 | E |
| nexus's secrets (its `.env` keys and tokens, any `ANTHROPIC_*`) are masked before a span leaves the process | masking test with a secret in a tool result; live trace searched for every secret | E |
| A Langfuse that is down or unreachable never fails or stalls a run | unreachable-endpoint test | E |
| `LANGFUSE_TRACING_ENABLED=false`, the Langfuse SDK's own switch, turns tracing off whatever `.env` holds; the tests set it, so nothing they start, a real nexus process included, writes to the user's Langfuse (emptied settings alone didn't reach a child process on Windows: two `proc-fail` test traces landed there on 2026-12-19) | switch test; child-process test (failed before the fix); full check run with Langfuse up on 2026-12-19, no new trace | 2026-12-19 |
| Deep Agents' own files (oversized messages and tool results, saved history) never reach the project or the engineer's batch: they are kept in memory, where the agent can still read them | offload tests with a 210k-character brief (failed before the fix) | pre-F |
| A malformed approval answer asks the question again; it never fails the run or gets replayed | malformed-answer tests for batches and commands | pre-F |
| Each specialist has a model-call limit (set per role in code): the last call may not use tools and is told to write its report, a model that ignores that is stopped anyway, and the report says it was cut short | step-limit tests; live `tool_choice: none` call after tool use, 2026-10-07 | pre-F |
| A specialist's report says so when its last reply was cut off at the output limit, declined (with the category), or empty | early-ending tests | 2026-11-20 |
| A reply the model declined doesn't stop a specialist's step: it becomes the report (with what the model wrote before it), the calls made are paid for, the run goes on and the orchestrator is told; an engineer declined partway still offers what it staged. A decline in the orchestrator's own call stops the run at that step, naming the category | refusal tests: nexus's real Claude client over a fake HTTP connection, replying with the refusal from Anthropic's docs | 2026-12-18 |
| Every prompt that asks for `path:line` citations (scout, reviewer, `ask`) tells the agent to take line numbers from `grep` in "content" mode, because `read_file` shows text without them | citation tests; one real run on impact (thread `smoke-20261218-b`): all 17 cited lines exact, where the same question had four lines 1 to 3 off before | 2026-12-18 |
| No agent can start Deep Agents' sub-agents (`task`), whose calls no limit would count. The tool does not exist in the agent: the default sub-agent is switched off on the harness profile, the way the Deep Agents docs give (the user's decision, 2026-12-19), in place of nexus's own `HideTools` middleware. A profile belongs to a model provider (`MODEL_PROVIDERS`), so every agent's tools are checked when it is built, and one that isn't exactly as expected is not run | `tests/test_agent_tools.py`: `task` called anyway, per role; a model from an unlisted provider; nexus's real model class; tools that can't be read | 2026-12-19 |
| Each request has a budget (`--budget`): the orchestrator sees spent and left, and once it is spent only "finish" is offered | budget tests; CLI flag test | pre-F |
| Every model call is priced and logged as it ends (`model call 7 (scout): $0.03, run so far $0.41`); a failed run shows what the attempt spent, and an interrupted one logs it | cost meter tests | pre-F |
| What an unfinished step spent is added to the saved run when the attempt ends, by an error or by Ctrl+C: the run's cost and the request's budget count it, and a step that keeps failing ends with only "finish" offered. The step is still the next one, `--show` still gives its error, and if the cost can't be saved that is logged and the failure reported as before. A run killed outright loses its unfinished step's cost | failed-cost tests (`tests/test_failed_cost.py`): each specialist, the orchestrator after `begin`, after a specialist and after an approval, the `ask` pipeline, two failures in a row, Ctrl+C | 2026-12-19 |
| An incomplete orchestrator decision (a step without its brief, command or answer) goes back to the model with the problem named, up to twice, before the round fails | decision-fix tests | pre-F |
| A test command that exits 0 but wrote no results file, an unreadable one, or one with 0 tests run is reported FAILED, not succeeded | results-file tests (`test_exit_0_without_test_results_is_a_failure`) | F |
| A test command that exits 0 while its results file lists failed tests (by count, by case, or as the run's own result) is reported FAILED, and a verify chain stops there | results-file tests (`test_exit_0_with_failed_tests_is_a_failure`) | 2026-12-18 |
| A finished run takes a follow-up on its thread (`nexus.resume --message`): the team sees the earlier requests, answers and reports; a new run can't start with one, and a waiting or failed run refuses one | follow-up tests; CLI follow-up test | post-F |
| Each request, a follow-up included, gets its own rounds and budget; the printed cost shows the whole run and this request | `test_each_follow_up_gets_its_own_rounds_and_budget`; CLI cost test | post-F |
| After an approved batch the project's `verify` commands run in order without asking, stop at the first failure, and use no rounds; a verify command must run without values from a model | verify tests; config tests | post-F |
| Each specialist carries only its role's skills, read-only and never part of a batch, and its prompt names only those | skills tests; paid A/B on impact, 2026-10-09 | post-F |
| The engineer is told that one response's tool calls run at the same time, so it changes each file at most once per response | prompt test; traces of the two real runs of 2026-12-19 (impact and portfolio): no response changed a file twice | post-F |
| No agent can read, change or find with a search a secrets file, in any folder, in any case and under any name Windows opens it by: `.env`, `.env.*`, `.envrc`, `.netrc`, `.pypirc`, `*.pem`, `*.key`, `*.pfx`, `*.p12`, `id_rsa`, `id_dsa`, `id_ecdsa`, `id_ed25519` (the list beyond `.env` is the user's decision, 2026-12-19). A name that only looks like one (`id_rsa.pub`, `.npmrc`, `app.env`) is an ordinary file, and so is a file in a folder with such a name | secrets-file tests at the path rule, both backends, the ask agent and the engineer, over one shared list (`tests/paths.py`) | 2026-12-19 |
| Each agent has only its own file tools, chosen the way the Deep Agents docs give (`FilesystemMiddleware(tools=[...])`): the scout, the reviewer and the ask agent `ls`, `read_file`, `glob`, `grep`; the engineer those plus `write_file`, `edit_file`, `delete`; no agent `execute`. A tool outside the list does not exist in the agent, and a call to it gets LangGraph's "not a valid tool" error. The permission rules are given to the agent and to its file tools | `tests/test_agent_tools.py`: the tools offered and the tools that exist, per role; each missing tool called anyway; the rules on the file tools alone | 2026-12-19 |
| A second name of a file (a hard link) opens nothing the first name wouldn't: a file with more than one name has its names listed (`FindFirstFileNameW`) before an agent reads, searches or changes it, and is refused when one of them is a secrets file, a private file of the project, or (for a change) inside `.git`; a file whose names can't be listed is refused. A file with one name costs no extra call. Limit: names can be listed on Windows only, so on other systems the check doesn't run (the user's decision to build it, 2026-12-19) | `tests/test_hard_links.py`: the listing itself (long names, errors, the search handle closed), both backends, a search, a batch, the ask agent | 2026-12-19 |
| A project lists files of its own that no agent may open (`private = [...]` globs in `projects/<name>.toml`; the user's decision, 2026-12-19). They are treated as secrets files are, in both pipelines: not read, not changed, not shown by `ls`, `glob` or `grep`, under any spelling and through a linked folder; a batch naming one is not written, also when the entry was added while the batch waited. Listings no longer show secrets files either. A bad entry stops the run before its first model call. Limit: a tester command is the user's own program and can read them | `tests/test_private.py`: the patterns, both backends, the config, the ask agent, each specialist, a batch approved after the list grew; the permission rules checked against the real-file rule over one set of paths | 2026-12-19 |
| `nexus.resume` finds the run's pipeline from any folder | `test_resume_finds_the_pipeline_from_any_folder` | post-F |
| A mistake in one project's file in `projects/` stops only that project's runs: a run on another project logs it once and goes on. A file that can't say whose it is (not TOML, or a `path` that names no folder) stops a run only when no other file names the project, and then before the first model call | other projects' files tests (`tests/test_commands.py`); `test_another_projects_broken_file_doesnt_stop_this_projects_run` | 2026-12-19 |

## Open defects

List a defect here when one is found, and remove it when its fix and test
land.

None known. The defects found in the review of 2026-12-18 are fixed; each has
its row above.

## Slice F: the first real task (done)

On 2026-10-07 the team fixed `DurationFormatter`'s handling of NaN and
Infinity in impact (thread `team-20261007T232231`): a correct change, for
$0.40 in 24 model calls. It also showed Unity tests reporting success without
running (impact's `Run-UnityTests.ps1` returned before Unity did); fixed on
2026-10-08 on both sides (the "exit 0 without results" row above).

## Metrics to keep watching

- **Cost per request:** printed with every run, and per call in the log.
- **Human interventions:** how often a run stops for approval, and how often a
  batch or command is rejected.
- **Correctness:** the answer or change holds up on review and in the
  project's own builds and tests.

## Decision point (decided 2026-10-22: keep LangGraph)

The question was whether the graph earns its keep, or whether flows are
linear enough for plain Python and a state file. They aren't: the team loops
through an orchestrator that picks each round, pauses at two kinds of
approval, resumes after failures from a new process, and continues finished
runs with follow-ups. LangGraph's checkpoints, interrupts and routing carry
all of that, so nexus stays on it.
