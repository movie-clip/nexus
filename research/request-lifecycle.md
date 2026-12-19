# What happens after a request

A code-level walk through one `python -m nexus "<request>" --project P` run
of the default `team` pipeline. Written 2026-10-30, brought up to date with
the code on 2026-12-18. What each part promises is in `README.md`; this file
follows the order things run in, and where the model calls (the paid part)
happen. Code is named by function, not line number, so it stays findable.

## 1. Start (`__main__.py`, `run.py`)

1. `__main__.main` parses the flags, loads nexus's `.env` (`run.load_env`),
   and makes a thread id `team-<timestamp>`.
2. `run.run_pipeline`:
   - `validate_inputs` checks the inputs against `TeamInput` with pydantic:
     unknown keys, wrong types, a missing project folder, `max_rounds` 0-10,
     `max_cost_usd` up to 20 are refused before anything runs (exit 2).
   - opens `runs/nexus.sqlite` as the LangGraph checkpointer and refuses a
     thread id that already exists;
   - copies the compiled graph with that checkpointer and stores the pipeline
     name in the run's metadata, so `nexus.resume` can find the graph later.
3. `run._drive` attaches a `CostMeter` callback (prices and logs every model
   call as it ends) and, when the three Langfuse variables are set, the
   Langfuse callback with secret masking (`tracing.py`).
4. `run._stream` calls `graph.stream(..., stream_mode="updates")` and logs one
   line per finished node (key names only). It returns `completed`, `waiting`
   (an `interrupt` is pending, exit 4) or `failed` (a node raised, exit 3).
   Every finished step is already checkpointed, which is what makes resume work.

## 2. The graph loop (`pipelines/team.py`)

`START` goes to `orchestrator` (or to `next_turn` first, for a follow-up).
Each round is one orchestrator decision and one step.

### Orchestrator (`orchestrator` in `team.build`): one structured call, no tools

- `Limits.of(state)` works out rounds left and money left for this request.
  With either at zero the schema offered is `FinalDecision` (only `finish`),
  otherwise `Decision`.
- The model is `ChatAnthropic(...).with_structured_output(schema,
  method="json_schema")`: the API's structured output constrains the reply to
  the schema, so `next` is always one of `scout | reviewer | engineer | tester
  | finish`.
- The user message (`orchestrator_message`) is rebuilt every round from
  state: earlier turns, the request, the project's commands
  (`commands.describe`), rounds left, budget, and **every report so far, in
  full**. So the orchestrator's input grows with each round.
- `decision_problem` catches a schema-valid but unusable decision (a step with
  no brief, tester with no command, finish with no answer) and sends it back
  up to twice (`MAX_DECISION_FIXES`).
- The node writes `verdict` (the route), `brief` or `command`, or `answer`,
  plus its cost. LangGraph routes on `verdict` in plain code.

### Scout / reviewer (`read_only` in `team.build`): a Deep Agent per dispatch

- A fresh Deep Agent (`agents.read_only_agent`) is built for every dispatch:
  a `ProjectFiles` backend rooted at the project (read-only; it judges the
  real file a path means, so no spelling or link reaches `.env` or leaves the
  project: `nexus.project_fs`), write tools and `task` hidden, writes and
  `.env` reads denied by permission rules too, scratch files
  kept in memory, the project's `AGENTS.md`/`CLAUDE.md` loaded as memory, and
  (reviewer) a skill shelf with `code-review` and `codebase-design`.
- It sees **only the brief** as its one user message. It loops: model call ->
  tool calls (`ls`, `read_file`, `glob`, `grep`, skill reads) -> model call,
  up to 30 calls; `StepLimit` forces the last call to write the report with
  `tool_choice: none`.
- Its last message's text becomes a `Report {role, brief, report}`, appended
  to `reports`. Free text: nothing checks its shape. `agents.run_agent` adds a
  note when the agent hit its step limit, or when its last reply was cut off
  at the output limit, declined by a safety classifier, or empty.

### Engineer (`engineer` in `team.build`) -> review (-> fix -> review) -> approve -> apply -> verify

- Same kind of Deep Agent, but its backend is `StagedBackend`: edits go to a
  temporary staging folder, never the project. It uses the same path rule,
  and refuses any `.env` file and anything inside a `.git` folder. Up to 60 calls; skills `tdd`
  and `codebase-design`.
- If its last batch was not applied (rejected, approved when a file had
  changed on disk, or undone after a failed check), that batch is in state
  (`unapplied`) and is staged again before the engineer starts (`StagedBackend.restage`,
  only files the project still matches). The engineer is shown the user's
  note and revises the batch instead of redoing the work.
- If it staged anything, `review` checks the batch first. A read-only Deep
  Agent (`agents.batch_reviewer`, up to 30 calls, no skills) reads the project
  through a `StagedBackend` with the batch staged again and closed, so it sees
  the files as the batch would leave them. It is given the request, the
  engineer's brief and the diff, not the engineer's report. Its last reply is
  typed: `Review {verdict: ok | fix, findings}`, the model's structured output
  through LangChain's `ProviderStrategy`. The result is kept in state
  (`review`) and reported with role `review`, which uses no round. No review
  happens when the request's budget is spent, when a file of the batch changed
  on disk after staging, or when the reply carried no verdict; `review` then
  says why.
- On `fix`, the `fix` step runs the engineer once more: its batch is staged
  again and the findings are added to its brief (`team.review_fix_note`). Its
  report has role `fix` and uses no round. The fixed batch goes through
  `review` again; that second review never leads to another fix. There is no
  fix round when the request's budget is spent after the review. A fix that
  leaves no changes goes back to the orchestrator without a pause.
- Then `approve` calls `interrupt()` with the review and one unified diff:
  the process exits 4. `nexus.resume --decision approve|reject` re-enters
  `approve`. On approve, `apply` writes the whole batch, or none of it when
  any file changed on disk since staging (`staging.apply_changes`). On reject
  it writes nothing. A batch that was not written is kept in `unapplied`.
  Either way a `user` report records the outcome.
- Only after a batch was written, `verify` runs the project's `verify`
  commands (impact: `compile`) without asking, stopping at the first failure;
  their reports have role `verify` and use no rounds.
- `apply` keeps what it wrote in state (`applied`: the batch and the folders
  it created). When a `verify` command ran and failed, three more plain-code
  steps follow, each reporting as `verify`: `undo` puts the batch back
  (`staging.undo_changes`, all or nothing); `recheck` runs that command again
  on the restored project; and unless it passed there, `reapply` writes the
  batch again. A batch that stays undone moves to `unapplied` with
  `undone: <command>`, so the next engineer dispatch starts from it.

### Tester (`tester` in `team.build`): not a model

- `commands.prepare` checks the orchestrator's command name and args against
  `projects/<name>.toml` (patterns must fully match). Refused -> a report says
  why. `approval = "ask"` -> an `interrupt`; `"auto"` -> `run_command`.
- `run_command` runs the argument list with a time limit and a clean
  environment, then `commands.summarize` builds the report in plain code:
  result, unique compiler errors, failed NUnit tests, files changed, output
  tail.

### Finish

`finish` writes `answer` and routes to `END`; `_stream` returns `completed`
and `__main__.show` prints the answer and the cost. A later
`nexus.resume --message` starts at `next_turn`, which moves the finished
request and answer into `turns`; the new request gets its own rounds and
budget.

## 3. Where the tokens go

| Step | Model calls | What it produces | Typed today? |
|---|---|---|---|
| orchestrator | 1 per round (+ up to 2 fixes) | route + brief / command / final answer | yes: JSON schema (structured output) |
| scout, reviewer | up to 30 per dispatch | free-text report | no |
| engineer | up to 60 per dispatch | staged files + free-text report | files yes (backend), report no |
| review of a batch | up to 30 per review, at most 2 reviews a batch | verdict + findings | yes: JSON schema (structured output) |
| fix round | up to 60, at most once a batch | staged files + free-text report | files yes (backend), report no |
| tester, verify, undo, recheck, reapply, approve, apply | 0 | plain code | n/a |

From the trace analysis of 2026-10-10 (thread `team-20261008T002607`): the
specialists cost $2.34 and the orchestrator $0.35. Inside the specialists,
thinking was 38%, file-read results 21%, the start prompt 14%, grep 9%.
So most of the spend is specialists reading code and reasoning over it, many
calls per dispatch, not the routing decision. `runs/nexus.sqlite` holds no
run after 2026-10-09, so these are still the latest figures.

## 4. What is typed and what isn't

Typed (checked by code or the API): run inputs (pydantic), the orchestrator's
decision (JSON schema + `decision_problem`), command args (regex patterns),
the engineer's batch (`Change`), approval answers (`ask_decision` re-asks on
anything malformed), tester reports (built by code).

Free text that later steps rely on: scout and reviewer reports, the
engineer's report. The orchestrator reads them as prose. For example, a
reviewer verdict ("accurate / minor fixes / significant errors") and its
per-point "confirmed / wrong / unverifiable" are asked for in the prompt but
not enforced. Deep Agents' `create_deep_agent` takes a `response_format`
(checked in deepagents 0.7.x, `graph.py`), so these could be typed with the
same Anthropic structured output the orchestrator already uses. See
`typesafe-jev.md` for how that compares with an external decision model.
