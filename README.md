# nexus

An engineering assistant built on LangGraph and Deep Agents. You send it a
request in plain text about a project; agents explore it, change it only
with your approval, run its configured builds and tests, and answer. You start
every run by hand. What "done" means, and the defects known to be open:
`DONE.md`. What a run does step by step, and where its tokens go:
`research/request-lifecycle.md`. The other files in `research/` are dated
reports, each with a status note on top; the research nexus started from is
archived in `research/archive/`, and nexus has since gone its own way.

## Ask

```sh
# once: put your key in nexus's .env (git-ignored). This line makes a new
# .env; if you already have one, add the line to it in an editor instead.
echo ANTHROPIC_API_KEY=sk-ant-... > .env

uv run python -m nexus "how does the character controller handle jumping?" --project C:\projects\impact
```

The answer is printed as Markdown; progress, the thread id and the run's cost
in US dollars go to stderr. `--json` prints the full result instead.
Both streams are UTF-8, also when piped or redirected. If arrows or accents
come out garbled when you pipe nexus into another PowerShell command,
PowerShell is reading them in its own code page: run
`[Console]::OutputEncoding = [Text.Encoding]::UTF8` first.

By default a **team** answers (`pipelines/team.py`):

```
request -> orchestrator -+- scout ---------------------------------------------+
              ^          +- reviewer ------------------------------------------+
              |          +- engineer -> review (-> fix -> review) -> (pause: you approve, or none) -> verify +-> report back
              |          +- tester -> (pause unless "auto") -> run ------------+
              |          +- ask -> (pause: you answer in words) ---------------+
              +----------+- finish -> answer
```

- The **orchestrator** (no file access) reads the request and every
  report so far, and each round picks one step: send a specialist (scout,
  reviewer or engineer) a self-contained brief, have the tester run a
  command, or finish with the answer. Its choice is JSON enforced
  by the API's structured output; LangGraph routes on it in plain code, and
  each decision and its reason is logged. Its message is laid out for
  Anthropic's prompt caching: what the next round sends again (the request,
  the commands, the reports so far) comes first and ends in a cache mark, and
  the rounds and budget left come after it. A round that starts within 5
  minutes of the one before pays a twentieth of the input price for what it
  reuses.
- The **scout** finds what is actually in the repo; the **reviewer** checks a
  draft, claims, or an applied change against the code. Each sees only its brief.
- The **engineer** changes the project, but only through staging: its edits
  never touch the project directly. When it is done, the batch is **reviewed
  before you see it**. A second agent, read-only, reads the project as the
  batch would leave it. It is given your request, the engineer's brief and the
  diff, but not the engineer's own account of the change. It reports only what
  makes the change wrong (it doesn't do what was asked, it breaks something
  that works today, it can't compile), not style, and ends with a verdict:
  ok, or fix with its findings. On fix, the engineer gets **one fix round**:
  it starts from its batch, staged again, with the findings, is told to check
  each finding before acting on it, and the fixed batch is reviewed again.
  Whatever that second review says, the batch goes on from there; it never gets a
  second fix round, and gets none once the request's budget is spent. The
  review and the fix round are fixed steps, not the orchestrator's choice;
  they cost model calls, which count toward the budget, but no round. A batch
  goes unreviewed, and you are told so, when the request's budget is already
  spent, when one of its files changed on disk after staging, or when the
  review ended without a verdict (cut off, declined, out of steps).

  Then the run **pauses** (exit code 4) and prints the engineer's summary, the
  last review (it says whether a fix round happened), and the whole batch as
  one diff. Nothing is written until you decide:

  ```sh
  uv run python -m nexus.resume --thread <id> --decision approve
  uv run python -m nexus.resume --thread <id> --decision reject --note "what to change"
  ```

  Approve writes the whole batch or none of it: if any file changed on disk
  since it was staged, nothing is written and the orchestrator is told which
  files. Reject writes nothing and passes your note to the orchestrator. Either
  way the batch is kept: if the orchestrator sends the engineer again, the
  engineer starts from it, staged again, with your note, instead of redoing
  the work. A file that changed on disk is not staged again; the engineer is
  told to make its change to that file again as it is now.
  A batch that wasn't applied ends with its request: a later follow-up starts
  without it.

  **Without the pause.** A project's file may say `changes = "auto"` (see
  "Project commands"). A batch is then written at once, with no pause, when
  all of this holds:
  - its review found no problems, on the first pass or after the fix round,
    and none of the review's searches or reads failed;
  - it deletes no file;
  - the project is a git repository, and none of the batch's files holds
    uncommitted changes that this run did not make (changed, staged, deleted,
    renamed or new to git). For each file it writes, `git diff -- <file>` then
    shows exactly what the run changed and `git checkout -- <file>` takes it
    back. Git is asked as the batch is about to be written, so a file you
    changed after the run began asks too: between two requests, or while the
    run worked. The run's own changes don't stop it, in a follow-up either: it
    keeps a fingerprint of each text it wrote, and a file that still holds
    exactly that is its own. Your uncommitted changes in other files don't
    matter, and a file you committed in the meantime no longer asks. A file
    you were asked about keeps asking until you commit it. A new run that
    changes a file still holding the last run's uncommitted changes asks.
  - git would show the change: none of the batch's files is ignored by git
    (and untracked), and none is in a repository inside the project, such as
    a submodule. If git can't be asked, you are.

  Otherwise the run pauses as above and says which of these stopped it. The
  choice is made once, right after the review, and saved with the run. A run
  ends by naming the files it wrote this way, with the git command that shows
  them: nobody looked at those changes before they were written, so read that
  diff. `verify` and its undo work the same either way, and a command set to
  `approval = "ask"` still asks.
  Line endings are kept line by line, and the diff warns if a change would
  alter endings it can't show. Only UTF-8 text can be changed: for a file in
  another encoding, or a binary file, the engineer gets an error it can report.
  The engineer cannot write inside a `.git` folder, touch
  secrets files, name a file outside the project, run commands, or commit. It
  writes tests only when the request asks for them.
- **Ask**: when the orchestrator can't go on without a choice that is yours,
  it pauses the run (exit code 4) with one question, its options and its
  recommendation. Answer in your own words, and the same request goes on:

  ```sh
  uv run python -m nexus.resume --thread <id> --message "the player only"
  ```

  It is told to ask only when the request can be read in ways that lead to
  different work and nothing in the project settles which, or when the work
  needs something you didn't ask for; not what a scout can find out, and not
  to confirm what you already said. A question uses up a round, so a run
  can't ask without end. With no rounds left it finishes and puts what is
  still open in the answer, and a request for a plan still ends with the
  plan: you reply to those with a follow-up.
- **Verify**: after a batch is written, the project's `verify` commands (for
  impact: `core-tests`, which compiles the project in Unity and runs its
  EditMode Core tests) run at once, without asking, in order, stopping at the
  first failure. The orchestrator reads their reports and can send the
  engineer to fix a failure. They don't use up rounds.

  When a `verify` command ran and failed, the project is not left holding a
  change that fails its own check. nexus **undoes the batch**: every file goes
  back to what it held before, a file the batch created is removed (with the
  folders the batch made for it, if they are empty), a deleted file is
  restored. A file the command itself wrote is not the batch's and stays:
  Unity writes a `.meta` file beside each new file and folder, so on impact
  such a folder stays, with its `.meta`. Then the failed command runs
  **once more, without the batch**:
  - it passes: the batch broke it. The batch stays undone and is kept; the
    orchestrator can send the engineer, which starts from it with the errors,
    and that new batch is reviewed like any other.
  - it does not pass either: nothing shows the batch broke it, so the batch is
    **written again**, and the reports say the command
    fails with and without it. The second report does not list the same
    compiler errors again: it says they are the same, or names the ones only
    one of the two runs has.

  The undo is all or nothing: if any file of the batch no longer holds what
  nexus wrote (the command reformatted it, say), nothing is put back and the
  report names those files. A command that could not start, or ran out of
  time, undoes nothing. Undo, the second run and the rewrite are separate saved
  steps, so a run that stops between them resumes at the right one. Limit: if
  nexus dies in the instant after writing a batch and before saving that step,
  the folders that batch created are not remembered, and an undo would leave
  them behind, empty.
- The **tester** runs a build or test command and reports the result. It is
  not a model: the orchestrator picks a command by name from the project's
  config and fills in its params; see [Commands](#commands). Tests are run
  only when the request asks for them (write tests at milestones, e.g.
  "write EditMode tests for the crate pipeline and run them").
- Every run is saved in `runs/nexus.sqlite` (git-ignored), so a paused or
  failed run continues later from a new terminal with `nexus.resume`.
  A failed run continues at the step that failed, and that step runs whole
  again: a specialist that failed partway starts over from its brief (and is
  paid for again), so its report and its batch always describe one attempt.
- Each request records the commit the project was at when it began, and
  whether the folder also held uncommitted changes; the status line prints it
  (`project: commit <hash>`). A request can be run again later, as a test
  case, only from that commit, so start a run you want to keep as one on a
  clean working tree. A follow-up after an applied change begins with
  uncommitted changes unless you commit in between. Nothing is refused, and a
  project that isn't a git repository records no commit.
  To read a run again without running anything (its answer, the diff or
  command it is waiting on, or the step it stopped at and why):

  ```sh
  uv run python -m nexus.resume --thread <id> --show
  ```
- A finished run takes a **follow-up**: when the answer is a plan or asks you
  to decide, reply on the same thread, and the team continues with the earlier
  requests, answers and reports in view (no scouting the same code again):

  ```sh
  uv run python -m nexus.resume --thread <id> --message "go with steps 1-3, no tests"
  ```

  A run waiting for your answer to its own question takes `--message` as that
  answer instead.
  A run waiting for your approval needs `--decision` first, and a failed run
  needs a plain resume first.
- Spending is capped three ways:
  - at most `--max-rounds` specialist and tester rounds per request
    (default 6, at most 10);
  - at most `--budget` US dollars per request (default 5, at most 20), checked before
    each round, so a request can only go over by the round that crossed it;
  - each specialist gets a number of model calls (scout and reviewer 30,
    engineer 60, the review of a batch 30, `--pipeline ask` 30). On the last
    one it can't use tools and
    must write its report, which then says it was cut short. A report also
    says so when the model's last reply was cut off at its output limit, was
    declined by a safety classifier, or was empty;
  - one reply holds at most 64,000 tokens, the model's thinking included, so
    one model call costs at most $1.28 in output on Opus 5.5.
- A search, read or listing that fails on a file (text that can't be decoded, a
  locked file) does not stop the run: the specialist is told that the call
  failed and goes on another way, its report names each such call, and the
  error is in the run's log. Any other error in a tool, and any error in a
  tool that changes files, still stops the run at that step.
- A reply that reaches the output limit while the model is still thinking has
  no text and no tool call. It is dropped, the specialist is told and the
  model is called again, at most twice in one round; the call is still paid
  for and counts toward the specialist's model calls, and the log names it. A
  reply cut off later is kept: its tool calls run, and a report that was cut
  off says so.

  When rounds or budget run out, the only choice offered is "finish". Each
  follow-up is a new request with its own rounds and budget; the printed cost
  is the whole run's, plus this request's after a follow-up.
- Every model call is logged with its cost as it ends, e.g.
  `model call 7 (scout): $0.0312, run so far $0.4123`. A reply that stopped
  at the model's output limit gets a warning line as well, e.g.
  `model call 40 (engineer) was cut off at the output limit after 64000 output tokens`:
  a tool call it was writing is lost. What a failed step
  spent is added to the run's cost, so the request's budget counts it and a
  step that keeps failing runs out of budget instead of retrying for free. The
  same holds when you stop a run with Ctrl+C. Only a run killed outright (a
  closed terminal, a power cut) loses what its unfinished step spent.
- Every log line the console shows is also written to
  `runs/logs/<thread>/run.log`, each start and resume added to the end, with a
  failed step's traceback in full. A failed run prints the file's path. When a
  step's error is printed, only its first 500 characters are: an error can
  carry what the step was reading.
- **Skills**: the reviewer and engineer carry [Agent Skills](https://agentskills.io)
  from `src/nexus/skills/`, adapted from [mattpocock/skills](https://github.com/mattpocock/skills).
  Reviewer: `code-review` (a Standards pass and a Spec pass, reported apart)
  and `codebase-design`. Engineer: `tdd` (when tests are asked for) and
  `codebase-design`. Each agent sees only its own skills' names and
  descriptions and reads one in full when a task matches; they are read-only
  and never part of a batch. What was changed from the originals, and why, is
  in `src/nexus/skills/README.md`.
- `--pipeline ask` uses a single agent instead (`pipelines/ask.py`). It
  records the project's commit the same way.

The scout, the reviewer, the review of a batch and `--pipeline ask` are
**read-only**: they can list,
read, glob and grep inside `--project` and nothing else. They have those four
tools and no other file tool (Deep Agents' allowlist for its file tools; the
engineer's list adds write, edit and delete), writes are denied by permission
rules anyway, paths outside the project are blocked, secrets files are
unreadable, and no agent has a shell. No agent can start sub-agents either:
Deep Agents' `task` tool is switched off the way its docs give, on the harness
profile, which belongs to a model provider (`MODEL_PROVIDERS` in
`src/nexus/agents.py`, today `anthropic`). nexus checks the tools of every
agent it builds and stops the run if they aren't exactly the expected ones,
so with a model from a provider not listed there the run fails, with a
message that says so, at the first step that builds an agent. For every agent the real file a
path means is what counts (`src/nexus/project_fs.py`): another spelling of
`.env`, a drive path or a link out of the project is refused. The
project's own `AGENTS.md` / `CLAUDE.md` are loaded when present.

**Secrets files** are files no agent can read, change, or find with a search,
in any folder and in any case: `.env`, `.env.*`, `.envrc`, `.netrc`,
`.pypirc`, `*.pem`, `*.key`, `*.pfx`, `*.p12`, and SSH private keys by their
usual names (`id_rsa`, `id_dsa`, `id_ecdsa`, `id_ed25519`). The `.env` names
are the ones the Deep Agents and Claude Code docs deny in their examples; the
rest is nexus's own list.

A file can have a second name, a hard link, that opens the same content:
`notes.txt` may be another name of `.env`, in the project or outside it. So
before an agent opens or changes a file that has more than one name, nexus
lists its names and refuses the file when one of them is a secrets file, one
of the project's private files (below), or, for a change, a file inside
`.git`. A file whose names can't be listed is refused. A listing still shows
the other name; only its content is closed. One limit: Windows can list a
file's names and other systems can't, so there a hard link to a secrets file
under another name reads as an ordinary file.

**Private files** are a project's own files that no agent may open: bank
statements, exported data, anything that should not go to the model's API or
into the traces. List them in the project's file under `projects/` (see
[Commands](#commands)):

```toml
private = ["docs/statements", "data/raw/**", "**/*.csv"]
```

Each entry is a glob from the project folder, with `/` between folders. A `*`
stays inside one folder, `**` crosses folders, `{a,b}` is either, and letter
case doesn't matter. An entry that matches a folder covers everything in it.
These files are treated as secrets files are: no agent can read or change
them, no listing or search shows them, and a batch that names one is not
written. The list is read again at every step, so an entry added while a
batch waits for your approval counts. A mistake in an entry (a leading `/`, a
`..`, a backslash) stops the run before its first model call. Two limits: a
command you list for the tester is your own program, so it can read these
files and what it prints goes into the tester's report; and the list covers
what agents open, not what earlier runs already read.

LangGraph and Deep Agents are free and open source; the Claude API calls are
billed per token to your key. Install [ripgrep](https://github.com/BurntSushi/ripgrep)
(`winget install BurntSushi.ripgrep.MSVC`) so searches are fast and skip
`.gitignore`d folders.

nexus needs Python 3.15 or newer; `uv` installs it by itself (`uv sync`). From
3.15 on Python reads text as UTF-8 unless told otherwise ("UTF-8 mode"), and
nexus depends on that: on older Pythons the agents' file search read ripgrep's
output in the Windows code page, and failed or garbled text on a character
outside it. nexus refuses to start if the mode is switched off (`PYTHONUTF8=0`
or `-X utf8=0`).

The layout follows LangGraph's [application structure](https://docs.langchain.com/oss/python/langgraph/application-structure):
each pipeline is a module exporting a compiled `graph`, listed in `langgraph.json`.
The commands:

| | Command | Use it for |
|---|---|---|
| **Ask** | `uv run python -m nexus "<request>" --project <path>` | a request in plain text (team by default) |
| **Resume** | `uv run python -m nexus.resume --thread <id> [--decision approve\|reject \| --message "..." \| --show]` | answer a paused run, retry a failed one, follow up a finished one, or print where a run stands again |
| **Run** | `uv run python -m nexus.run --pipeline <name>` | any pipeline, inputs via `--set`, result as JSON |

## Commands

The tester can only run commands you list for a project, in nexus (not in the
project): `projects/<name>.toml`, matched by its `path`. `projects/impact.toml`
is the example: `core-tests` (Unity in batchmode compiles the project and runs
its EditMode Core tests; the check after every batch), `compile`
(`dotnet build`) and `unity-tests` (Unity in batchmode, only when a request
asks for tests), all run without asking.

**Close the Unity Editor before a run that changes impact's files.** Unity in
batchmode can't open a project the Editor has open, so `core-tests` fails at
once, with the batch and without it; the batch is then written and stays
unchecked. `dotnet build` is no longer the check: it reads `.csproj` files that
only the Editor regenerates, and passed without compiling the 55 files a batch
had added (`impact-definitions`, 2026-12-20).

A mistake in one project's file stops only that project's runs; a run on
another project logs it once and goes on. A file that can't say whose it is
(it isn't TOML, or its `path` names no folder) is skipped the same way when
another file names the project. When none does, the run stops before its first
model call and names the file, because it may hold that project's commands.

The shape, with made-up commands (the real ones are in `projects/impact.toml`;
the full format, including `steps` for several commands in a row, is in
`src/nexus/commands.py`):

```toml
path = "C:/projects/myapp"
verify = ["build"]  # run after every batch written to the project, without asking
changes = "ask"     # the default: every batch waits for your OK; "auto": see below
private = ["docs/statements"]  # files no agent may open; see "Private files" above

[commands.build]
description = "What it checks and when to use it (the orchestrator reads this)."
run = ["dotnet", "build", "App.sln"]
timeout = 600       # seconds; the default
approval = "auto"   # run without pausing

[commands.tests]
description = "..."
run = ["pwsh", "-File", "tools/run-tests.ps1", "-ResultsFile", "{results_file}",
       ["-Filter", "{filter}"]]
cwd = "src"         # inside the project; default "."
approval = "ask"    # the default: pause for your OK

[commands.tests.params]
filter = { pattern = "[A-Za-z_][A-Za-z0-9_.]*", description = "..." }
```

- A command is an argument list, never a shell line. Each param value must
  fully match its `pattern`, or the command is refused before it is shown to
  you. A nested list is left out unless its params have values.
- A `.bat`/`.cmd` program may run (`npm` and `npx` are `.cmd` files on
  Windows), but Windows would re-parse its arguments as a shell line, so every
  argument may hold only letters, digits and `_ @ . , : / \ = + -`. Anything
  else, a space included, is refused before the command is shown to you.
- A command runs outside nexus's own virtual environment: a program is looked
  up without that environment's folders on `PATH`, and `VIRTUAL_ENV` is not
  passed on. So `python` in a command is the next one on your `PATH`, not
  nexus's interpreter. If a project needs one particular Python, name it:
  `py -3.12` (as `projects/portfolio.toml` does) or a full path.
- `approval = "ask"` pauses the run and prints the exact command, folder and
  time limit; answer with `nexus.resume --decision approve|reject`.
- `changes = "auto"` lets a batch whose review found no problems be written
  without asking you; the rules, and what you are shown, are under "Without
  the pause" above. Leave it out, or say `"ask"`, and every batch waits.
- `verify` lists commands to run after every batch written to the project. Listing one is
  your approval, so it runs without asking even if set to `"ask"`. Each must
  be runnable without values from a model: all its required params have
  defaults. A `verify` command that fails makes nexus undo the batch and run
  the command a second time (see Verify above), so list commands that are
  quick and that give the same result when run twice.
- The command runs without any variable named in nexus's `.env` (and without
  any `ANTHROPIC_*` variable) in its environment, with no input,
  and its whole process tree is killed at the time limit, or when you stop
  nexus with Ctrl+C. A command's failure is its result: it is never retried.
  If nexus stops or dies while a command runs, `nexus.resume` runs the
  approved command again.
- The full output goes to `runs/logs/<thread>/<n>-<command>.log`. The report
  carries the result, unique compiler errors (`error CS0103: ...`), the test
  counts of an NUnit results file (`{results_file}`, written outside the
  project) with each test assembly by name and the failed tests, the files
  `git status` shows the command changed, and the end of the output: 40
  lines after a failure that named no compiler error, 10 otherwise (after a
  success, and when the errors are listed above it).
- A command given `{results_file}` must write it. If it exits 0 but wrote no
  results file, an unreadable one, or one with 0 tests run, the report says
  FAILED and why: the tests didn't run or didn't finish (a launcher that
  returns early), or the filter matched nothing (Unity exits 0 for that too).
  A results file that lists failed tests means FAILED too, whatever the exit
  code says (a wrapper script can lose the test runner's code).

## Producer (Claude Code)

nexus's agents have no git, no GitHub, no browser and no network. A Claude
Code session started in this repository can do that surrounding work for one
run, as its producer:

```
/nexus-request <what to do and in which project>
```

The skill (`.claude/skills/nexus-request/SKILL.md`) has the session:

- find the project's file in `projects/`, read the project's git state, the
  issue, the spec and the logs, and run the project's `auto` checks to see
  where it stands;
- write the request text, with what nexus can't look up itself, and say which
  part of the work is nexus's, the producer's and yours;
- show you the request, the full command (flags inside their limits), a thread
  name, an expected cost and any branch it would create, and wait for your go;
- start the run in the background, telling you first that Claude Code will
  now ask you to approve the command; at a pause show you the diff and nexus's
  review with its own reading beside it, and pass on your approve or reject;
- when nexus stops with questions, or finishes with decisions left open, sort
  each question: a fact a source can show (the session checks it and names the
  source), a choice the project's documents already made (it quotes the
  passage), or a decision that is yours. You get one sheet with every
  question, nexus's recommendation and the answer found, are asked only what
  is yours, and one go sends one reply that also has nexus write the answers
  into the project's document;
- afterwards check the result itself, do its agreed part (screenshots, for
  example), and commit, push or open a pull request only when you ask. On a
  project set to `changes = "auto"` it shows you the diff of what nexus wrote
  without asking, and it says when the run's log shows that a specialist ran
  out of steps or had a search fail. A cost it states comes from nexus's
  output or the run's log, with the model calls it counted; it gives no
  figure for what a run wasted;
- say which verdict it would give and why, ask whether the run did what you
  wanted, and append your answer to `runs/verdicts.jsonl`, with its own
  proposal beside it under a key of its own.

What it never does: change the project's code itself, approve a batch or a
command on its own, answer a question of nexus's without a source it can
name, start or continue a run without your go, or change nexus. Only you can
start the skill; the session can't start it by itself.

It also picks up a run you started by hand: name the thread instead of new
work, as in `/nexus-request thread impact-definitions stopped with open
decisions`.

`.claude/settings.json` makes Claude Code ask you before every
`python -m nexus` and `python -m nexus.resume` command, `--show` and `--help`
included: a rule can't tell a free command from a paid one when they differ
by one flag. Claude Code's docs say such rules match the command's text and
are not a security boundary. The guard that holds is nexus's own: a batch is
written only after an approve decision, or, on a project set to
`changes = "auto"`, after nexus's review under the rules in "Without the
pause".

The same file switches the `agentic-core` plugin off for this folder, and the
skill uses no skill or agent from a plugin: the producer directs nexus and
nothing else. The file grants nothing: no allow rule and no hook.

nexus works the same without the producer. Every command above is one you can
type yourself. The session needs access to the project's folder (`/add-dir`)
when that is outside this repository.

## Tracing

Runs can be traced to a Langfuse that runs on this PC in Docker: every
orchestrator decision, every specialist, each model call and tool call, with
its input and output, tokens and time. A run's dollar cost is what nexus
prints: Langfuse prices the orchestrator's one-hour cache entries at the
five-minute rate, so its total is a cent or two lower per run. Setting it up,
starting and stopping it: `C:\projects\tools\langfuse\README.md`.

- Tracing is on when `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
  `LANGFUSE_BASE_URL` are in nexus's `.env`; comment them out to turn it off.
  To turn it off for one run, set `LANGFUSE_TRACING_ENABLED` to `false` in
  the terminal first (the Langfuse SDK's own switch; the tests set it, so they
  never write to your Langfuse).
- Each start or resume is one trace, named after the pipeline (`team`,
  `team (resume)`). A run and its resumes are grouped under **Sessions** by
  thread id.
- Secret values are replaced with `[secret]` before a trace leaves the
  process: each variable in nexus's `.env` whose name contains KEY, SECRET,
  TOKEN or PASSWORD, and any `ANTHROPIC_*` variable. (Other `.env` values,
  like `LANGFUSE_BASE_URL`, are not secrets and stay readable.) If Langfuse is down, runs work the same,
  just without traces.

## Checks

Every change to nexus must pass one command, which runs lint, formatting,
type checks (mypy) and the tests with a coverage floor (98%), and stops at the
first failure:

```sh
uv run python scripts/check.py
```

## Run any pipeline

```sh
uv sync
uv run python -m nexus.run --pipeline smoke --set scenario=flaky
uv run python -m nexus.run --pipeline smoke --set fail_node=step_b --set fail_times=1
```

`--set key=value` sets a run input. Unknown keys and wrong types are refused
before anything runs. Progress goes to stderr: one line per finished node or
retry, plus the traceback once if the run fails. The result (`thread_id`,
`status`, `state`, and `failed_node`/`error` on failure) goes to stdout as JSON.

| Exit | Meaning |
|---|---|
| 0 | completed |
| 1 | completed, but the run recorded errors in state |
| 2 | bad arguments or inputs; nothing ran |
| 3 | failed: a node raised and its retries ran out; `nexus.resume` retries the failed step |
| 4 | waiting: paused for your decision; continue with `nexus.resume` |

## Layout

```
langgraph.json    graph name -> ./src/nexus/pipelines/<module>.py:graph
src/nexus/
  state.py        BaseState: errors, cost_usd, retries, verdict
  retry.py        DEFAULT_RETRY (transient errors) and retry_update (capped "try again" routes)
  models.py       Claude model defaults (effort, refusal fallbacks) and cost_usd from token usage
  agents.py       shared Deep Agent pieces: read_only_agent, staged_engineer, permissions, skill shelves, run_agent
  skills/         Agent Skills the specialists may read (copied from mattpocock/skills, adapted)
  project_fs.py   the one rule for paths (the real file decides) and ProjectFiles, the read-only project backend
  staging.py      StagedBackend (the engineer's writes go here; the review reads a batch through it) and apply_changes
  commands.py     the tester's commands: per-project config, checks, running, reports
  revision.py     `begin`, every pipeline's first step: the commit the project (and nexus) is at
  resume.py       `python -m nexus.resume`
  __main__.py     `python -m nexus "<request>"`
  run.py          the CLI: loads a graph from langgraph.json, validates inputs, runs, reports
  tracing.py      optional Langfuse tracing, with nexus's secrets masked
  errors.py       InputError
  pipelines/
    team.py       orchestrator + scout + reviewer + engineer + review of each batch + tester (default for `python -m nexus`)
    ask.py        a single read-only Deep Agent
    smoke.py      the engine's own test pipeline: routing scenarios and failure drills
projects/         per-project commands the tester may run (<name>.toml)
.claude/          for Claude Code: the nexus-request producer skill, and rules that make it ask before nexus commands
CLAUDE.md         for Claude Code: where this repo's issues are tracked
docs/agents/      issue-tracker.md: issues live in GitHub Issues, and how the agent skills use them
scripts/check.py  every check nexus must pass
tests/
research/         request-lifecycle.md (kept current), dated reports, the archived starting research
runs/             git-ignored: nexus.sqlite (every run) and logs/ (command output)
```

## Adding a pipeline

1. Create `src/nexus/pipelines/<name>.py`.
2. Define `<Name>Input(TypedDict)` with the run inputs, and
   `<Name>State(BaseState, <Name>Input)` with the working fields.
3. Build a plain `StateGraph(<Name>State, input_schema=<Name>Input)`, add the
   nodes (retries: see the rules below), and export
   `graph = build().compile(name="<name>")` **without** a checkpointer.
   `nexus.run` adds its own (as LangGraph's Agent Server would).
4. Add `"<name>": "./src/nexus/pipelines/<name>.py:graph"` to `langgraph.json`.

Rules:
- Use plain code for deterministic steps, and LLM nodes only for judgment or wording.
- Plain-code nodes get `retry_policy=DEFAULT_RETRY`: transient failures
  (timeouts, 5xx) are retried, 3 attempts about 1s then 2s apart; programming
  errors (`ValueError`, `KeyError`, ...) are not.
- Nodes that call a model, or run a command, get **no** retry policy: a rerun
  would repeat paid work or a side effect. The Anthropic SDK already retries
  each API call, and `nexus.resume` reruns a failed step when you ask.
- A Deep Agent called inside a node is built with `checkpointer=False`
  (`NO_SAVED_STEPS` in `agents.py`), so the run saves the node's result and
  not the agent's own steps. Otherwise a resumed node continues the agent's
  saved conversation, while what the agent built up outside it (staged files,
  a step count) is gone.
- Model "try again" decisions as a route capped with `retry_update`.
- Keep state small: store large data as files and keep only their paths in
  state. Never put secrets in state.
- Put secrets in `.env` (git-ignored).
