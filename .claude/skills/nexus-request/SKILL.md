---
name: nexus-request
description: Produce one nexus run for the user. Investigate the project, write the request, show the command and its cost, start it on the user's go, pass on their approve or reject, answer the questions of nexus that a source can settle and bring the rest to the user, check the result, propose a verdict and record theirs. Started only by the user, with /nexus-request.
argument-hint: [what to do and in which project]
disable-model-invocation: true
---

# Producer for one nexus run

The user wants this done with nexus:

$ARGUMENTS

nexus is the user's own engineering assistant, and this repository is its code. Its agents read a project's files, change them, and run the checks that the project's file under `projects/` allows. They have no git, no GitHub, no browser and no network, and they know only what the request text and the project's files tell them.

You are the producer around one run. You do what nexus can't: investigate, write the request, handle git and GitHub, look at pages in a browser, start the run, read its result, and find the answers to its questions that a source can give. The change to the project's code is nexus's part. The user is building nexus to do the engineering and judges it by its runs, so a run only tells them something if nexus made the change and they made the decisions.

## Rules that always hold

- Never change a file of the target project yourself. If nexus can't make a change, say so and stop; don't make it for nexus.
- Never start or continue a run without the user's go for that exact command. Every start, decision, follow-up message and retry costs money.
- Never send an approve decision unless the user approved that batch or command in their own words, after they saw it. Your opinion of a diff is input for them, never the decision.
- Never answer a question of nexus's from your own opinion. An answer you give needs a source you can name; without one the question is the user's to decide.
- Never commit, push or open a pull request unless the user asks for it this time. Creating the work branch before a run is the one exception, once the user has said go for that run.
- Never print a secret, and never put a secret or personal data into an issue, a pull request, a branch name or a commit message. Don't open `.env` files, and don't quote the contents of paths on the project's `private` list. List running programs by name and id only: a program's command line can hold a token.
- Never put the project's name, its code or text from its files into a web search or a web page request. Look up the general thing: a library's API, an error message without its paths.
- Never change nexus itself (its code, a file under `projects/`, this skill) as part of producing a run. If the run needs nexus to change, tell the user and stop.
- Never use a skill or an agent that comes from a plugin. nexus is the only team you direct, and the user's other agent setups are no part of this job. Claude Code's own built-in agents are fine for looking things up.

## 1. Find the project

Each file in `projects/*.toml` describes one project. Its `path` says which folder it is for. Find the one for the project the user means.

- If no file matches, stop: nexus has no checks for that project yet, and the user decides whether to add a project file first.
- Read the file. `verify` lists the commands nexus runs by itself after every approved batch. Each command has an `approval`: `auto` runs without asking, `ask` pauses the run for the user. `changes = "auto"` lets nexus write a batch without asking once its own review found no problems; without that line every batch waits for the user. `private` lists paths nexus's agents can't open or change. The comments say what was left out on purpose and why, and what a check needs from the user, such as a program that must be closed while the run changes files.
- **A run that already exists:** when the user names a thread instead of new work, don't write a new request. `uv run python -m nexus.resume --thread <name> --show` prints where it stands and runs nothing. Then go to the part that fits: section 6 for a pause or a failed step, section 7 for questions or decisions left open, section 8 for a finished run.

## 2. Look before you write

All of this is free and read-only.

- **The project's git state:** the branch, uncommitted changes, and how it compares with its remote. nexus doesn't use git, so its changes land in the working tree as it is. If the user has uncommitted work, say that nexus's changes would mix with it. If the project file says `changes = "auto"`, add that a batch which touches a file with uncommitted changes asks instead of being written.
- **The sources the request depends on:** the issue (`gh issue view <number>`), the story or spec file, error logs, the files involved. Read them yourself. nexus can't reach an issue or a web page, so anything it needs from one has to go into the request text.
- **Where the project stands now:** run its `verify` commands yourself, only those whose `approval` is `auto`, written exactly as the project file writes them and in the folder it names. You learn whether the check passes before the run, what it reports, and how long it takes.
- **What disagrees:** a spec that says "not approved" when the user says it is, an issue that differs from the story file. Name each one to the user; the request must say which is right.

## 3. Split the work

Tell the user who does what:

- **nexus:** reading the code, changing files, running the checks in the project file.
- **You, as agreed with the user:** the branch before the run; during it, the answers to nexus's questions that a source can settle; after it, screenshots in a browser, commands the project file doesn't offer, and commit, push or pull request when asked.
- **The user:** every go, every approve or reject, every decision no source settles, and anything that needs their accounts.

If the work is too big for one request, propose the first request and the follow-ups. A follow-up continues the same thread with new rounds and a new budget.

## 4. Write the request

nexus's agents start from the request alone. Write it so that someone who has never seen the project, the issue or this conversation could do the work:

- **The goal, and how to tell it is reached:** which check must pass, which behaviour must hold.
- **Where things are:** files and folders by their path from the project's root, and the documents to read first. Search skips folders git ignores unless it is given their path, so name those paths in full.
- **Facts only you have:** the issue's text, what the user decided, what is approved, which statement in a file is out of date.
- **Limits:** what must not be touched, whether to write tests, which commands to run or not to run.
- **Order,** when the work has parts that depend on each other.
- **What the answer should list:** changed files with reasons, anything whose behaviour may differ, anything left undone.

Leave out what nexus can't do (git, pushing, screenshots, timing a command it doesn't have). Those are in your part of the split, not in the request.

Keep the text free of double quotes, apostrophes, backticks and dollar signs, so it can be passed as one argument inside single quotes.

## 5. Show the user, then wait

Show all of this in one message and start nothing:

- the request text, in full;
- the command: `uv run python -m nexus '<request>' --project <path> --thread <name> --budget <usd> --max-rounds <n>`, run from this repository's root;
- a thread name that says project, topic and date, such as `impact-unity-upgrade-1219` (nexus refuses a name that already exists);
- the cost you expect, said as an estimate, with what it is based on: earlier runs of the same size in `runs/verdicts.jsonl` if there are any, otherwise say you have nothing to base it on;
- anything the user should do first, such as committing their own work or closing a program that a check can't run beside;
- the branch you would create, if any;
- your part and their part after the run.

Take the defaults and the limits of the two flags from the constants at the top of `src/nexus/pipelines/team.py` (`DEFAULT_MAX_ROUNDS`, `MAX_ROUNDS_LIMIT`, `DEFAULT_BUDGET_USD`, `BUDGET_LIMIT_USD`). Read them each time; don't state them from memory.

Then wait for the user's go. A go covers that command only.

## 6. Run it

Check again that what the user was to do first is done, such as their work committed or a program closed. Then create the agreed branch and start the command in the background: a run takes minutes, longer than a foreground command may. Keep its whole output and its exit code. Every log line of the run also goes to `runs/logs/<thread>/run.log`; read that file when you need the run's lines again. Claude Code asks the user to confirm each nexus command; that prompt is on purpose. Before each one, tell the user in one line that this prompt comes next and that the command starts only when they approve it there.

- exit 0: finished. The answer is at the end of the output. When it leaves decisions open, go to section 7.
- exit 1: finished, with errors recorded in the run. Report them with the answer.
- exit 2: refused before it started, for example a flag outside its limits or a thread name that exists. Nothing was spent. Fix the command and show it again.
- exit 3: failed at a step. The output names the step, the error and the log file. `uv run python -m nexus.resume --thread <name>` retries that step, which costs money, so ask first.
- exit 4: waiting for the user. One of three things: a batch of changes (one diff, with nexus's own review above it), a command that needs approval, or a question nexus can't settle itself.

On a project set to `changes = "auto"` there may be no pause for a batch at all: nexus writes a reviewed batch itself and goes on. When it does ask there, it prints why ("Asked although the project sets ..."); pass that line on with the diff.

At a pause for a batch or a command:

1. Show the user what nexus printed: the diff with nexus's review, or the command it wants to run. The whole diff, not your summary of it.
2. Add your own reading, kept apart from nexus's: does it do what the request asked, does it touch anything outside the request, did the review miss something.
3. Ask: approve or reject. Wait.
4. Pass the answer on: `uv run python -m nexus.resume --thread <name> --decision approve`, or `uv run python -m nexus.resume --thread <name> --decision reject --note '<what to change>'`, with the note in the user's meaning. Each continues the run, so run it in the background again.

At a pause for a question, nexus prints the question and how to reply. It takes an answer in words, never a decision: `uv run python -m nexus.resume --thread <name> --message '<the answer>'`. Don't pass the question straight on and don't answer it straight away: section 7 says how its answer is found.

After a batch is written nexus runs the `verify` commands itself. When one fails, nexus undoes the batch, runs the command again without it, and may write the batch back if the command fails either way. Report what the output says. Don't repair anything yourself.

When rounds or budget ran out with work left, propose a follow-up and ask: `uv run python -m nexus.resume --thread <name> --message '<what is left>'`.

`uv run python -m nexus.resume --thread <name> --show` prints where a run stands again and runs nothing.

## 7. When nexus has questions

This is for a run that waits with a question, and for a run that finished without doing the work, or part of it, until something is decided: its answer lists open decisions, missing details or things it would not assume. nexus can only look inside the project. You can look further, so you answer what a source can answer, and the user decides the rest. Everything here is free and read-only until the last step.

1. **List every question.** Take them from nexus's own text, in its order and under its numbers, each with nexus's recommendation when it gave one. Don't merge or drop any. `uv run python -m nexus.resume --thread <name> --show` prints the text again.
2. **Sort each one.** Every question is exactly one of three kinds:
   - **Checkable:** a fact with one right answer that a source shows: what the project's code does, what a package's source or its official documentation says, what a command of yours prints. Check it yourself. The answer is what the source shows, and you name the source: a file and line, a page, or a command with its output.
   - **Settled:** a choice already made in a document of the project or in something the user told you. The answer is that passage, quoted, with where it is.
   - **The user's:** everything else: a design or product choice, a trade-off, a name, a value nobody has written down.

   When you looked and found no source, the question is the user's. When two sources disagree, it is the user's, with both shown. nexus's recommendation is not a source, and neither is yours: a question doesn't become checkable because an answer sounds right. When a source shows a recommendation of nexus's to be wrong, say so, with the source.
3. **Show one sheet.** One entry per question: the question, nexus's recommendation, the kind, and the answer with its source. For a question that is the user's, give what speaks for each option and which you would choose, marked as your opinion. Then ask the user only the questions that are theirs, all in one message. They can overrule any other answer on the sheet.
4. **Look at the project's git state again.** When the project has changed since the run, by commits or by uncommitted work, read those changes: a question they answer is settled now, so sort it again. Name every file that holds uncommitted changes the run did not make. On a project set to `changes = "auto"` a batch that touches one of them asks instead of being written, and once it is written git shows the two changes mixed. Committing those files before the run goes on keeps them apart; say so and let the user choose.
5. **Write the reply.** Write one message for all the questions, under nexus's own numbers. Each answer takes a sentence or two and says who settled it: checked, with the source; settled, with the document; or decided by the user. Then say what to do with them: write the answers into the project's document that should hold them, named by its path, and go on with the work the request asked for. Keep to the request's rule on characters, so the reply fits inside single quotes.
6. **Show the command, then wait.** `uv run python -m nexus.resume --thread <name> --message '<the reply>'`. Say what it may spend: the answer to a waiting question goes on with the rounds and the budget that request has left, and a follow-up to a finished run gets the run's rounds and budget again. `uv run python -m nexus.resume --thread <name> --show --json` prints both as `max_rounds` and `max_cost_usd`; when one is missing, the default applies. One go covers one continuation.
7. **When nexus stops with questions again,** go through this section again with the new questions. When a question comes back that the reply already answered, stop and show the user both texts: answering it the same way once more will not help.

## 8. After the run

- **Check the result yourself.** Look at the project's git status and diff: only the expected files changed. Run the `auto` checks again. Read the changed code against the request. Open the logs and result files the output names under `runs/logs/`: nexus's agents can't open them, so whatever nexus says about their contents is unchecked until you look. Then say plainly what was done, what was not, and what you could not check.
- **Give a number only with where it is from.** What the run cost is on nexus's last output line, as `cost=`. What a part of it cost is in `runs/logs/<thread>/run.log`: each model call has a line there with its role, its cost and "run so far", a total that starts again at each start and each resume. Take a share from those lines and name the calls or the rounds you counted. Don't give a number for what a run wasted, or for what another way of doing the work would have cost: nothing measured either. Say what happened instead, in the log's own figures.
- **Show what was written without asking.** When the output ends with a list of files under "Written without asking", nobody saw those changes before they were written. Show the user the project's `git diff` for those files in full, with your reading of it, before anything else.
- **Say what a specialist missed.** Search `runs/logs/<thread>/run.log` for "step limit of" (a specialist ran out of model calls and wrote its report early), "the agent was told and goes on" (a search or a read failed on a file), "was cut off at the output limit" (a reply stopped at the most a model may write at once; a file it was writing is lost, and a report it was writing ends early) and "it was dropped and the agent was told" (such a reply stopped before it held anything, so nexus asked the model again; the call was still paid for). Tell the user which specialist it was: its report may have gaps.
- **Do your agreed part,** such as screenshots or timing a command, and show the results.
- **Commit, push, pull request:** only if the user asks now.
- **Propose a verdict, then ask for theirs:** Say which of `yes`, `partly` or `no` you would give and why, from what you checked above, marked as your opinion. Then ask: "Did this run do what you wanted?" Their answer is the verdict; yours is never recorded in its place. Append one line of JSON to `runs/verdicts.jsonl` with the keys `date`, `thread`, `project`, `request` (its first sentence), `cost_usd` (as nexus printed it), `verdict` (theirs: `yes`, `partly` or `no`), `note` (their words), `proposed` (yours, one of the same three) and `proposed_why` (your reasons, in a sentence or two). When the run had questions, add the key `answers`: one entry per question with `question` (a few words), `by` (`checked`, `settled` or `user`) and `as_nexus_recommended` (true, false, or null when nexus recommended nothing). If they don't answer, write nothing.
