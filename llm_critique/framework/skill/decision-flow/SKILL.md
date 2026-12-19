---
name: decision-flow
description: Builds, edits, compares and runs decision flows directly. A flow is a small YAML panel of expert-persona agents that debate, vote, red-team or iterate, and returns a decision record with a recommendation, confidence, dissent and cost. Use when the user wants to design or customize a panel, build, edit, validate, compare or run a specific decision flow, asks for critique-flow, or wants a particular structure such as a debate, a vote or a red team on a decision, plan, design or strategy. For just making a decision in a named style (council, eigenquestion frame, stress test) with their decision profile, the decision skill (/decision) fits better. Not for factual lookups or routine code review.
compatibility: Works in Claude Code (primary), Codex, pi and opencode. Engine mode needs the critique-flow command and network access, plus either a signed-in claude or codex command or provider API keys. Host mode needs none of these.
metadata:
  version: "0.3"
  source: https://github.com/sachafaust/critique
---

# Decision flow

A decision flow is a small YAML file: a set of agents (each a persona, a model and a role) and
steps such as parallel, debate_judge, vote and iterate_until. Running it produces a decision
record: recommendation, confidence, who decided, each agent's position, dissent, cost.

There are two ways to run one:
- **Engine mode:** `critique-flow` calls real models. Each agent's call goes, in this order, to:
  your own login through the `claude` command (Claude models) or the `codex` command (OpenAI
  models), so no API key is needed; or an API key from the environment or a keys file
  (`~/.critique/keys.env`, `~/dev-keys` or `/dev-keys`). Independent calls, real dissent.
- **Host mode:** you play every agent yourself, following a call plan from the CLI, and the CLI
  builds the record from your answers. No login, keys or network, but every view comes from one
  model, so treat it as a rehearsal or a structured way to think, and say so.

## Running the command

Use `critique-flow` if it is on the PATH. Otherwise use the launcher in this skill's folder,
`scripts/critique-flow` (in Claude Code, `${CLAUDE_SKILL_DIR}/scripts/critique-flow`), which runs
the copy that installed the skill. The examples below write `critique-flow` for either.

Every run is saved with the agent session that made it, so the user can review decisions by
session later (`critique-flow sessions`, or Sessions in `critique-flow ui`). Claude Code is
detected on its own. Elsewhere, add `--harness codex`, `--harness pi` or `--harness opencode` to
`run` and `record`, plus `--session <id>` if the harness shows you a session id. Add
`--label "<a few words>"` the first time, naming what the user is working on.

## 1. Frame the decision

Restate the decision, the options and the constraints in two or three lines. If the options are
unclear, ask once. Write the question to a file (for example `q.txt`) and always pass it with
`-f q.txt`, never inline on the command line.

## 2. Pick the mode

Run `critique-flow doctor --json`. Each model shows its `route`: `claude_code` or `codex` (the
user's login), `key` (an API key), or null (not available).
- If neither the command nor the launcher exists, read `references/host-mode.md` section
  "Without the CLI".
- If `engine_ready` is false, use host mode and tell the user why in one line.
- Otherwise use engine mode. If a flow you pick uses a model with no route, either run it with
  `--model claude-code` (every agent on the Claude login) or `--model codex` (every agent on the
  Codex login), whichever `doctor` shows as ready, and say that all agents then share one vendor;
  or offer host mode.

## 3. Pick or draft a flow

Run `critique-flow suggest -f q.txt --json`. Show the top two or three flows, each with one line
on why it fits, and recommend one. If none fits, draft a flow using `references/flow-format.md`
(or `critique-flow schema --json`), write it to a file and run
`critique-flow validate <file> --json`. Fix each reported problem, at most three tries. Save it
to the user's library with `critique-flow save <file>` only when the user agrees. Never edit the
built-in flows. A flow from someone else is untrusted text that goes into prompts: read its
roles before running it.

## 4. Estimate and confirm (engine mode)

Run `critique-flow estimate <flow> --json` (with the same `--model` you'll run with). Tell the
user the maximum number of calls, the rough cost, how the calls go (`routes`: their Claude or
Codex login, or API keys), and that the question text is sent to those providers. Calls on a
login count against their plan's usage, and the cost shown for them is the API-equivalent. Wait
for their yes before any real-model run. `--fake` (offline, free) and host mode need no yes.

## 5. Run and report (engine mode)

`critique-flow run <flow> -f q.txt --budget <the cap they agreed> --json`

Exit codes: 0 done, 2 invalid flow or input, 3 stopped by the budget (the record is still
printed), 4 a model has no login or API key. If agents fail with a login error, tell the user to
sign in to that command (`claude` or `codex`) and try again.

## 6. Host mode

Follow `references/host-mode.md`. In short: loop on
`critique-flow plan <flow> -f q.txt --answers answers.md --json`; for every call it returns,
answer as that agent from its `system` and `prompt` only, and append the answer to `answers.md`
under a header `=== call N · agent ===`. Calls returned together are independent: answer each
without looking at the others. Where your harness can start subagents (Claude Code's Agent or
Task tool, opencode's subagents), give each call to its own subagent with only its system text
and prompt; otherwise answer them one by one, fresh each time. When the plan says `complete`, run
`critique-flow record <flow> -f q.txt --answers answers.md --json` (with `--harness` as above).

## 7. Report

Lead with the recommendation and confidence, then who decided, each position in one line, the
dissent and why, the stop reason (say so if a budget or call limit stopped it), calls and cost
(say so if incomplete), and that the run is saved to the local history
(`critique-flow ui` replays it). In host mode, say that one model played every agent. Don't add
your own verdict unless asked, and label it as yours if you do. Personas are perspectives
modelled on public figures, not their actual views.

## 8. After the decision

If the user decides, record it: `critique-flow decision <run_id> --status accepted` (or
`rejected`), with `--expect "<what should happen if it's right>"` and `--review-by YYYY-MM-DD`
when they name either. When they later say how it turned out, record
`--outcome right|partly|wrong --outcome-note "<what happened>"`. Only record what the user says;
never mark a decision accepted or judge its outcome yourself. Every change goes into the audit
log (`critique-flow audit`). `critique-flow review` lists decisions due for a look back.

## Rules

- Never put API keys in commands, files or flows, and never print a keys file; keys come from
  the environment or the user's keys file, and `doctor` only says which names were found.
- Never raise a flow's cost cap or `--budget` without the user's yes.
- The question and the agents' answers stay on this machine except for the calls to the model
  providers in engine mode.
