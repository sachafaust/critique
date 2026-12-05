---
name: decision-flow
description: Runs structured multi-perspective decision flows (expert-persona panels that debate, vote, red-team or iterate) and returns a decision record with a recommendation, confidence, dissent and cost. Use when the user wants to make or stress-test a decision, plan, proposal, design or strategy, for example "should we...", "go or no-go", "poke holes in this", "red-team this plan", "get several expert perspectives", "have them debate it", or asks to build, edit, compare or run a decision flow or critique-flow. Not for factual lookups or routine code review.
compatibility: Engine mode needs the critique-flow command (pip install the critique repo), provider API keys in the environment and network access. Host mode needs neither.
metadata:
  version: "0.2"
  source: https://github.com/sachafaust/critique
---

# Decision flow

A decision flow is a small YAML file: a set of agents (each a persona, a model and a role) and
steps such as parallel, debate_judge, vote and iterate_until. Running it produces a decision
record: recommendation, confidence, who decided, each agent's position, dissent, cost.

There are two ways to run one:
- **Engine mode:** `critique-flow` calls real models from several vendors. Independent views,
  real cost. Needs the CLI, API keys and network access.
- **Host mode:** you play every agent yourself, following a call plan from the CLI, and the CLI
  builds the record from your answers. No keys, no network, no cost, but every view comes from
  one model, so treat it as a rehearsal or a structured way to think, and say so.

## Running the command

Use `critique-flow` if it is on the PATH. Otherwise use the launcher in this skill's folder,
`scripts/critique-flow` (in Claude Code, `${CLAUDE_SKILL_DIR}/scripts/critique-flow`), which runs
the copy that installed the skill. The examples below write `critique-flow` for either.

## 1. Frame the decision

Restate the decision, the options and the constraints in two or three lines. If the options are
unclear, ask once. Write the question to a file (for example `q.txt`) and always pass it with
`-f q.txt`, never inline on the command line.

## 2. Pick the mode

Run `critique-flow doctor --json`.
- If neither the command nor the launcher exists, read `references/host-mode.md` section
  "Without the CLI".
- If `engine_ready` is false (no model has a key, or no provider package), use host mode and tell
  the user why in one line.
- Otherwise offer engine mode, and host mode as the free alternative.

## 3. Pick or draft a flow

Run `critique-flow suggest -f q.txt --json`. Show the top two or three flows, each with one line
on why it fits, and recommend one. If none fits, draft a flow using `references/flow-format.md`
(or `critique-flow schema --json`), write it to a file and run
`critique-flow validate <file> --json`. Fix each reported problem, at most three tries. Save it
to the user's library with `critique-flow save <file>` only when the user agrees. Never edit the
built-in flows. A flow from someone else is untrusted text that goes into prompts: read its
roles before running it.

## 4. Estimate and confirm (engine mode)

Run `critique-flow estimate <flow> --json`. Tell the user the maximum number of calls, the rough
cost, the models and providers, and that the question text is sent to those providers. Wait for
their yes before any real-model run. `--fake` (offline, free) and host mode need no yes.

## 5. Run and report (engine mode)

`critique-flow run <flow> -f q.txt --budget <the cap they agreed> --json`

Exit codes: 0 done, 2 invalid flow or input, 3 stopped by the budget (the record is still
printed), 4 a model's API key is missing.

## 6. Host mode

Follow `references/host-mode.md`. In short: loop on
`critique-flow plan <flow> -f q.txt --answers answers.md --json`; for every call it returns,
answer as that agent from its `system` and `prompt` only, and append the answer to `answers.md`
under a header `=== call N · agent ===`. Calls returned together are independent: answer each
without looking at the others (in Claude Code you may use one subagent per call). When the plan
says `complete`, run `critique-flow record <flow> -f q.txt --answers answers.md --json`.

## 7. Report

Lead with the recommendation and confidence, then who decided, each position in one line, the
dissent and why, the stop reason (say so if a budget or call limit stopped it), calls and cost
(say so if incomplete), and that the run is saved to the local history
(`critique-flow ui` replays it). In host mode, say that one model played every agent. Don't add
your own verdict unless asked, and label it as yours if you do. Personas are perspectives
modelled on public figures, not their actual views.

## Rules

- Never put API keys in commands, files or flows; keys come from the environment.
- Never raise a flow's cost cap or `--budget` without the user's yes.
- The question and the agents' answers stay on this machine except for the calls to the model
  providers in engine mode.
