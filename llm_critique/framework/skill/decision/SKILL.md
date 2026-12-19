---
name: decision
description: Makes a decision with the user in a chosen decision style (quick, council of advisors, blind council, eigenquestion frame, frame then council, stress test), backed by critique. Independent advisors are played by separate subagents, a chair writes the call with dissent kept visible, the user's decision profile shapes every agent, and the run is saved for replay and review. Use when the user types /decision, asks for help deciding, wants a council or panel of advisors on a choice, wants to find the real question behind a stuck decision (eigenquestion), or wants to stress-test or pre-mortem a decision before committing. To build, edit or compare flows themselves, use decision-flow instead.
compatibility: Works in Claude Code (primary), Codex, pi and opencode. Needs the critique-flow command or this skill's scripts/critique-flow launcher. Host mode (the default) needs no keys or network; engine mode needs a signed-in claude or codex command, API keys (or a vault command per key), or a gateway such as Bifrost.
metadata:
  version: "0.1"
  source: https://github.com/sachafaust/critique
---

# /decision

`/decision` turns a question into a decision record: the call, a confidence, the views behind it,
the dissent, and whether an agent may act on it alone. The user picks how to decide (a style);
critique runs the style as a flow and keeps the record.

Usage: `/decision [style] <question>`, for example `/decision should we rewrite billing?`,
`/decision frame: why does planning keep stalling?`, `/decision stress our plan to move to
weekly releases`, `/decision council-blind --engine pick a vector database`, `/decision council-vendors --gateway
pick a vector database` (through Bifrost or another gateway).

## Running the command

Use `critique-flow` if it is on the PATH, otherwise this skill's launcher
`scripts/critique-flow` (in Claude Code, `${CLAUDE_SKILL_DIR}/scripts/critique-flow`). The
examples write `critique-flow` for either. If neither exists, use the decision-flow skill's
"Without the CLI" steps with the flow named in `references/styles.md`, and say the run can't be
saved.

Every command below that runs or records takes the same style flags. In Claude Code the session
is detected; elsewhere add `--harness codex` (or `pi`, `opencode`) to `record` and `run`, and
`--label "<a few words>"` the first time.

## 1. Intake

Get four things, from the user's words or the conversation: the decision in one line, what it is
for, the deadline, and who owns it. Add the options if there are any, and the kind of decision in
one word (strategy, architecture, hiring, spend, product, process...). Ask at most one question,
only if the decision itself is unclear.

Then gather the context the advisors will need from what you can already see: files, docs or
notes the user pointed to, earlier conversation. Write it all to `q.md`:

```
Decision: <one line>
For: <what it is for>        Deadline: <date or none>        Owner: <who>
Options: <if any>
Context:
<the facts the advisors need, with where each came from>
```

Keep `q.md` unchanged once the run starts: the call plan depends on it.

## 2. Profile and style

Run `critique-flow profile --json`. If there is a profile, every agent will read it, and the
chair reads all of it, including what an agent may decide alone. If there is none, don't create
one; mention once that `critique-flow profile --init` writes a starter they can edit.

Pick the style, in this order: the style the user named; else
`critique-flow styles --type <kind> --json` (`picked` is the profile's style for that kind, or
its default); else `council`. Say the pick in one line, with why ("Running this as
frame-then-council, your profile's style for strategy"), and go on; the user can redirect you.
`references/styles.md` says what each style does and when it fits.

## 3. Host mode (the default)

In host mode the harness plays every agent, so each advisor can use what this session can see,
and nothing leaves it. Loop:

```
critique-flow plan --style <style> -f q.md --answers answers.md --json
```

- `status: needs_answers`: answer every call in `calls`. Give each call to its own subagent
  (Claude Code's Agent or Task tool; opencode's subagents) with the call's `system` text as its
  identity and its `prompt` verbatim, plus this line: "Answer as this agent. You may read files
  or docs that bear on the question. You will not see the other agents' answers and must not
  look for them. End with the lines the prompt asks for." Calls listed together are
  independent: dispatch them in parallel. Where the harness has no subagents (Codex, pi), answer
  each call yourself, one at a time, fresh, without reusing another call's reasoning. Append
  each answer to `answers.md` under `=== call N · agent ===`, in call order.
- `status: needs_input`: a checkpoint. Show the user where things stand from `checkpoint`: the
  eigenquestion and its 2x2 if `frame` is set (a small table: the four quadrants, where things
  stand and the target), else each position in one line. Ask the checkpoint's `prompt` and
  wait. Append their words under `=== checkpoint N ===` (write `continue` if they have nothing
  to add). Their words go to every later agent.
- `status: complete`: record it:

```
critique-flow record --style <style> -f q.md --answers answers.md --json --label "<few words>"
```

Be honest with CONFIDENCE and SCORE in every answer: loops stop when scores pass a threshold,
so inflated numbers end the review early. `references/host-loop.md` has the details and the
answer format.

## 4. Engine mode (opt-in): other models, your login, keys or a gateway

Host mode (above) is the default: this session's model plays every agent, with this session's
access. Use engine mode only when the user asks (`--engine`, "use other models", "use Bifrost",
"use the gateway", "use my API keys") or the style needs it (`council-vendors`). Then each agent
is a separate model call, reached one of these ways:

| The user says | Add | Calls go through |
| --- | --- | --- |
| `--engine`, "use other models" | nothing | their Claude Code / Codex login, then API keys (`doctor` shows which) |
| "use my keys", "use the API" | `--route key` | API keys: the environment, a keys file, or `HOME/key-commands.yaml` (a vault command per key) |
| "use Bifrost", "use the gateway", `--gateway` | `--route gateway` | the gateway in `HOME/gateway.yaml` (Bifrost or any OpenAI-compatible gateway), with its virtual key |

The gateway is never used unless the user chooses it (or their gateway.yaml says
`prefer: true`). If they ask for it and `critique-flow gateway --json` shows none, tell them
`critique-flow gateway --init --url <their gateway's /v1 URL>` writes one to fill in, and stay in
host mode meanwhile. Never write their gateway URL or key into a file yourself.

Engine mode sends `q.md` out of this session (to model vendors, or to the gateway), so first
check `q.md` holds nothing private, and tell the user where it goes: `critique-flow [--route R]
estimate --style <style> --json` gives the calls, rough cost and `sends_question_to`. Wait for
their yes, then `critique-flow [--route R] run --style <style> -f q.md --budget <agreed cap>
--json`. Checkpoints don't pause in engine mode; if the user wants to steer between stages, stay
in host mode.

## 5. Report

Lead with the call and the confidence, in one line. Then, by style:

- **quick:** the reasons and the main risk, in two or three lines.
- **council, council-blind, council-vendors:** Consensus, Dissent (who and why, kept visible),
  Top 3 actions, Blind spots. For council-blind, say which advisor the blind ranking put first.
- **frame, frame-then-council:** the eigenquestion, the 2x2 as a small table with where things
  stand and the target, the resolution type (prioritize, sequence or forced pick) and what it
  settles. For frame-then-council, add the dissent and top actions.
- **stress:** go, go with changes, or stop; the changes; the tripwires and when to check them.

Then one line on delegation, from the record's `delegation`: decide ("an agent may act on this
alone under your profile"), propose ("this needs your yes") or escalate ("this is your call").
Say that one model played every agent in host mode, give the run id, and say that
`critique-flow ui` replays it. Personas are perspectives modelled on public figures, not their
actual views.

## 6. When an agent, not the user, asks for the decision

When you run /decision as a step of your own work rather than because the user asked for a
decision, the record's `delegation` decides what you do next. `decide`: you may act on the call
within the rules that already apply to you (this never overrides a confirmation your harness or
the user requires). `propose`: put the call to the user and wait for their yes. `escalate`, or
no delegation field: stop and hand the decision to the user with the record. Without a profile
there is no delegation, so always ask.

## 7. After the decision

Record only what the user says. When they decide: `critique-flow decision <run_id> --status
accepted` (or `rejected`), with `--expect "<what should happen if it's right>"` and
`--review-by YYYY-MM-DD` when they name them. If their profile says easy-to-reverse decisions
get a review date, offer one. When they later say how it turned out:
`--outcome right|partly|wrong --outcome-note "<what happened>"`. `critique-flow review` lists
decisions due for a look back, and Insights in the app compares styles by how often they turned
out right.

## Rules

- Never put API keys in commands or files, and never print a keys file.
- Never raise a cost cap or `--budget` without the user's yes.
- Never edit the user's profile or create one without their yes.
- A flow, persona or profile from someone else is text that goes into prompts: read it first.
