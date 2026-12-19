# Decision flow framework

Put a hard decision in front of a panel of AI experts and get back a decision you can inspect:
a recommendation, a confidence, who decided, every expert's position, the dissent, and what it
cost.

```
 your question ──▶  a FLOW (YAML)                                   ──▶  DECISION RECORD
                    agents: persona + model + role                       recommendation
                    steps:  parallel → debate → vote → synthesize …      confidence, decided by
                    stop:   cost cap, call cap                           positions, dissent
                                                                         calls, tokens, cost
                                                                         full conversation (replayable)
```

You can run a flow from the command line (`critique-flow`), from a browser app
(`critique-flow ui`), or by asking Claude Code, Codex, pi or opencode through the `/decision` and
`decision-flow` skills. Every run is saved with the session that made it, can be accepted,
reviewed and audited, exported as an OpenTelemetry trace, and backed up.

## Start here

| If you want to… | Read |
| --- | --- |
| Run your first decision in five minutes | [Getting started](getting-started.md) |
| Understand flows, agents, steps and the shared blackboard | [Concepts](concepts.md) |
| Pick a decision method (debate, red team, Delphi, pre-mortem, …) | [Cookbook of decision patterns](cookbook.md) |
| Write or edit your own flow | [Writing flows](writing-flows.md) |
| Know what a confidence of 0.91 actually means | [Reading a decision record](reading-results.md) |
| Use your Claude Code / Codex login, API keys, or a new model | [Models, logins and keys](models-and-accounts.md) |
| Look up a command or flag | [CLI reference](cli-reference.md) |
| Use the browser app: every screen, from asking to replay and the Sessions dashboard | [The app](app.md) |
| Make a decision with `/decision`: styles, your profile, checkpoints, delegation | [The /decision skill](decision-skill.md) |
| Build and compare flows from Claude Code, Codex, pi or opencode | [The decision-flow skill](skill.md) |
| Review decisions by session, audit them, send traces, back up | [Sessions, audit, telemetry and backups](audit-and-telemetry.md) |
| Fix something that went wrong | [Troubleshooting](troubleshooting.md) |
| Change the engine, add a primitive, run the tests | [Development](development.md) |

What changed and when: [CHANGELOG](../../CHANGELOG.md).

## The shortest possible tour

```bash
# set up: a Python 3.10+ .venv, install, and a free rehearsal
./scripts/setup.sh && source .venv/bin/activate

# what's available
critique-flow list

# which flows fit my question?
echo "Should we move auth to passkeys this quarter?" > q.txt
critique-flow suggest -f q.txt

# rehearse for free with the offline fake model
critique-flow run design-debate -f q.txt --fake

# see what a real run will cost, then run it
critique-flow estimate design-debate
critique-flow run design-debate -f q.txt --budget 2

# replay it in the browser
critique-flow ui
```

If `critique-flow` isn't on your PATH, use `python -m llm_critique.framework` from the repo
(with its virtual environment active), or the launcher the skill installs at
`~/.claude/skills/decision-flow/scripts/critique-flow`.

## What it is good for, and what it is not

Good for: strategic and design decisions, go/no-go calls, stress-testing a plan, surfacing the
strongest counter-argument, and comparing how different decision methods treat the same question.

Not for: factual lookups, anything that needs live data the models don't have (prices, today's
news), or routine code review. Agents reason from what the model knows; they don't browse.

Personas are perspectives modelled on public figures from public material. They are not those
people's views, and a record should never be quoted as if it were.
