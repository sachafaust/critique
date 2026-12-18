# Writing flows

The fastest way to a good flow is to copy a built-in flow that is close to what you want and
change it. This page covers the format, every primitive, and the mistakes that cost real runs.

## The loop

```bash
cp llm_critique/framework/flows/expert-panel-synthesis.yaml my-panel.yaml
$EDITOR my-panel.yaml
critique-flow validate my-panel.yaml            # problems, with their paths
critique-flow run my-panel.yaml -f q.txt --fake # wiring check, free
critique-flow estimate my-panel.yaml            # calls and rough cost
critique-flow save my-panel.yaml                # add to your library (--force to replace)
```

`critique-flow schema --json` prints the exact JSON schema, plus the primitives, personas and
models this install knows. The app's canvas editor writes the same YAML (see [The app](app.md)).

## Format

```yaml
id: launch-review               # 1-64 chars: lowercase letters, digits, - or _
name: Launch review
description: Three experts review a launch plan, then vote.
use_when: "A launch or release needs a go or no-go."   # used by `suggest`
tags: [launch, vote]
agents:
  skeptic:
    persona: richard_feynman    # optional
    model: sonnet               # alias from models.yaml
    role: "Find the weakest assumption and test it."
    temperature: 0.3            # optional; not sent to Anthropic models
    max_tokens: 2000            # optional
    frame: false                # optional: true asks for a decision frame (see below)
  operator: {model: gpt, role: "Judge whether the team can execute this."}
  chair: {model: opus, role: "Break ties on the merits."}
steps:
  - parallel: [skeptic, operator]
  - vote:
      agents: [skeptic, operator]
      options: [go, no-go, defer]
      method: confidence_weighted     # or majority
      tie_break: chair
stop: {max_cost_usd: 1.0, max_calls: 30}
```

Every agent named in a step must be defined under `agents`. Validation reports unknown agents,
personas, models and primitives, bad fields and bad ids, each with its path, for example
`steps[0].iterate_until.do[1].single: unknown agent 'ghost'`.

## Primitives

| Primitive | Fields | Short form | Calls |
| --- | --- | --- | --- |
| `single` | `agent`, `instruction` | `single: judge` | 1 |
| `sequential` | `agents`, `instruction` | `sequential: [a, b]` | one per agent |
| `parallel` | `agents`, `instruction` | `parallel: [a, b]` | one per agent |
| `synthesize` | `agent`, `instruction` | `synthesize: chair` | 1 |
| `debate_judge` | `for`, `against`, `judge`, `rounds` (1–5) | | (for + against) × rounds + 1 |
| `vote` | `agents`, `options` (2+), `method` (`majority` \| `confidence_weighted`), `tie_break` | | one per voter, + 1 if a tie is broken |
| `peer_review` | `agents` (reviewers), `of` (whose answers; default the reviewers), `instruction` | `peer_review: [a, b, c]` | one per reviewer |
| `checkpoint` | `prompt` | `checkpoint: "Right question? Say continue or correct it."` | 0 (pauses for the owner) |
| `iterate_until` | `do` (steps), `until` {`agents`, `field`: `confidence` \| `score`, `aggregate`: `mean` \| `min`, `gte`}, `max` (1–10) | | up to `max` × the nested calls |

Notes:

- **A `vote` makes new calls.** Each voter is asked again, with the options, and answers with a
  `VOTE:` line. A `parallel` analysis followed by a `vote` of the same 11 agents is 22 calls.
- **`iterate_until` checks after each round.** It reads the latest `confidence` or `score` of the
  named agents. With `aggregate: min`, every agent must clear the bar, which is the right choice
  for red teams.
- **A `checkpoint` pauses for the owner.** It carries on by itself in `run` and the app, asks at
  the terminal with `run --pause`, and stops host mode with `needs_input`. The owner's words reach
  every later agent. See [Checkpoints](decision-skill.md#checkpoints).
- **Ending matters.** End on `vote`, `peer_review`, `synthesize`, or a `debate_judge`
  (its judge's ruling is the last answer). See [Concepts](concepts.md#decision-record).

## Decision frames

Set `frame: true` on an agent to ask it for a decision frame as well as its recommendation: the
eigenquestion (the one question whose answer settles most of the others, written as two real
alternatives, "A vs B"), a 2x2 with a short name for each quadrant, where things stand today,
where the resolution heads, the resolution itself (prioritize one pole with a guardrail,
sequence them, or force a pick with a clock) and the downstream decisions it settles. A
gatekeeper can also report a scope check and the tests it ran. The exact lines are in the
skill's [flow format reference](../../llm_critique/framework/skill/decision-flow/references/flow-format.md#decision-frames).

The engine parses those lines into `frame` on each contribution and on the record, the CLI
prints the 2x2, and the app draws it in the conversation, in Stages and on the decision card.
Only agents with `frame: true` are asked for one; the others still see earlier frames in their
context. The editor has an "Ask for a decision frame" box on each agent.

## Instructions

Each step can carry an `instruction` that replaces the primitive's default task. That lets one
set of persona agents play different parts in different steps:

```yaml
steps:
  - parallel:
      agents: [buffett, dalio, feynman]
      instruction: >
        Pre-mortem: it is 2031 and this decision was a disaster. Tell the most likely story
        of what went wrong.
  - synthesize:
      agent: chair
      instruction: Rank the failure modes by likelihood times impact.
```

Defaults when there is no instruction:

| Primitive | Default task |
| --- | --- |
| `single` | Analyze the question and give your recommendation. |
| `sequential` | Build on the analyses above and give your recommendation. |
| `parallel` | Give your independent analysis. Do not assume the other agents agree with you. |
| `synthesize` | Combine the analyses above into one decision. Say where the agents agree, where they disagree and why you side as you do. |
| `vote` | Vote for exactly one option and explain why. (fixed) |

`debate_judge` writes its own for/against/judge tasks.

## Design guidance

- **Three to six sharp, different roles** beat eleven similar ones. Overlapping roles add cost,
  not insight. If you do want a big panel, give each persona a distinct *lens* in its role
  (value, macro, evidence, adoption, psychology, …).
- **Neutral chairs and judges.** Leave `persona` out for the agent that decides.
- **Mix vendors when independence matters.** Agents on one model tend to converge, often to the
  same numbers in nearly the same words. If you only have one login, use adversarial methods
  (debate, red team) to force disagreement.
- **Give each stage its own decider** when a flow has several stages, because only an agent's
  latest answer stays on the blackboard.
- **Ask for what you will use.** If you want sizing, risks and signals, say so in the question
  or the chair's instruction.
- **Raise `max_calls` for big flows.** The default is 50.

## YAML gotchas

**Commas inside flow-style mappings.** This breaks:

```yaml
musk: {persona: elon_musk, model: opus, role: Analyze cost, speed and risk.}
```

YAML reads `speed and risk.` as a new key, and validation reports
`flow.agents.musk.speed and risk.: Extra inputs are not permitted`. Quote the role:

```yaml
musk: {persona: elon_musk, model: opus, role: "Analyze cost, speed and risk."}
```

**Colons in unquoted strings.** `role: Blue team: propose the plan` fails for the same reason.
Quote it.

**`for` in `debate_judge`.** Write it as `for:`. The engine maps it internally; don't write
`for_`.

**Generating flows from code.** `yaml.safe_dump(flow, sort_keys=False)` produces valid flows
with all quoting handled. The [examples](../../examples/flows/) were generated that way.
