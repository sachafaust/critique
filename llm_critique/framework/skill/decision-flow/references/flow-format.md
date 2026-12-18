# Flow format

A flow is one YAML file. `critique-flow schema --json` prints the exact JSON schema, the
primitives and the persona and model names this install knows.

```yaml
id: launch-review               # 1-64 lowercase letters, digits, - or _
name: Launch review
description: Three experts review a launch plan, then vote.
use_when: "A launch or release needs a go or no-go."   # used by `suggest`
tags: [launch, vote]
agents:
  skeptic:
    persona: richard_feynman    # optional; a persona key (see `critique-flow list`)
    model: sonnet               # a model alias (see `critique-flow list`)
    role: "Find the weakest assumption and test it."
    temperature: 0.3            # optional
    max_tokens: 2000            # optional
    frame: true                 # optional: also write a decision frame (eigenquestion + 2x2)
  operator: {model: gpt, role: "Judge whether the team can execute this."}
  customer: {model: gemini-flash, role: "Speak for the customer."}
  chair: {model: opus, role: "Break ties on the merits."}
steps:
  - parallel: [skeptic, operator, customer]
  - vote:
      agents: [skeptic, operator, customer]
      options: [go, no-go, defer]
      method: confidence_weighted     # or majority
      tie_break: chair
stop: {max_cost_usd: 1.0, max_calls: 30}
```

Every agent named in a step must be defined under `agents`. Steps run top to bottom.

## Primitives

| Primitive | What it does | Fields |
| --- | --- | --- |
| `single` | One agent answers. | `agent`, `instruction`. Short form: `single: judge` |
| `sequential` | Agents answer in order, each seeing the ones before. | `agents`, `instruction`. Short form: `sequential: [a, b]` |
| `parallel` | Agents answer at once from the same context. | `agents`, `instruction`. Short form: `parallel: [a, b]` |
| `synthesize` | One agent weighs every contribution and decides. | `agent`, `instruction`. Short form: `synthesize: judge` |
| `debate_judge` | The `for` and `against` sides argue for N rounds, then a judge decides. | `for`, `against`, `judge`, `rounds` (1 to 5) |
| `vote` | Agents vote on fixed options, with an optional tie-break agent. | `agents`, `options` (2 or more), `method` (majority or confidence_weighted), `tie_break` |
| `peer_review` | Each agent reviews the latest answers of the others, shown as Response A, B, C so it can't tell who wrote which, and ranks them; the ranks are averaged. Later steps see each review with who was who. | `agents` (reviewers), `of` (whose answers; default the reviewers), `instruction`. Short form: `peer_review: [a, b, c]` |
| `iterate_until` | Repeat nested steps until agents reach a threshold, or `max` times. | `do` (steps), `until` (`agents`, `field` confidence or score, `aggregate` mean or min, `gte`), `max` (1 to 10) |
| `checkpoint` | Pause for the decision owner between stages. In host mode the skill shows them where things stand and their words go to every later agent; in engine runs it carries on by itself (`run --pause` asks at the terminal). Makes no call. | `prompt` (what to ask). Short form: `checkpoint: "Is this the real tradeoff?"` |

## Decision frames

An agent with `frame: true` is also asked for a decision frame, in lines the engine reads:

```
EIGENQUESTION: Consistency vs Comprehensiveness
AXIS_X: Uneven | Consistent
AXIS_Y: Narrow | Comprehensive          (leave out for a one-dimensional frame)
QUADRANTS: <top left> | <top right> | <bottom left> | <bottom right>
CURRENT: top left                       (where things stand today)
TARGET: top right                       (where the resolution heads)
RESOLUTION: sequence: <one line>        (prioritize, sequence or forced pick)
CASCADE: <downstream decision>; <another>
SCOPE: in: <why>                        (optional: is this worth framing at all?)
GATES: orthogonal pass, cascade fail    (optional: the tests a gatekeeper ran)
```

Each contribution gets a `frame`, and the record's `frame` is the latest one with an
eigenquestion, plus the latest `GATES` and `SCOPE` if it had none. The app draws it as a 2x2.
The built-in `eigenquestion-*` flows show four ways to find one. In host mode, write these
lines in your answer like any other structured line.

## Good flows

- Three to six agents with sharp, different roles. Overlapping roles add cost, not insight.
- Mix model vendors when independent views matter; a single vendor tends to agree with itself.
- End with a step that decides: `vote`, `synthesize`, or the judge of `debate_judge`. A flow that
  ends on `peer_review` goes with the answer ranked best.
- For independent views checked by each other, use `parallel`, then `peer_review` on the same
  agents, then `synthesize` (the built-in `council` flow).
- Keep `stop.max_cost_usd` modest; `critique-flow estimate <file> --json` shows the call count
  and a rough cost before anything runs.
- Use `iterate_until` for drafting and red-teaming: a proposer revises until critics score it
  high enough.
- Give a step an `instruction` to make the same persona agents do different jobs in different
  steps (pre-mortem, red-team attack, Delphi round 2).
- Only each agent's latest answer stays in the shared context. In a multi-stage flow, give each
  stage its own judge or chair so its conclusion isn't overwritten.
- `stop.max_calls` defaults to 50. A vote after a parallel step asks every voter again, so 11
  voters cost 22 calls. Raise `max_calls` for big panels.
- Real runs often cost 2–4 times the estimate. Leave budget headroom.

## YAML gotchas

- Quote any role or instruction that contains a comma or a colon. In
  `{persona: elon_musk, model: opus, role: Analyze cost, speed and risk.}` YAML reads
  `speed and risk.` as a new key, and validation reports "Extra inputs are not permitted".
  Write `role: "Analyze cost, speed and risk."`.
- Write `for:` (not `for_`) in `debate_judge`.

## Example: red team until the plan holds

```yaml
id: plan-red-team
name: Plan red team
description: A planner revises until two attackers can't break the plan.
agents:
  planner: {model: sonnet, role: "Propose and revise the plan."}
  attacker: {persona: caleb_sima, model: gpt, role: "Break the plan. SCORE is how well it holds."}
  auditor: {model: gemini-flash, role: "Check the plan against its constraints. SCORE as above."}
steps:
  - iterate_until:
      max: 3
      until: {agents: [attacker, auditor], field: score, aggregate: min, gte: 0.75}
      do:
        - single: planner
        - parallel: [attacker, auditor]
  - synthesize: planner
stop: {max_cost_usd: 1.5}
```
