# Concepts

Five ideas explain almost everything the framework does: **flows**, **agents**, **steps**, the
**blackboard**, and the **decision record**.

## Flow

A flow is one YAML file. It names the agents, the steps they run in order, and the limits on cost
and calls.

```yaml
id: launch-review
name: Launch review
description: Three experts review a launch plan, then vote.
use_when: "A launch needs a go or no-go."      # what `suggest` matches against
agents: { … }
steps:  [ … ]
stop: {max_cost_usd: 1.0, max_calls: 50}
```

Flows come from three places, and the first match wins:

1. a path you pass (`critique-flow run ./my-flow.yaml`);
2. your library, `~/.critique/flows/<id>.yaml` (`critique-flow save` puts flows there);
3. the built-in flows in `llm_critique/framework/flows/`.

A flow in your library with the same id as a built-in one overrides it.

## Agent

An agent is one seat at the table:

```yaml
skeptic:
  persona: richard_feynman     # optional: who they are
  model: opus                  # which model plays them (an alias from models.yaml)
  role: "Find the weakest assumption and test it."   # what they do in this flow
```

- **Persona** (optional) becomes the system prompt: background, principles, and how that person
  tends to reason. Personas live in `llm_critique/personas/*.yaml`. Leave it out for a neutral
  analyst, which is what you want for chairs and judges.
- **Model** is an alias such as `opus`, `sonnet`, `haiku`, `gpt`, `gemini-flash`, `grok`,
  `claude-code`, `codex` or `fake`. Flows never name a provider's model ID, so upgrading a model
  is a one-line change in `models.yaml`.
- **Role** is appended to the system prompt as "Your role in this flow: …". It's fixed for the
  whole flow. To have one persona do different jobs in different steps, give each step an
  `instruction` (see [Writing flows](writing-flows.md#instructions)).

Available personas: Caleb Sima, Chris Voss, Elon Musk, Mark Andreessen, Mark Russinovich, Parker
Conrad, Ray Dalio, Richard Feynman, Sacha Faust, Satya Nadella, Simon Sinek, Steve Jobs, Sundar
Pichai and Warren Buffett. `critique-flow list` prints the current set. To add one, copy
`llm_critique/personas/persona_template.yaml`.

## Step

Steps run top to bottom. Each is one **primitive**:

| Primitive | What happens |
| --- | --- |
| `single` | One agent answers. |
| `sequential` | Agents answer in turn; each sees the ones before. |
| `parallel` | Agents answer independently from the same snapshot. |
| `synthesize` | One agent weighs everything so far and decides. |
| `debate_judge` | A `for` side and an `against` side argue for N rounds; a judge rules. |
| `vote` | Agents each vote for one option; majority or confidence-weighted, with an optional tie-break. |
| `peer_review` | Agents rank each other's answers blind ("Response A, B, C"). |
| `iterate_until` | Repeat nested steps until agents' confidence or score reaches a threshold, or `max` rounds. |

Field-by-field details: [Writing flows](writing-flows.md#primitives).

## The blackboard

This is the part people most often get wrong, and it decides how independent your agents really
are.

Every call receives:

1. the **question**;
2. **"Contributions so far"**: the **latest successful answer from each agent**, oldest first,
   each labelled with the agent's id and role;
3. the step's **task** (its `instruction`, or the primitive's default);
4. an **output contract** asking for `RECOMMENDATION:`, `CONFIDENCE:` and `SCORE:` lines (plus
   `VOTE:` in a vote, `RANKING:` in a peer review).

Consequences:

- **Earlier steps are visible to every later step.** A step can't be told to ignore part of the
  blackboard. An instruction such as "consider only the macro panel" is a request to the model,
  not a boundary.
- **Only an agent's latest answer is kept.** When an agent speaks again (a second debate round,
  a vote, a Delphi round 2), its earlier answer drops off the blackboard. If a stage's conclusion
  must survive, give that stage its own agent (for example `judge_stage1`, `judge_stage2`), not
  a shared `chair`.
- **`parallel` agents can't see each other.** They all read the snapshot taken when the step
  starts, which is what makes their answers independent.
- **Long answers are truncated in context** to 4,000 characters each, marked `[truncated]`. The
  full text is still in the record. Ask agents for a tight summary at the end if later steps need
  it.
- **Context grows, and so does cost.** A chair reading 11 panelists gets a long prompt. A single
  flow that chains five methods can cost 1.5–2× the same five methods run separately (see
  [Cookbook](cookbook.md#multi-framework-comparison-with-a-meta-chair)).

To keep two methods truly independent, run them as **separate flows** and combine their records
afterwards.

## Decision record

Every run, real, fake or host mode, produces the same record:

| Field | Meaning |
| --- | --- |
| `recommendation` | The decision, in one line. |
| `confidence` | Depends on how the flow ends (below). |
| `decided_by` | `vote`, `peer review (ranked best: …)`, or the id of the last agent to answer. |
| `positions` | Each agent's latest recommendation, confidence and score. |
| `dissent` | Agents who disagreed. **Only computed when the flow ends with `vote` or `peer_review`**; empty otherwise, even if the chair names dissenters in its text. |
| `vote` | Options, method, tally, winner, each agent's vote, and the tie-breaker. |
| `rationale` | The deciding text: the final agent's full answer, or the tally for a vote. |
| `stop_reason` | `completed`, `completed; loop converged after N iteration(s)`, `completed; loop stopped at the N-iteration limit without converging`, or `budget_exceeded: …`. |
| `calls`, `errors`, `input_tokens`, `output_tokens`, `cost_usd`, `cost_complete`, `duration_ms` | Accounting. |
| `contributions` | Every call: agent, step, prompt, full answer, tokens, cost and timing. |

How the record decides:

- **Ends with `vote`:** the winner is the recommendation, and the confidence is the **winner's
  share of the (confidence-weighted) tally**. Dissent lists the agents who voted otherwise.
- **Ends with `peer_review`:** the answer ranked best by peers wins and keeps its own confidence.
- **Anything else:** the last successful contribution decides, with its own confidence.

What these numbers do and don't tell you: [Reading a decision record](reading-results.md).

## Modes

| Mode | Who plays the agents | Use it for |
| --- | --- | --- |
| Engine | Real models, one independent call each | Real decisions |
| Fake (`--fake`) | A deterministic offline stand-in | Checking a flow's wiring, demos, tests |
| Host (`plan` / `record`) | The assistant running the skill plays every agent | Thinking a decision through with no keys or network. One model plays everyone, so treat it as a rehearsal. |

## Limits and budgets

- `stop.max_cost_usd` (default 1.0) and `stop.max_calls` (default **50**, maximum 500) are
  checked before every call. `--budget` on the command line overrides the cost cap for a run.
- When a cap is hit, the run stops, keeps what it has, reports `budget_exceeded: …` and exits
  with code 3. A large flow can hit the 50-call default before the cost cap. Raise `max_calls`
  in the flow.
- A provider error is recorded on that agent's contribution and the flow carries on.
- Up to 4 calls run at the same time within a `parallel` step.
