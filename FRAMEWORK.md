# Decision flow framework

The decision flow framework turns critique into a configurable decision engine. A **flow** is a
YAML file that names a set of **agents** (persona + model + role) and arranges them into **steps**
built from a small vocabulary of **primitives** (single, sequential, parallel, synthesize,
debate_judge, vote, iterate_until). Every run produces the same **decision record**: a
recommendation, a confidence, who decided, every position, any dissent, cost and the full event log.

The framework lives in `llm_critique/framework/` and runs alongside the existing `llm-critique`
command, which is unchanged.

## Quick start

The framework needs Python 3.9 or later with pydantic and PyYAML. For the builder and the fake
model, that is all:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pydantic pyyaml
# add these to run real models:
pip install anthropic openai google-generativeai
```

Then, with the virtual environment active:

```bash
# See flows, personas, models and primitives
python -m llm_critique.framework list

# Check a flow and get a call and cost estimate without running it
python -m llm_critique.framework validate panel-vote

# Run a flow offline with the deterministic fake model (no API keys, no cost)
python -m llm_critique.framework run design-debate --fake -q "Should we move auth to passkeys?"

# Run for real (needs the provider keys named in models.yaml, such as ANTHROPIC_API_KEY)
python -m llm_critique.framework run expert-panel-synthesis -q "Should we raise prices 10%?"

# Run several flows on the same question and compare them
python -m llm_critique.framework compare design-debate,panel-vote,f3ead-cycle --fake -q "..."

# Open the flow builder in your browser
python -m llm_critique.framework ui
```

After `pip install -e .` the same commands are available as `critique-flow ...`.

Useful run options: `--model ALIAS` (one model for every agent), `--agent-model judge=opus`
(per agent), `--budget 0.50` (cost cap for this run), `--json` (print the decision record as
JSON), `--events run.jsonl` (save the event log).

## The flow builder

`critique-flow ui` starts a small local web server (Python standard library only) on
http://127.0.0.1:8765 and opens it in your browser.

- **Flow panel:** id, name, description, and the stop limits (max cost, max calls).
- **Agents:** add agents and pick a persona (or none), a model and the role this agent plays.
  Renaming an agent updates every step that uses it.
- **Steps:** add steps from the primitive list. Each primitive shows the fields it needs: agent
  pickers, ordered agent lists, options, rounds, and nested steps for loops.
- **Diagram:** a live diagram of the flow, with loop boxes for `iterate_until`. During a run,
  agents light up as they work and turn green when done or red on error.
- **YAML:** the exact YAML the builder will save. You can also paste YAML and apply it.
- **Run:** ask a question and run the flow, with the fake model or real models. You get a live
  event log and the decision record.

Every change is validated on the server as you edit, with the call and cost estimate shown under
the diagram. **Save** writes the flow to `./flows/<id>.yaml` (change with `--flows-dir`). A saved
flow with the same id as a built-in example overrides it.

## Flow format

```yaml
id: f3ead-cycle                 # lowercase letters, digits, - or _
name: F3EAD cycle
description: Find, Fix, Finish, Exploit, Analyze, repeated until confident.
tags: [security, intelligence]
agents:
  find: {model: haiku, role: "Find: identify the problem and the signals."}
  analyze:
    persona: sacha_faust        # any file in llm_critique/personas (optional)
    model: opus                 # alias from models.yaml
    role: "Test the reasoning. CONFIDENCE is how ready this is to act on."
    temperature: 0.3            # optional
    max_tokens: 2000            # optional
  disseminate: {model: sonnet, role: "Write a short decision brief."}
steps:
  - iterate_until:
      max: 3
      until: {agents: [analyze], field: confidence, gte: 0.8}
      do:
        - sequential: [find, analyze]
  - single: disseminate
stop: {max_cost_usd: 2.0, max_calls: 50}
```

Flows are validated before anything runs: unknown primitives, agents, personas or models, bad
fields and bad ids are all reported with their path (for example
`steps[0].iterate_until.do[1].single: unknown agent 'ghost'`).

### How agents share context

Every call sees the question and the latest successful answer from each agent so far (a shared
blackboard). Agents in a `parallel` step all see the same snapshot taken when the step starts.
Each agent is asked to end with `RECOMMENDATION:`, `CONFIDENCE:` and `SCORE:` lines (and `VOTE:`
in a vote), which the engine parses. Confidence can be written as 0.8, 80 or 80%.

### Primitives

| Primitive | What it does | Fields |
| --- | --- | --- |
| `single` | One agent answers. | `agent`, `instruction` (optional). Short form: `single: judge` |
| `sequential` | Agents answer in order, each seeing the ones before. | `agents`, `instruction`. Short form: `sequential: [a, b]` |
| `parallel` | Agents answer at the same time from the same context. | `agents`, `instruction`. Short form: `parallel: [a, b]` |
| `synthesize` | One agent weighs every contribution and decides. | `agent`, `instruction`. Short form: `synthesize: judge` |
| `debate_judge` | The `for` side and the `against` side argue for N rounds, then a judge decides. | `for`, `against`, `judge`, `rounds` (1 to 5) |
| `vote` | Agents vote on fixed options; optional tie-break agent. | `agents`, `options` (2 or more), `method` (majority or confidence_weighted), `tie_break` |
| `iterate_until` | Repeat nested steps until agents reach a threshold, or `max` times. | `do` (steps), `until` (`agents`, `field` confidence or score, `aggregate` mean or min, `gte`), `max` (1 to 10) |

### The decision record

The record comes from the vote when the flow ends with one (winner, vote share as confidence,
dissenting agents), and otherwise from the last successful contribution. It also holds every
agent's position, the rationale, iterations, stop reason, calls, errors, tokens, cost (marked
incomplete when a model's price is unknown), duration and every contribution.

### Budgets and errors

The engine checks the cost cap and the call cap before every model call. When a cap is hit the
run stops, keeps what it has and reports `budget_exceeded: ...` as the stop reason. A provider
error is recorded on that agent's contribution and the flow carries on.

## Models

`llm_critique/framework/models.yaml` maps aliases (sonnet, opus, haiku, gpt, gemini-flash, grok,
fake) to providers, API ids, key variables and prices. Flows refer only to aliases, so a model
upgrade is a one-line change. Pass `--models path/to/models.yaml` to use your own registry.

The prices in the file were checked against each provider's published rates on 2026-11-30 and
will drift, so re-check them before relying on cost numbers. A null price means unknown: runs
still work, and the cost in the record is marked incomplete. Temperature is not sent to the
Anthropic models, because Anthropic's current API version rejects it.

## Adding a primitive

Primitives are Python functions registered with a decorator. The builder UI picks up new
primitives automatically, because it builds each step editor from the arguments model.

```python
from pydantic import Field
from llm_critique.framework.primitives import Args, _kind, primitive

class RedTeamArgs(Args):
    attacker: str = Field(json_schema_extra=_kind("agent"))
    defenders: list = Field(min_length=1, json_schema_extra=_kind("agents"))

@primitive(
    "red_team",
    "An attacker probes, then each defender responds.",
    RedTeamArgs,
    agent_refs=lambda a: [a.attacker, *a.defenders],
    estimate_calls=lambda a, children: 1 + len(a.defenders),
)
async def _red_team(ctx, step):
    await ctx.call(step.args.attacker, "Find the weakest point in the proposal.", step)
    for defender in step.args.defenders:
        await ctx.call(defender, "Respond to the attack.", step)
```

Field kinds the UI understands: `agent`, `agents`, `text`, `int`, `float`, `choice`, `options`,
`until` and `steps`.

## Security of the local UI

The builder is meant for your own machine. The server listens on 127.0.0.1 by default and:

- rejects requests whose Host header is not a loopback name (blocks DNS rebinding);
- accepts POSTs only as JSON and only from its own origin, with a 1 MB body limit;
- serves a fixed list of static files with a strict Content-Security-Policy and no framing;
- only saves flows with safe ids, into the flows directory;
- never accepts API keys from the browser: keys come from environment variables only.

All text from models and personas is inserted into the page as text, never as HTML.

## Testing

```bash
pytest tests/framework
```

Everything runs offline with the fake model and scripted providers. When Node is installed, a
smoke test also drives the builder's JavaScript against a running server.

## Current limits

- The Anthropic, OpenAI, OpenAI-compatible and Google adapters are written against the
  providers' current SDKs but have not yet been exercised against the live APIs.
- Runs started from the UI are kept in memory only (the last 50) and are lost on restart.
- Flows run steps one after another; branching on a result is not a primitive yet.
