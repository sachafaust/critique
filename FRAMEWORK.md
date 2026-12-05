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

# Run for real: Claude models use your Claude Code login if you have it, otherwise the keys in
# models.yaml such as ANTHROPIC_API_KEY, read from your shell or from /dev-keys
python -m llm_critique.framework run expert-panel-synthesis -q "Should we raise prices 10%?"

# Run several flows on the same question and compare them
python -m llm_critique.framework compare design-debate,panel-vote,f3ead-cycle --fake -q "..."

# See the runs saved on this machine
python -m llm_critique.framework history

# Open the app in your browser
python -m llm_critique.framework ui

# Install the decision-flow skill for Claude Code and Codex
python -m llm_critique.framework install-skill
```

After `pip install -e .` the same commands are available as `critique-flow ...`.

Useful run options: `--model ALIAS` (one model for every agent), `--agent-model judge=opus`
(per agent), `--budget 0.50` (cost cap for this run), `--json` (print the decision record as
JSON), `--events run.jsonl` (save the event log).

## The app

`critique-flow ui` starts a small local web server (Python standard library only) on
http://127.0.0.1:8765 and opens it in your browser. It has five areas.

- **Ask:** type the decision you face in the box under the heading. The app suggests the flows that fit it best (each shown
  as a small diagram with its agents, calls and cost), and with a live model it can draft a
  custom flow that you refine by chatting. From any suggestion you can **Rehearse free** with
  the fake model, **Run live**, or open it on the canvas. Below are your recent decisions as cards: the question, the answer
  it came to, and buttons to replay the agents' conversation or ask it again.
- **Library:** every flow, built-in and your own, with its "use when" line. Open one to edit it.
- **Canvas editor:** the flow is laid out automatically as a diagram (loops are drawn as
  frames). Each agent shows as an avatar chip, and each step says what its agents read
  (the question, everyone so far, or the anonymous answers they review). Click a step or agent
  to edit it in the inspector, add steps from the palette, and see validation problems and the
  call and cost estimate as you go. The YAML tab shows exactly what will be saved.
  **▶ Run and watch** is the first button in the toolbar. Under the canvas, **Runs of this
  flow** lists its runs, each opening its replay, and the canvas can paint the last run on the
  diagram: each agent's answer and confidence, who agreed with the final decision, vote counts
  and peer ranks. Selecting a step shows what it did last time, with a link that replays just
  that step.
- **Replay:** every run opens as a visual replay. The diagram lights up step by step, with
  animated links from the agents being read to the agent reading them, and next
  to it is the whole conversation as chat bubbles: who spoke (persona and model), what each
  agent saw (click a context chip to jump to the message it came from), what it said, and the
  outcome of each step (vote tallies, loop rounds, the judge's ruling, the final decision).
  "What it was asked" on a bubble shows the full prompt. An agent's name inside a message
  links to what that agent said, and a reviewer's "Response B" shows whose answer B was.
  Blind peer reviews sit in the middle of the conversation with the ranking each reviewer gave,
  followed by a card with the combined ranking and every ballot. Switch from **Conversation**
  to **Stages** to see each step as one card, with every agent's answer a tab away or all of
  them side by side, then the decision. Play it turn by turn or in real time
  at 1 to 8x, scrub the timeline (one lane per agent), or follow a run while it is still going.
  You can rate the decision and mark it right or wrong afterwards.
- **Runs:** every run on this machine, newest first, with search, a filter by flow and a
  switch to hide rehearsals. Each one opens its replay.
- **Notebook:** your decisions over time. Each question groups its runs, with a chart of
  confidence per run, a table of runs, and a side-by-side compare. **Insights** sums up cost,
  calls, time and feedback by flow, model and agent (rehearsals are left out unless you ask).

Rehearsals with the fake model take simulated thinking time in the app so the replay has
something to show; the CLI fake model stays instant.

### Local history

Every run is saved as one JSON file under `CRITIQUE_HOME` (default `~/.critique`, or
`--home`), in `runs/<run_id>.json`, with the full conversation, prompts, timings and cost.
`critique-flow history` lists them, and `--no-save` skips saving a run. Nothing leaves your
machine except the calls to the model providers you configure.

Saved flows go to `~/.critique/flows/<id>.yaml` (change with `--flows-dir`). If you saved flows
in `./flows` with an earlier version, move them there or pass `--flows-dir flows`. A saved flow
with the same id as a built-in example overrides it.

## Claude Code and Codex skill

`critique-flow install-skill` installs a `decision-flow` skill, so Claude Code and Codex can run
decision flows for you when you ask things like "should we...", "red-team this plan" or "get a
few expert views on this". The skill is one folder in the open Agent Skills format, shared by
both tools:

| Where | Command | Folder |
| --- | --- | --- |
| Claude Code and Codex | `install-skill` | `~/.claude/skills/decision-flow` and `~/.agents/skills/decision-flow` |
| One tool | `install-skill --target claude` (or `codex`) | as above |
| This project only | `install-skill --scope project` | `.claude/skills/` and `.agents/skills/` here |
| Codex builds that read `~/.codex/skills` | `install-skill --target codex --dest ~/.codex/skills` | that folder |
| claude.ai | `install-skill --zip dist/` then upload the zip under Settings > Capabilities > Skills | |

In Claude Code, start a new session and type `/decision-flow`, or just ask. In Codex, restart it,
check `/skills`, and use `$decision-flow`. Reinstalling moves the previous copy to
`~/.critique/skill-backups/`. `--link` symlinks to the package instead of copying, so edits to
the skill in the repo show up at once.

A copied install includes `scripts/critique-flow`, which runs this checkout with the same Python,
so the skill works from a plain virtual environment without `pip install -e .`.

The skill runs flows in one of two modes:

- **Engine mode:** the skill checks setup (`doctor`), suggests flows for the question
  (`suggest`), shows the calls, cost and providers (`estimate`), asks you before spending, then
  runs the flow with real models (`run --budget`). Different vendors give independent views.
  In Codex, the command needs network access approved.
- **Host mode:** no keys, no network. The assistant plays every agent itself: `plan` gives it the
  next calls (each with the exact persona prompt and the context that agent may see), it answers
  them, and `record` builds the decision record with the same vote tallies and loop thresholds
  as a real run. The record says `mode: host`, because one model played every agent: good for
  rehearsing a flow or thinking a decision through, weaker than engine mode for real dissent.
  On claude.ai, where the command isn't available, the skill runs the flow by hand from the
  bundled flows and personas.

Runs from the skill are saved to the same local history, so `critique-flow ui` replays them.

Commands the skill uses, all with `--json`:

| Command | Purpose |
| --- | --- |
| `doctor` | Python, the data folder, which models have keys and SDKs (never the key values), whether the skill is installed |
| `suggest -f q.txt` | the flows that fit a question, with a reason each |
| `estimate FLOW` | min and max calls, rough cost, models, providers the question goes to, missing keys |
| `validate FILE` | problems with their paths, such as `steps[0].single: unknown agent 'ghost'` |
| `schema` | the flow JSON schema, primitives, personas and models, for drafting flows |
| `save FILE` | validate a flow and add it to `~/.critique/flows` (`--force` to replace) |
| `plan FLOW -f q.txt --answers answers.md` | host mode: the next calls to answer |
| `record FLOW -f q.txt --answers answers.md` | host mode: the decision record, saved to history |

Exit codes: 0 ok, 2 invalid flow or input, 3 stopped by the budget or call limit (the record is
still printed), 4 a model has neither an API key nor a login to run on, 5 host mode still needs answers.

## Running on your Claude Code or Codex login

You don't need API keys for the models your own tools already sign in to:

- **Claude models** (sonnet, opus, haiku) run through `claude -p` on your Claude Code login when
  the `claude` command is installed.
- **OpenAI models** (gpt) run through `codex exec` on your Codex login when the `codex` command is
  installed.
- **Everything else** (gemini-flash, grok, any OpenAI-compatible model) still needs its API key.

So a flow whose agents all use Claude models runs with no configuration once you're signed in to
Claude Code. To run any flow entirely on one login, override every agent's model:

```bash
python -m llm_critique.framework run design-debate --model claude-code -q "..."
python -m llm_critique.framework run design-debate --model codex -q "..."
```

`claude-code` and `codex` are aliases in models.yaml for "whatever model that tool uses by
default". Each call runs the command with no tools, no MCP servers and no saved session, in an
empty temporary folder, with the persona as the system prompt and the prompt on stdin. Codex runs
with a read-only sandbox.

`CRITIQUE_ROUTE` chooses between a login and a key when both are there:

| Value | Behaviour |
| --- | --- |
| `account` (default) | use the login when the command is installed, otherwise the key |
| `key` | use the key when it's set, otherwise the login |
| `off` | keys only, never the logins |

`CRITIQUE_CLAUDE_BIN` and `CRITIQUE_CODEX_BIN` point to the commands when they aren't on your
PATH. `CRITIQUE_CLI_TIMEOUT` sets the time limit for one call, 600 seconds by default.

Calls on a login count against that plan's usage, not an API bill. The cost in the decision
record is what the same tokens would cost on the API: Claude Code reports that figure itself, and
for Codex it's worked out from the prices in models.yaml. The replay shows "via your Claude Code
login" or "via your Codex login" on each agent's outcome.

### Keys files

Keys are also read from files, so you don't have to export them in every shell. Each of these
that exists is read, and the first value found for a name wins:

1. the file or folder in `$CRITIQUE_KEYS`
2. `~/.critique/keys.env`
3. `~/dev-keys`, then `~/.dev-keys`
4. `/dev-keys`

Each can be a file of `NAME=value` lines (`export NAME=value` and quotes are fine, `#` starts a
comment) or a folder holding either `.env` files or one file per key, named for the key
(`ANTHROPIC_API_KEY` or `ANTHROPIC_API_KEY.txt`) with the value inside. Only names ending in
`_API_KEY`, or named as a key in models.yaml, are loaded, so a keys file can't change `PATH` or
anything else. A variable already set in your shell wins over a file. Keys loaded from files are
not passed on to `claude` or `codex`, so those keep using your login. `CRITIQUE_KEYS=off` turns
keys files off.

`doctor` shows how each model will run (`via your Claude Code login`, `via ANTHROPIC_API_KEY`,
or what's missing), where `claude` and `codex` were found, and which keys files were read, by
name only, never the values.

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
| `peer_review` | Each agent reviews the latest answers without knowing who wrote which ("Response A, B, C") and ranks them; ranks are averaged. A flow ending on it goes with the answer ranked best. | `agents` (reviewers), `of` (whose answers, default the reviewers), `instruction`. Short form: `peer_review: [a, b, c]` |
| `vote` | Agents vote on fixed options; optional tie-break agent. | `agents`, `options` (2 or more), `method` (majority or confidence_weighted), `tie_break` |
| `iterate_until` | Repeat nested steps until agents reach a threshold, or `max` times. | `do` (steps), `until` (`agents`, `field` confidence or score, `aggregate` mean or min, `gte`), `max` (1 to 10) |

The **Council with blind peer review** flow (`council`) shows the pattern popularised by
Andrej Karpathy's llm-council: three models from different vendors answer on their own, each
ranks all three answers blind, and a chair writes the final answer from the answers, the reviews
and the ranking. Later steps see each agent's answer and its review side by side, with the
label mapping, so the chair knows which answer was ranked best.

### The decision record

The record comes from the vote when the flow ends with one (winner, vote share as confidence,
dissenting agents), from the peer ranking when it ends with a `peer_review`, and otherwise
from the last successful contribution. A flow with a peer review also keeps the ranking: each
agent's average place, first places and every reviewer's order. It also holds every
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
test also round-trips every flow through the UI's JavaScript model and layout. If the `jsdom`
package is available to Node (`npm install jsdom` somewhere on `NODE_PATH`), a smoke test
drives every screen of the app against a running server; otherwise it is skipped. The skill
tests check its files against the Agent Skills format, install it into a temporary home, and
play every built-in flow in host mode.

## Current limits

- The Anthropic, OpenAI, OpenAI-compatible and Google adapters are written against the
  providers' current SDKs but have not yet been exercised against the live APIs.
- Running on a Claude Code or Codex login is tested with stand-in commands that mimic their
  output, not yet against the real `claude` and `codex` commands. The flags come from
  `claude --help` and Codex's non-interactive docs; if a release changes them, `doctor` still
  shows the route and a failing call is recorded as that agent's error.
- Flows run steps one after another; branching on a result is not a primitive yet.
- The skill has been checked against the Agent Skills format and in automated tests, not yet
  inside a live Claude Code or Codex session. Codex has moved its user skills folder between
  releases; if `$decision-flow` doesn't appear, install with `--dest ~/.codex/skills`.
