# Development

## Layout

```
llm_critique/framework/
  __main__.py, cli.py    the critique-flow command
  spec.py                flow schema, loading, validation, estimates
  engine.py              RunContext, the blackboard, budgets, building the decision record
  primitives.py          single, sequential, parallel, synthesize, debate_judge, vote,
                         peer_review, iterate_until, checkpoint (registered with @primitive)
  prompts.py             system and user prompt assembly, the output contracts
  providers.py           anthropic, openai, openai_compatible, google, claude_code, codex, fake
  models.py, models.yaml model registry
  personas.py            loads llm_critique/personas/*.yaml
  keys.py                keys files and key commands (names only, never printed)
  gateway.py             an OpenAI-compatible gateway (Bifrost...) as an opt-in route
  profile.py, styles.py  decision profiles and decision styles (/decision)
  record.py              Contribution, VoteResult, RunResult
  runstore.py            ~/.critique/runs history
  session.py             which harness and session a run came from
  audit.py               the hash-chained audit log
  otel.py                OpenTelemetry (OTLP/JSON) export
  backup.py              export and import of runs, the audit log and flows
  host.py                host mode (plan / record)
  suggest.py, compare.py
  server.py, ui/         the local app
  flows/                 built-in flows
  skill/decision/        the /decision skill
  skill/decision-flow/   the decision-flow skill (SKILL.md, references, launcher)
tests/framework/         offline tests (fake model, scripted providers, UI smoke)
docs/framework/          this documentation
examples/                example flows and the meta-synthesis script
```

## Tests

```bash
./scripts/setup.sh --dev     # once: pytest, pytest-cov and the linters
python -m pytest tests/framework --confcutdir=tests/framework --no-cov -p no:cacheprovider
```

`--confcutdir` skips the root `tests/conftest.py`, which imports the older critique app and its
dependencies, and keeps `tests/framework/conftest.py`, which puts the environment back after each
test. `--no-cov` is needed because `pytest.ini` adds coverage flags. CI runs the whole suite,
old tests included, on Python 3.10 and 3.11. Agents: see `AGENTS.md` at the repo root. Everything runs
offline with the fake model and scripted providers:

- **Engine and spec:** every primitive, budgets, the blackboard, record building.
- **CLI and server:** the commands, `--json` output, the app's API and its security checks.
- **UI:** when Node is installed, every flow is round-tripped through the UI's JavaScript model
  and layout. If `jsdom` is available to Node (`npm install jsdom` on `NODE_PATH`), a smoke test
  drives every screen against a running server; otherwise it's skipped.
- **Skill:** its files are checked against the Agent Skills format, it's installed into a
  temporary home, and every built-in flow is played in host mode.

After changing a built-in flow, run it with `--fake` and check the stop reason and call count.

## Adding a primitive

Primitives are async functions registered with a decorator. The app picks new ones up
automatically, because it builds each step editor from the arguments model.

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
`until` and `steps`. Use `ctx.context_snapshot()` and pass `context=` to `ctx.call` when several
calls must see the same snapshot (see `run_parallel`).

## Adding a model or provider

A model is a registry entry (see [Models](models-and-accounts.md)). A new provider is a class in
`providers.py` with an async `complete(model, system, prompt, temperature, max_tokens)` that
returns a `Completion` (text and token usage). Add it to `_PROVIDER_CLASSES` under its
`provider:` name, and add a scripted stand-in for tests in `tests/framework/helpers.py`.

## Adding a persona

Copy `llm_critique/personas/persona_template.yaml` to `<key>.yaml` and fill it in from public
material. The key is what flows use (`persona: <key>`). Personas are perspectives, not
endorsements. Don't attribute statements to the person.

## Known limits

- Steps run in order. There's no branching on a result yet.
- A step can't be scoped to part of the blackboard, and anonymity is limited to `peer_review`'s
  labels.
- There's no built-in way to pass one flow's record into another. Use the meta-synthesis script.
- `compare` lines up records but doesn't synthesize them.
- The Anthropic, OpenAI, OpenAI-compatible and Google API adapters are written against the
  current SDKs, but only the Claude Code login route has been exercised against a live service:
  several real multi-agent runs on Opus 5.5, up to 109 calls each, with no errors. Codex-login,
  key-based and Gemini/Grok calls are tested with stand-ins.
