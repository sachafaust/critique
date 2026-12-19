# Decision flow framework

The decision flow framework turns critique into a configurable decision engine. A **flow** is a
YAML file that names a set of **agents** (persona + model + role) and arranges them into
**steps** built from a small vocabulary of **primitives**: single, sequential, parallel,
synthesize, debate_judge, vote, peer_review, iterate_until and checkpoint. Every run produces the same
**decision record**: a recommendation, a confidence, who decided, every position, any dissent,
cost, and the full conversation, which you can replay.

It lives in `llm_critique/framework/` and runs alongside the original `llm-critique` command,
which is unchanged.

**The full documentation is in [docs/framework/](docs/framework/README.md).**

## Quick start

```bash
./scripts/setup.sh                     # .venv (Python 3.10+), install, a free rehearsal
source .venv/bin/activate

critique-flow doctor                   # what can run: your Claude Code / Codex login, API keys
echo "Should we move auth to passkeys this quarter?" > q.txt
critique-flow suggest -f q.txt         # flows that fit
critique-flow run design-debate -f q.txt --fake        # free rehearsal
critique-flow estimate design-debate                   # calls and rough cost
critique-flow run design-debate -f q.txt --budget 2    # real run, saved to history
critique-flow ui                       # replay it in the browser
critique-flow styles                   # ways of deciding: council, frame, stress...
critique-flow install-skill            # /decision in Claude Code, Codex, pi, opencode
```

Coding agents: start with [AGENTS.md](AGENTS.md).

Without `pip install -e .`, use `python -m llm_critique.framework` in place of `critique-flow`.

## Documentation map

| Topic | Page |
| --- | --- |
| First decision, step by step | [Getting started](docs/framework/getting-started.md) |
| Flows, agents, steps, the shared blackboard, the record | [Concepts](docs/framework/concepts.md) |
| Debate, red team, Delphi, pre-mortem, sub-panels, multi-framework | [Cookbook](docs/framework/cookbook.md) |
| Flow format, every primitive, YAML gotchas | [Writing flows](docs/framework/writing-flows.md) |
| What confidence, dissent and cost actually mean | [Reading a decision record](docs/framework/reading-results.md) |
| Model aliases, Claude Code / Codex logins, keys, custom registries | [Models, logins and keys](docs/framework/models-and-accounts.md) |
| Every command, flag, exit code and variable | [CLI reference](docs/framework/cli-reference.md) |
| Every screen of the browser app, replay included | [The app](docs/framework/app.md) |
| `/decision`: styles, your profile, checkpoints, delegation | [The /decision skill](docs/framework/decision-skill.md) |
| Building flows from Claude Code, Codex, pi or opencode | [The decision-flow skill](docs/framework/skill.md) |
| Sessions dashboard, audit log, OpenTelemetry, backups | [Sessions, audit, telemetry and backups](docs/framework/audit-and-telemetry.md) |
| A gateway such as Bifrost, keys from a vault | [Models, logins and keys](docs/framework/models-and-accounts.md#through-a-gateway-bifrost-litellm) |
| When something goes wrong | [Troubleshooting](docs/framework/troubleshooting.md) |
| Layout, tests, adding primitives, providers, personas | [Development](docs/framework/development.md) |
| Ready-to-run flows from real sessions | [examples/](examples/README.md) |
| What changed | [CHANGELOG](CHANGELOG.md) |
