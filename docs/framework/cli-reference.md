# CLI reference

```
critique-flow [--home HOME] [--flows-dir DIR] [--models MODELS.yaml] <command> …
```

| Global option | Default | Meaning |
| --- | --- | --- |
| `--home` | `$CRITIQUE_HOME` or `~/.critique` | Data folder: runs, flows, keys, skill backups. |
| `--flows-dir` | `HOME/flows` | Your flow library. |
| `--models` | built-in `models.yaml` | Replace the model registry (see [Models](models-and-accounts.md#using-your-own-registry)). |

`FLOW` is a flow id (built-in or in your library) or a path to a `.yaml` file. Most commands take
`--json`. Pass questions with `-f FILE` rather than `-q "…"` to avoid shell quoting problems.

## Exploring

| Command | Options | Does |
| --- | --- | --- |
| `list` | `--json` | Flows, personas, models (and whether each is ready) and primitives. |
| `suggest` | `-q Q` \| `-f FILE`, `-n N`, `--json` | The flows that fit a question best, each with a reason, call count and rough cost. |
| `schema` | `--json` | The flow JSON schema, primitives, personas and models. Use it when drafting flows. |
| `doctor` | `--json` | Python, data folder, how each model would run (login, key, or missing), keys files read (names only), skill install, `engine_ready`. |

## Checking and running

| Command | Options | Does |
| --- | --- | --- |
| `validate FLOW` | `--json` | Problems with their paths, plus an estimate when it's valid. |
| `estimate FLOW` | `--fake`, `--model M`, `--agent-model a=m`, `--budget USD`, `--json` | Min/max calls, rough cost, cap, models, providers, routes, missing keys, and `sends_question_to`. |
| `run FLOW` | `-q` \| `-f`, `--fake`, `--model M`, `--agent-model a=m` (repeatable), `--budget USD`, `--events FILE.jsonl`, `--no-save`, `--json` | Runs the flow, prints the decision record and saves it to history. |
| `compare A,B,…` | `-q` \| `-f`, `--fake`, `--model M`, `--json` | Runs several flows one after another on the same question and lines up their records. It doesn't synthesize them; see [multi-framework](cookbook.md#multi-framework-comparison-with-a-meta-chair). |

## Host mode

| Command | Options | Does |
| --- | --- | --- |
| `plan FLOW` | `-q` \| `-f`, `--answers FILE`, `--json` | The next calls for you to answer as each agent (system prompt and prompt). Exit 5 while answers are still needed. |
| `record FLOW` | `-q` \| `-f`, `--answers FILE`, `--no-save`, `--json` | Builds the decision record from your answers, with the same tallies and loop thresholds as a real run. |

Answers file format: one block per call, headed `=== call N · agent ===`.

## Library and history

| Command | Options | Does |
| --- | --- | --- |
| `save FILE` | `--force`, `--json` | Validates a flow and copies it into your library (`--force` replaces one with the same id). |
| `history` | `--flow ID`, `-n N`, `--json` | Recent runs saved on this machine. |
| `ui` | `--host`, `--port` (8765), `--no-browser` | Starts the local app. See [The app](app.md). |
| `install-skill` | `--target claude\|codex\|both`, `--scope user\|project`, `--link`, `--dest DIR`, `--zip DIR`, `--dry-run`, `--json` | Installs the decision-flow skill. See [Skill](skill.md). |

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | OK |
| 2 | Invalid flow or input |
| 3 | Stopped by the budget or call limit. The record is still printed. |
| 4 | A model has neither an API key nor a login to run on |
| 5 | Host mode still needs answers |

## Environment

| Variable | Meaning |
| --- | --- |
| `CRITIQUE_HOME` | Data folder (default `~/.critique`). |
| `CRITIQUE_ROUTE` | `account` (default), `key`, or `off`. See [Models](models-and-accounts.md). |
| `CRITIQUE_CLAUDE_BIN`, `CRITIQUE_CODEX_BIN` | Paths to `claude` / `codex`. |
| `CRITIQUE_CLI_TIMEOUT` | Seconds per login call (default 600). |
| `CRITIQUE_KEYS` | Extra keys file or folder, or `off`. |
