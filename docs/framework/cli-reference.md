# CLI reference

```
critique-flow [--home HOME] [--flows-dir DIR] [--models MODELS.yaml] <command> …
```

| Global option | Default | Meaning |
| --- | --- | --- |
| `--home` | `$CRITIQUE_HOME` or `~/.critique` | Data folder: runs, flows, keys, skill backups. |
| `--flows-dir` | `HOME/flows` | Your flow library. |
| `--models` | built-in `models.yaml` | Replace the model registry (see [Models](models-and-accounts.md#using-your-own-registry)). |
| `--route` | `$CRITIQUE_ROUTE`, else `account` | `account`, `key`, `gateway` or `off`: how models are reached (see [Models](models-and-accounts.md)). |

`FLOW` is a flow id (built-in or in your library) or a path to a `.yaml` file. Most commands take
`--json`. Pass questions with `-f FILE` rather than `-q "…"` to avoid shell quoting problems.

## Exploring

| Command | Options | Does |
| --- | --- | --- |
| `list` | `--json` | Flows, personas, models (and whether each is ready) and primitives. |
| `suggest` | `-q Q` \| `-f FILE`, `-n N`, `--json` | The flows that fit a question best, each with a reason, call count and rough cost. |
| `schema` | `--json` | The flow JSON schema, primitives, personas and models. Use it when drafting flows. |
| `styles` | `--profile P`, `--type KIND`, `--json` | The decision styles, the flow behind each, and which one your profile picks for a kind of decision. See [/decision](decision-skill.md#styles). |
| `profile` | `--profile P`, `--init`, `--name NAME`, `--force`, `--json` | Shows the active decision profile and its fingerprint, or writes a starter to edit. |
| `gateway` | `--init`, `--url URL`, `--name`, `--prefer`, `--force`, `--test MODEL`, `--json` | Your LLM gateway (Bifrost, LiteLLM...): what it serves, whether its key is ready, a test call. See [Through a gateway](models-and-accounts.md#through-a-gateway-bifrost-litellm). |
| `doctor` | `--json` | Python, data folder, how each model would run (login, key, or missing), keys files read (names only), skill install, `engine_ready`. |

## Checking and running

| Command | Options | Does |
| --- | --- | --- |
| `validate FLOW` | `--json` | Problems with their paths, plus an estimate when it's valid. |
| `estimate FLOW` | `--fake`, `--model M`, `--agent-model a=m`, `--budget USD`, `--json` | Min/max calls, rough cost, cap, models, providers, routes, missing keys, and `sends_question_to`. |
| `run FLOW` | `-q` \| `-f`, `--fake`, `--model M`, `--agent-model a=m` (repeatable), `--budget USD`, `--events FILE.jsonl`, `--no-save`, `--pause`, `--json` | Runs the flow, prints the decision record and saves it to history. `--pause` stops at checkpoints and asks at the terminal. |
| `compare A,B,…` | `-q` \| `-f`, `--fake`, `--model M`, `--json` | Runs several flows one after another on the same question and lines up their records. It doesn't synthesize them; see [multi-framework](cookbook.md#multi-framework-comparison-with-a-meta-chair). |

## Host mode

| Command | Options | Does |
| --- | --- | --- |
| `plan FLOW` | `-q` \| `-f`, `--answers FILE`, `--json` | The next calls for you to answer as each agent (system prompt and prompt). Exit 5 while answers are still needed. |
| `record FLOW` | `-q` \| `-f`, `--answers FILE`, `--no-save`, `--json` | Builds the decision record from your answers, with the same tallies and loop thresholds as a real run. |

Answers file format: one block per call, headed `=== call N · agent ===`, and one per checkpoint
the owner answered, headed `=== checkpoint N ===`. `plan` returns `needs_input` (exit 5) at a
checkpoint that has no answer yet.

## Styles and profiles

`run`, `estimate`, `plan` and `record` also take:

| Option | Meaning |
| --- | --- |
| `--style STYLE` | A decision style (`council`, `frame:debate`...) in place of `FLOW`. |
| `--type KIND` | The kind of decision (strategy, hiring...); with no `--style`, picks your profile's style for it. |
| `--profile P` | A profile name, a `.yaml` path, or `none`. Default: `$CRITIQUE_PROFILE`, then `HOME/profile.yaml`. |

## Library and history

| Command | Options | Does |
| --- | --- | --- |
| `save FILE` | `--force`, `--json` | Validates a flow and copies it into your library (`--force` replaces one with the same id). |
| `history` | `--flow ID`, `-n N`, `--json` | Recent runs saved on this machine. |
| `ui` | `--host`, `--port` (8765), `--no-browser` | Starts the local app. See [The app](app.md). |
| `sessions` | `-n N`, `--json` | Runs grouped by the agent session that made them. |
| `decision RUN` | `--status`, `--note`, `--expect`, `--review-by`, `--superseded-by`, `--outcome right\|partly\|wrong`, `--outcome-note`, `--outcome-source`, `--json` | Accept, reject or supersede a decision, and record how it turned out. |
| `review` | `--today`, `--json` | Decisions whose review date has come and have no outcome. |
| `audit` | `--run RUN`, `-n N`, `--verify`, `--json` | The audit log, or a check of its hash chain and every record. |
| `otel [RUN…]` | `--all`, `--endpoint URL`, `--out FILE`, `--content`, `--no-rehearsals` | Export runs as OpenTelemetry traces (OTLP/JSON). |
| `export` | `--out`, `--format zip\|jsonl\|jsonl-full\|madr`, `--since`, `--no-rehearsals`, `--json` | Back up runs, the audit log and your flows. |
| `import FILE` | `--dry-run`, `--json` | Restore a backup; adds what's missing, never overwrites. |
| `install-skill` | `--skill decision\|decision-flow\|all` (default all), `--target claude\|codex\|pi\|opencode\|both\|all` (default all), `--scope user\|project`, `--link`, `--dest DIR`, `--zip DIR`, `--dry-run`, `--json` | Installs the `/decision` and decision-flow skills. See [Skill](skill.md). |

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
| `CRITIQUE_PROFILE` | The decision profile to use: a name in `HOME/profiles/`, a path, or `none`. |
| `CRITIQUE_ROUTE` | `account` (default), `key`, `gateway`, or `off`. See [Models](models-and-accounts.md). |
| `CRITIQUE_GATEWAY_URL`, `CRITIQUE_GATEWAY_KEY` | A gateway without a gateway.yaml; `CRITIQUE_GATEWAY_TIMEOUT` per call. |
| `CRITIQUE_CLAUDE_BIN`, `CRITIQUE_CODEX_BIN` | Paths to `claude` / `codex`. |
| `CRITIQUE_CLI_TIMEOUT` | Seconds per login call (default 600). |
| `CRITIQUE_KEYS` | Extra keys file or folder, or `off`. |
| `CRITIQUE_HARNESS`, `CRITIQUE_SESSION_ID` | The session a run belongs to (`run` and `record` also take `--harness`, `--session`, `--label`). |
| `CRITIQUE_SESSION_DETECT` | `off` stops detecting the harness from parent processes. |
| `CRITIQUE_OTEL`, `CRITIQUE_OTEL_FILE` | Send every saved run as a trace (to `OTEL_EXPORTER_OTLP_ENDPOINT`), or append it to a file. |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` | Standard OpenTelemetry settings. See [Sessions, audit, telemetry and backups](audit-and-telemetry.md). |
