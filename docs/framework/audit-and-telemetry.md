# Sessions, audit, telemetry and backups

A decision is only useful later if you can find it, see how it was made, check nobody changed it,
and say how it turned out. This page covers the four pieces that make that possible:

- **Sessions:** every run remembers the agent session that made it (Claude Code, Codex, pi,
  opencode, the app or a terminal).
- **The decision lifecycle and audit log:** accept or reject a decision, set a date to look back,
  record the outcome, and keep a tamper-evident log of every change.
- **OpenTelemetry:** export any run as a trace that Langfuse, Phoenix, MLflow, Jaeger, Grafana
  Tempo or any OpenTelemetry Collector can read.
- **Backups:** one zip with every run, the audit log and your flows, verified on restore.

Everything stays in `~/.critique` (or `$CRITIQUE_HOME`) unless you export it.

## Sessions

Each saved run carries a `session` block: `harness`, `session_id`, `label`, `project` (the folder
name) and the local user name. It is filled in this order:

1. `--harness`, `--session` and `--label` on `run` and `record`, or `CRITIQUE_HARNESS` and
   `CRITIQUE_SESSION_ID` in the environment.
2. Claude Code's own environment (`CLAUDECODE`, `CLAUDE_CODE_SESSION_ID`).
3. The parent processes: if `critique-flow` was started by `claude`, `codex`, `pi` or `opencode`,
   that is the harness, and the session id is derived from that process. Set
   `CRITIQUE_SESSION_DETECT=off` to skip this.

Runs from the app group by day as "Critique app" sessions.

```bash
critique-flow sessions            # sessions, newest first, with their runs and outcomes
critique-flow sessions --json
```

In the app, **Sessions** shows the same grouping as a dashboard: totals, how many decisions turned
out right, what is due for review, a status bar per session, each run a click away from its
replay, and recent changes from the audit log.

## The decision lifecycle

A flow proposes. A person decides. Later, someone says how it turned out. Each saved run has a
`decision` block that moves along while the record itself never changes:

| Field | Values |
| --- | --- |
| `status` | `proposed` (default), `accepted`, `rejected`, `revisit`, `superseded` |
| `superseded_by` | the run id of the decision that replaced it |
| `expected_outcome` | what should happen if the decision is right |
| `review_by` | a date (YYYY-MM-DD) to look back |
| `outcome` | `result` (`right`, `partly`, `wrong`, `unknown`), `note`, `source` (`human`, `llm_judge`, `code`), `at` |
| `note` | why it was accepted or rejected |

```bash
critique-flow decision run_1a2b3c4d5e6f --status accepted \
    --expect "trial-to-paid conversion above 4% by March" --review-by 2027-03-15
critique-flow review              # decisions whose review date has come and have no outcome
critique-flow decision run_1a2b3c4d5e6f --outcome partly --outcome-note "3.1%, churn down"
```

The replay's decision card does the same with buttons. Insights shows, per flow, how often its
decisions turned out right (partly counts half), next to confidence and ratings, which is how you
learn whether a flow's confidence means anything.

## The audit log

`~/.critique/audit.jsonl` gets one line for every run saved or deleted, every decision change,
outcome, rating, export and import. Each entry holds the SHA-256 of the entry before it, and each
saved run holds `record_sha256`, the hash of its decision record when it was saved.

```bash
critique-flow audit               # the latest entries
critique-flow audit --run run_1a2b3c4d5e6f
critique-flow audit --verify      # checks the chain and every record's hash; exit 2 on a problem
```

`--verify` catches an edited entry, a removed entry and a record changed after it was saved. It
can't stop someone rewriting the whole log from scratch; for that, copy the head hash it prints
(or the backup's manifest) somewhere you trust. The **Check the audit log** button in Sessions
runs the same check.

## OpenTelemetry

Each run exports as one trace, shaped by the OpenTelemetry GenAI semantic conventions:

```
invoke_workflow <flow>                 gen_ai.operation.name=invoke_workflow
├─ <primitive> <step path> [round N]   critique.step, critique.primitive, critique.iteration
│  ├─ invoke_agent <agent>             gen_ai.operation.name=invoke_agent, gen_ai.agent.name,
│  │                                   gen_ai.request.model, gen_ai.provider.name,
│  │                                   gen_ai.usage.input_tokens / output_tokens
│  └─ invoke_agent <agent>             critique.cost_usd, critique.confidence, critique.route …
└─ …
```

- `gen_ai.conversation.id` is the run id on every span, so a backend groups them as one session.
- The root span carries the flow, mode, calls, cost, stop reason and the decision's status and
  outcome. The resource carries `service.name=critique` and the harness and session id.
- Trace and span ids are derived from the run id, so exporting a run twice gives the same ids.
- **Content is off by default**, as the conventions advise. The question, prompts, answers and
  recommendation go in only with `--content` or
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY` (they then use the
  `gen_ai.input.messages` and `gen_ai.output.messages` attributes). The local user name never
  goes into a trace.

```bash
critique-flow otel                         # the latest run, printed as OTLP/JSON
critique-flow otel run_1a2b3c4d5e6f --out trace.json
critique-flow otel --all --no-rehearsals --endpoint http://localhost:4318
```

The endpoint takes the standard variables: `OTEL_EXPORTER_OTLP_ENDPOINT` (or
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) and `OTEL_EXPORTER_OTLP_HEADERS` for auth, for example
`Authorization=Basic%20...` for Langfuse. It sends OTLP over HTTP as JSON with no SDK to install,
so the endpoint must accept JSON (the OpenTelemetry Collector does on port 4318).

To send every run as it is saved, from the CLI, the skill or the app:

```bash
export CRITIQUE_OTEL=1                                   # uses OTEL_EXPORTER_OTLP_ENDPOINT
export CRITIQUE_OTEL_FILE=~/.critique/traces.jsonl       # or append each trace to a file
```

A failed export prints a warning and never stops a run. The replay also offers each run's trace
as a download.

## Backups and export

```bash
critique-flow export --out ~/Backups               # critique-backup-YYYY-MM-DD.zip
critique-flow export --format jsonl --out runs.jsonl        # one summary line per run
critique-flow export --format jsonl-full --out all.jsonl    # whole runs, one per line
critique-flow export --format madr --out decisions/         # one Markdown record per run
critique-flow import critique-backup-2026-12-17.zip --dry-run
critique-flow import critique-backup-2026-12-17.zip
```

The zip holds `manifest.json` (the SHA-256 of every file, the run count and the audit log's head
hash), `runs/`, `audit.jsonl`, `decisions.jsonl`, `flows/` (your own flows) and `madr/` (each
decision as a [MADR](https://adr.github.io/madr/) style record you can read or commit). Add
`--since YYYY-MM-DD` or `--no-rehearsals` to narrow it. **Download backup** in Sessions gives the
same zip.

Import checks every file against the manifest and every record against its hash, adds runs and
flows you don't have, and never overwrites one you do (a run that differs from yours is reported
as a conflict). The backup's audit log is kept beside yours under `imports/`, with its own chain
checked, rather than merged.

A backup holds every question, prompt and answer. Keep it as you would the decisions in it.

## How this compares, and what it borrows

None of the tools we looked at covers all of this for multi-agent decisions, but several do parts
of it well, and the design borrows from them.

| System | What it does | What critique takes from it |
| --- | --- | --- |
| [OpenTelemetry GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai) | Standard span names and attributes for agents, tools and model calls; content capture off by default | The span tree, attribute names and the content switch |
| [Langfuse](https://langfuse.com), [MLflow Tracing](https://mlflow.org), [Arize Phoenix](https://phoenix.arize.com) | Trace stores and dashboards that ingest OTLP; scores or assessments attached to a trace later, each with a source (human, LLM judge, code) | Outcomes recorded after the fact with a `source`; export to any of them instead of building a trace store |
| Palantir Foundry and AIP | Decisions as data in an ontology; every action logged as an object with its parameters and who ran it; AI edits staged as proposals a person accepts; scenarios to compare what-ifs | The append-only audit log, `proposed` until a person accepts, and outcome review against what was expected |
| Decision intelligence tools (Aera Technology, Cloverpop) | A ledger of decisions and a recommendation inbox to accept, modify or reject; tracking outcomes over time | The status lifecycle and the "turned out right" rate per flow |
| [MADR](https://adr.github.io/madr/) and Log4brains | Architecture decision records in Markdown with a status lifecycle and superseded links | The Markdown export and `superseded_by` |
| Decision journals | Write down the expected outcome and a date to review it, before you know how it went | `expected_outcome` and `review_by` |
| [llm-council](https://github.com/karpathy/llm-council) | Several models answer, rank each other anonymously, and a chairman answers | Already the `council` flow; critique adds the record, replay and audit around it |

Ideas not built yet: a redaction hook that runs before export, comparing flows on saved
scenarios with eval suites, and a scheduled backup.
