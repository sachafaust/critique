# Changelog

All notable changes to this project. Dates are when the change landed on its branch.

## Unreleased: gateways (Bifrost) and keys from a vault (2026-12-19)

### Added
- **Gateways.** `HOME/gateway.yaml` (or `CRITIQUE_GATEWAY_URL` and `CRITIQUE_GATEWAY_KEY`) points
  at an OpenAI-compatible gateway such as Bifrost. Every model can go through it, named
  `<provider>/<model>`, with the gateway's key sent as a Bearer token, `x-bf-vk` or `x-api-key`.
  It is off unless chosen: `--route gateway`, `CRITIQUE_ROUTE=gateway`, or `prefer: true`.
  `critique-flow gateway [--init] [--test MODEL]`; `doctor` and `estimate` show it, and
  `sends_question_to` names the gateway's host. No provider SDK needed.
- **Keys from a vault.** `HOME/key-commands.yaml` maps a key's name to a command that prints it
  (Vault, 1Password, a keychain). It runs only when a call needs the key, once per run.
- A global `--route account|key|gateway|off`.
- `/decision` explains the ways to run: this session (host mode, the default), your login, your
  keys, or the gateway (`--gateway`, "use Bifrost").
- `scripts/setup.sh`: a Python 3.10+ `.venv`, the install, `doctor` and a free rehearsal in one
  command (`--minimal`, `--dev`, `--skills`). `AGENTS.md` (and `CLAUDE.md`) tell coding agents how
  to set up, check, test and what not to touch.
- Docs: install pitfalls on a Mac, a two-minute tour of the app, `/decision` in Getting started,
  and an up-to-date documentation map.

### Fixed
- CI tests run again: Python 3.9 is gone from GitHub's runners, and a framework test leaked an
  API key into the original persona tests.

## Unreleased: the /decision skill, styles, profiles and checkpoints (2026-12-18)

### Added
- **`/decision` skill.** A second skill beside `decision-flow`, for making a decision rather than
  building flows. It takes the decision, picks a style, plays each advisor in its own subagent in
  host mode (in parallel where the harness allows), stops for the owner at checkpoints, and reports
  the call with dissent and a delegation level. `install-skill --skill decision|decision-flow|all`
  (default all); `--zip` writes one zip per skill.
- **Decision styles.** `quick`, `council` (default), `council-blind`, `council-vendors`, `frame`
  (with `frame:gated|explode|stances|debate`), `frame-then-council` and `stress`
  (with `stress:red-team`), each mapped to a flow. `critique-flow styles`, and `--style` on `run`,
  `estimate`, `plan` and `record`. Five new flows: quick-advisor, council-advisors,
  council-advisors-blind, frame-then-council and stress-premortem.
- **Decision profiles.** `HOME/profile.yaml` (or `HOME/profiles/NAME.yaml`, `--profile`,
  `$CRITIQUE_PROFILE`): principles, risk posture, evidence you trust or discount, horizon, output
  rules, delegation rules and default styles by kind of decision (`--type`). Every agent reads a
  short form; deciders read all of it. Records keep the profile's name and fingerprint.
  `critique-flow profile [--init]`.
- **Checkpoints.** A `checkpoint` step pauses for the owner: it carries on alone in `run` and the
  app, asks at the terminal with `run --pause`, and returns `needs_input` in host mode
  (`=== checkpoint N ===` in the answers file). The owner's words reach every later agent.
- **Delegation.** With delegation rules in the profile, deciders end with
  `DELEGATION: decide|propose|escalate: reason`. The record, the replay and traces carry it.
- **Your own personas** in `HOME/personas/`, used by every flow without touching the repository.
- The app shows the style, profile, checkpoint cards and delegation in replays, compares styles
  in Insights, and accepts a `style` on `/api/run`. Traces carry `critique.style`,
  `critique.profile.*`, `critique.delegation` and checkpoint events.
- A docs page, [The /decision skill](docs/framework/decision-skill.md).

## Unreleased: sessions, audit, OpenTelemetry and backups (2026-12-17)

### Added
- **Sessions.** Every saved run records the agent session that made it: harness (Claude Code,
  Codex, pi, opencode, the app), session id, label and project. `run` and `record` take
  `--harness`, `--session` and `--label`; otherwise Claude Code's environment or the parent
  process is used. `critique-flow sessions` and the app's new **Sessions** dashboard group runs
  by session, with outcomes, statuses, what's due for review and recent changes.
- **Decision lifecycle.** Each run has a decision block: `proposed`, `accepted`, `rejected`,
  `revisit` or `superseded` (with the run that replaced it), an expected outcome, a review date,
  and an outcome (`right`, `partly`, `wrong`) with a note and a source (human, LLM judge, code).
  `critique-flow decision` and `review`, and a decision card on every replay. Insights shows how
  often each flow's decisions turned out right.
- **Audit log.** `~/.critique/audit.jsonl`, hash-chained, with every save, delete, decision
  change, outcome, rating, export and import. Saved runs carry `record_sha256`.
  `critique-flow audit --verify` and the app's **Check the audit log** catch edited or removed
  entries and changed records.
- **OpenTelemetry export.** `critique-flow otel` turns runs into OTLP/JSON traces following the
  GenAI semantic conventions (`invoke_workflow`, steps, `invoke_agent` spans with model,
  provider, tokens and cost), sent to any OTLP/HTTP endpoint or written to a file, with no SDK.
  Content is left out unless asked for. `CRITIQUE_OTEL=1` or `CRITIQUE_OTEL_FILE` exports each
  run as it is saved.
- **Backups.** `critique-flow export` writes a zip (runs, audit log, your flows, a summary
  JSONL and MADR-style Markdown records, with a SHA-256 manifest), or JSON Lines, or Markdown.
  `critique-flow import` verifies and restores, never overwriting. **Download backup** in the app.
- **pi and opencode.** `install-skill --target pi|opencode|all` (now the default). Each folder is
  written once, and opencode reuses the Claude Code copy when both are installed. The skill
  dispatches host-mode calls to subagents where the harness has them.
- A docs page, [Sessions, audit, telemetry and backups](docs/framework/audit-and-telemetry.md),
  including how this compares with OpenTelemetry tools, decision platforms and Palantir.

### Changed
- Saved runs are schema 2. Older runs still load; their "it was right/wrong" feedback shows as
  an outcome.

## Unreleased: eigenquestion flows and decision frames (2026-12-17)

### Added
- **Decision frames.** An agent with `frame: true` also writes an eigenquestion, a 2x2, where
  things stand, where the resolution heads, a resolution type and the decisions it settles, plus
  an optional scope check and test results. The engine parses these into `frame` on each
  contribution and on the decision record (`parse_frame`, `merge_frames`); host mode gets them
  from the same lines.
- **Four eigenquestion flows**, each a different way to find the question underneath a stuck
  decision: `eigenquestion-explode` (explode, cluster, pick upstream), `eigenquestion-stances`
  (four lenses ranked blind), `eigenquestion-gated` (propose until two gatekeepers pass it) and
  `eigenquestion-debate` (frame, then argue the poles).
- The app draws frames as a 2x2 card in the conversation, in Stages and on the decision card;
  Ask cards show the question underneath; the editor has an "Ask for a decision frame" box.
- The CLI prints the 2x2; `suggest` recognises stuck, going-in-circles decisions; run summaries
  carry `eigenquestion`.
- The offline fake model writes frames, so rehearsals draw a real 2x2.

## Unreleased: documentation overhaul and Claude 5.5 models (2026-12-08)

### Changed
- **Claude aliases now point to the 5.5 family.** `opus` → `claude-opus-5-5` ($4/$20 per 1M
  tokens), `sonnet` → `claude-sonnet-5-5` ($2/$10), `haiku` → `claude-haiku-5-5` ($0.10/$0.50
  for prompts up to 100K tokens). Every flow that uses these aliases moves with them.
- `FRAMEWORK.md` is now a short overview that links to the new documentation set.
- The README leads with the decision flow framework.

### Added
- Pinned aliases `opus-4-6`, `sonnet-4-6` and `haiku-4-5`, for flows that must not move.
- `docs/framework/`: getting started, concepts (including how the shared blackboard works), a
  cookbook of decision patterns with diagrams and measured costs, writing flows (every primitive,
  step instructions, YAML gotchas), reading a decision record (what confidence, dissent and cost
  mean), models and logins, a full CLI reference, the app, the skill, troubleshooting and
  development.
- `examples/`: nine flows from real sessions (expert panels; bull/bear debate, red team,
  Delphi, pre-mortem, sub-panels, meta chair and an all-in-one comparison), their questions, and
  `meta_synthesis.py`, which packs several decision records into one question for a meta chair.

### Documented behaviour (no code change)
- Only each agent's **latest** answer stays on the blackboard. Context entries are cut to 4,000
  characters.
- A vote's confidence is the winner's **vote share**. `dissent` is filled only for flows ending
  in `vote` or `peer_review`.
- The default `stop.max_calls` is 50. Large panels and multi-stage flows need more.
- Real runs commonly cost 2–4× `estimate`.
- Framework tests need `--noconftest --no-cov`.

## 2026-12-05
- **Ask screen.** Question box up top; recent decisions shown as readable cards.
- **Watch agents talk.** The `council` flow with blind `peer_review`, a Stages view in replay,
  and runs listed everywhere.
- **Run on your Claude Code or Codex login.** Claude models route through `claude -p` and `gpt`
  through `codex exec`, with no API key needed. Keys are also read from `~/.critique/keys.env`,
  `~/dev-keys` and `/dev-keys`. Added `CRITIQUE_ROUTE`.
- **decision-flow skill** for Claude Code and Codex (`critique-flow install-skill`), with engine
  and host modes.
- **Visual replay, local run history, notebook,** and a redesigned app.

## 2026-12-04
- Setup steps in the framework quick start; `.venv` ignored.

## 2026-11-30
- **Decision flow framework** with a browser flow builder: flows in YAML, primitives, model
  registry, personas, decision records, `critique-flow` CLI.
- Model registry prices corrected; grok-3 retired in favour of grok-4.3.
